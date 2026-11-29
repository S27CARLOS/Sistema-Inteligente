"""Classifica alto consumo no próximo intervalo e agrupa perfis atuais."""
import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, silhouette_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
ENDERECO = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
CSV = "energydata_complete.csv"
LIMIAR = 150
SEMENTE = 42


def obter_dados(caminho):
    if not caminho.exists():
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(ENDERECO, timeout=90) as resposta:
            with ZipFile(io.BytesIO(resposta.read())) as arquivo:
                caminho.write_bytes(arquivo.read(CSV))
    return pd.read_csv(caminho, parse_dates=["date"])


def preparar(dados):
    dados = dados.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    proxima_data = dados.date.shift(-1)
    proximo_consumo = dados.Appliances.shift(-1)
    # Um registro só é válido se o alvo foi medido exatamente 10 min depois.
    validos = proxima_data.sub(dados.date).eq(pd.Timedelta(minutes=10)) & proximo_consumo.notna()
    atributos = dados.drop(columns=["date", "rv1", "rv2"]).copy()
    hora = dados.date.dt.hour + dados.date.dt.minute / 60
    angulo = 2 * np.pi * hora / 24
    atributos["hora_sen"] = np.sin(angulo)
    atributos["hora_cos"] = np.cos(angulo)
    atributos["fim_de_semana"] = (dados.date.dt.dayofweek >= 5).astype(int)
    alvo = proximo_consumo[validos].ge(LIMIAR).astype(int)
    return atributos.loc[validos], alvo, proxima_data[validos], proximo_consumo[validos]


def avaliar(alvo, previsto, escore):
    return {
        "accuracy": accuracy_score(alvo, previsto),
        "precision": precision_score(alvo, previsto, zero_division=0),
        "recall": recall_score(alvo, previsto, zero_division=0),
        "f1": f1_score(alvo, previsto, zero_division=0),
        "ap": average_precision_score(alvo, escore),
        "auc": roc_auc_score(alvo, escore),
        "matriz": confusion_matrix(alvo, previsto, labels=[0, 1]).tolist(),
    }


def ajustar_classificadores(x, y, cv):
    resultados = {}
    reducoes = {
        "Sem redução": "passthrough",
        "PCA": PCA(n_components=0.95),
        "LDA": LinearDiscriminantAnalysis(n_components=1),
    }
    for nome, redutor in reducoes.items():
        modelo = Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
            ("reduzir", redutor),
            ("classificar", LogisticRegression(max_iter=1000, random_state=SEMENTE)),
        ])
        grade = {"classificar__C": [0.01, 0.1, 1, 10], "classificar__class_weight": [None, "balanced"]}
        busca = GridSearchCV(modelo, grade, cv=cv, scoring="f1", error_score="raise")
        resultados[nome] = busca.fit(x, y)
    return resultados


def medir_silhueta(atributos, grupos):
    # A silhueta é indefinida quando há um único grupo na amostra.
    indices = np.random.RandomState(SEMENTE).permutation(len(grupos))[:1000]
    amostra = grupos[indices]
    if 1 < len(np.unique(amostra)) < len(amostra):
        return silhouette_score(atributos[indices], amostra)
    return None


def ajustar_clusters(x_treino, x_teste, cv):
    preparo = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    # O agrupamento usa o estado atual. O rótulo de consumo futuro fica fora do ajuste.
    candidatos = range(2, 7)
    notas = {k: [] for k in candidatos}
    for indices_treino, indices_val in cv.split(x_treino):
        treino = preparo.fit_transform(x_treino.iloc[indices_treino])
        validacao = preparo.transform(x_treino.iloc[indices_val])
        for k in candidatos:
            modelo = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE).fit(treino)
            grupos = modelo.predict(validacao)
            nota = medir_silhueta(validacao, grupos)
            notas[k].append(nota if nota is not None else -1.0)

    medias = {k: float(np.mean(valores)) for k, valores in notas.items()}
    escolhido = max(medias, key=medias.get)
    treino = preparo.fit_transform(x_treino)
    teste = preparo.transform(x_teste)
    modelo = KMeans(n_clusters=escolhido, n_init=10, random_state=SEMENTE).fit(treino)
    grupos = modelo.predict(teste)
    nota_teste = medir_silhueta(teste, grupos)
    grupos_treino = modelo.labels_
    # A projeção em dois eixos é usada para visualizar os grupos.
    pca = PCA(n_components=2).fit(treino)
    return {
        "grupos": grupos, "grupos_treino": grupos_treino, "pca_teste": pca.transform(teste),
        "pca_treino": pca.transform(treino), "k": escolhido, "notas": medias,
        "silhueta_teste": nota_teste, "silhueta_treino": medir_silhueta(treino, grupos_treino),
        "variancia": float(pca.explained_variance_ratio_.sum()),
    }


def salvar(figura, saida, nome):
    figura.savefig(saida / f"{nome}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figura)


def executar(csv, saida):
    saida.mkdir(parents=True, exist_ok=True)
    dados = obter_dados(csv)
    x, y, datas, energia = preparar(dados)
    corte = int(len(x) * 0.8)
    x_treino, x_teste = x.iloc[:corte - 1], x.iloc[corte:]
    y_treino, y_teste = y.iloc[:corte - 1], y.iloc[corte:]
    cv = TimeSeriesSplit(n_splits=4, gap=1)
    classificadores = ajustar_classificadores(x_treino, y_treino, cv)
    vencedor = max(classificadores, key=lambda nome: classificadores[nome].best_score_)

    metricas = {}
    for nome, busca in classificadores.items():
        previsto = busca.predict(x_teste)
        escore = busca.predict_proba(x_teste)[:, 1]
        metricas[nome] = avaliar(y_teste, previsto, escore)
        metricas[nome].update(f1_cv=busca.best_score_, parametros=busca.best_params_)
    persistencia = x_teste.Appliances.ge(LIMIAR).astype(int)
    metricas["Persistência"] = avaliar(y_teste, persistencia, x_teste.Appliances)
    metricas["Maioria"] = avaliar(y_teste, np.zeros(len(y_teste)), np.zeros(len(y_teste)))

    melhor = classificadores[vencedor]
    registros = pd.DataFrame({
        "data_alvo": datas.iloc[corte:], "consumo_atual_wh": x_teste.Appliances,
        "consumo_seguinte_wh": energia.iloc[corte:], "alto_real": y_teste,
        "alto_previsto": melhor.predict(x_teste), "alto_persistencia": persistencia,
        "escore_alto": melhor.predict_proba(x_teste)[:, 1],
    })
    falsos_negativos = registros.query("alto_real == 1 and alto_previsto == 0")
    falsos_positivos = registros.query("alto_real == 0 and alto_previsto == 1")
    registros.to_csv(saida / "previsoes_teste.csv", index=False)

    cluster = ajustar_clusters(x_treino, x_teste, cv)
    grupos = cluster["grupos"]
    k = cluster["k"]
    perfis = x_teste[["Appliances", "lights", "T_out"]].assign(grupo=grupos, alto_futuro=y_teste)
    perfis = perfis.groupby("grupo").agg(
        n=("Appliances", "size"), consumo_medio=("Appliances", "mean"),
        luz_media=("lights", "mean"), temperatura_externa=("T_out", "mean"),
        taxa_alto_futuro=("alto_futuro", "mean"),
    )
    sumario = {
        "base": {"registros": len(dados), "colunas": len(dados.columns),
                 "nulos": int(dados.isna().sum().sum()), "duplicatas_data": int(dados.date.duplicated().sum()),
                 "atributos": x.shape[1], "inicio": str(dados.date.min()), "fim": str(dados.date.max())},
        "divisao": {"treino": len(y_treino), "teste": len(y_teste), "positivos_treino": int(y_treino.sum()),
                    "positivos_teste": int(y_teste.sum()), "inicio_teste": str(datas.iloc[corte]),
                    "fim_treino": str(datas.iloc[corte - 2])},
        "classificadores": metricas, "vencedor_cv": vencedor,
        "pca_componentes": int(classificadores["PCA"].best_estimator_.named_steps["reduzir"].n_components_),
        "clusters": {"k": k, "silhueta_cv": cluster["notas"],
                     "silhueta_teste": cluster["silhueta_teste"], "silhueta_treino": cluster["silhueta_treino"],
                     "variancia_projecao": cluster["variancia"], "perfis": perfis.to_dict("index"),
                     "contagem_treino": np.bincount(cluster["grupos_treino"], minlength=k).tolist(),
                     "contagem_teste": np.bincount(grupos, minlength=k).tolist(),
                     "t_externa_por_grupo_treino": x_treino.assign(grupo=cluster["grupos_treino"])
                         .groupby("grupo").T_out.mean().tolist(),
                     "consumo_por_grupo_treino": x_treino.assign(grupo=cluster["grupos_treino"])
                         .groupby("grupo").Appliances.mean().tolist()},
        "erros": {"fn_com_atual_baixo": int(falsos_negativos.consumo_atual_wh.lt(LIMIAR).sum()),
                  "fp_com_atual_alto": int(falsos_positivos.consumo_atual_wh.ge(LIMIAR).sum()),
                  "exemplo_fn": falsos_negativos.iloc[0][["consumo_atual_wh", "consumo_seguinte_wh"]].astype(float).tolist()},
        "demonstracao": registros.loc[registros.alto_real.eq(1) & registros.alto_previsto.eq(1)].iloc[0].astype(str).to_dict(),
    }
    (saida / "metricas.json").write_text(json.dumps(sumario, indent=2, ensure_ascii=False), encoding="utf-8")

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.3, 3.3), layout="constrained")
    ax.hist(dados.Appliances, bins=list(range(0, 1151, 50)), color="#167d78", log=True)
    ax.axvline(LIMIAR, color="#b54f2d", linestyle="--", label="Limiar de 150 Wh")
    ax.set(xlabel="Consumo dos aparelhos no intervalo (Wh)", ylabel="Frequência (escala log)")
    ax.legend(frameon=False)
    salvar(fig, saida, "distribuicao")

    fig, ax = plt.subplots(figsize=(5.3, 3.5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        y_teste, registros.alto_previsto, labels=[0, 1], display_labels=["Abaixo", "Elevado"],
        cmap="GnBu", colorbar=False, ax=ax,
    )
    ax.set(xlabel="Classe prevista", ylabel="Classe observada")
    salvar(fig, saida, "confusao")

    fig, ax = plt.subplots(figsize=(5.5, 3.5), layout="constrained")
    PrecisionRecallDisplay.from_predictions(y_teste, registros.escore_alto, name="Regressão logística", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_teste, x_teste.Appliances, name="Persistência", ax=ax)
    ax.axhline(y_teste.mean(), color="grey", linestyle="--", label="Prevalência")
    ax.set(xlabel="Recall", ylabel="Precisão")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    salvar(fig, saida, "precisao_recall")

    fig, eixos = plt.subplots(1, 2, figsize=(8.6, 3.7), sharex=True, sharey=True, layout="constrained")
    cores = ["#167d78", "#bc552e", "#526cb5", "#9253a0", "#536624", "#1f718f"]
    paineis = [
        ("Treino", cluster["pca_treino"], cluster["grupos_treino"]),
        ("Teste", cluster["pca_teste"], grupos),
    ]
    for ax, (titulo, projecao, atribuicoes) in zip(eixos, paineis):
        for grupo in range(k):
            mascara = atribuicoes == grupo
            if mascara.any():
                ax.scatter(*projecao[mascara].T, s=5, alpha=0.4, color=cores[grupo], label=f"Grupo {grupo}")
        ax.set(title=titulo, xlabel="Componente principal 1")
        ax.legend(frameon=False, markerscale=2, fontsize=9)
    eixos[0].set_ylabel("Componente principal 2")
    salvar(fig, saida, "grupos")
    print(json.dumps(sumario, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--csv", type=Path, default=ROOT / "dados" / CSV)
    argumentos.add_argument("--saida", type=Path, default=ROOT / "resultados")
    opcoes = argumentos.parse_args()
    with threadpool_limits(limits=1):
        executar(opcoes.csv, opcoes.saida)

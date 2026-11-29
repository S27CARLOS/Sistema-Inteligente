# Sistema inteligente para análise de consumo residencial de energia

Projeto individual de Modelagem de Análise e Aquisição de Padrões em IA,
Sistemas de Informação, UniSales. Autor: Carlos Eduardo Cunha Valadão.

## Objetivo

Estimar se o consumo dos aparelhos atingirá 150 Wh no próximo intervalo de
10 minutos. Investigar também se as medições atuais formam grupos que se
mantêm no período de teste.

## Como executar

Use Python 3.12. Abra o terminal na pasta onde está este README.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analise.py
```

**Linux ou macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analise.py
```

A base CSV já está em `dados/`. Se ela estiver ausente, o script tentará
baixá-la da UCI. Para usar um arquivo local com o mesmo formato, rode
`python analise.py --csv caminho/energydata_complete.csv`.

## O que o código faz

1. Inspeciona os dados, ordena as datas, verifica a cadência de dez minutos e cria o rótulo.
2. Separa treino e teste em ordem cronológica e usa quatro janelas de validação temporal.
3. Compara regressão logística sem redução, com PCA e com LDA, além de duas regras de referência.
4. Ajusta K-Means para dois a seis grupos e examina as atribuições no teste.
5. Salva as métricas, os gráficos e as previsões individuais em `resultados/`.

## Resultados para conferir

| Método | F1 no teste | Recall |
| --- | ---: | ---: |
| Regressão logística sem redução | 0,640 | 0,506 |
| Regressão logística com PCA | 0,658 | 0,536 |
| Regressão logística com LDA | 0,701 | 0,717 |
| Persistência do estado atual | 0,710 | 0,710 |

O K-Means escolheu dois grupos, com silhueta média de validação de 0,121.
Todos os 3.947 registros do teste foram associados ao grupo 0, condição em
que a silhueta de teste fica indefinida.

Para demonstrar uma previsão, abra `resultados/previsoes_teste.csv` e procure
o primeiro horário de alvo, 30/04/2016 às 08h20. O consumo anterior foi de
300 Wh, o modelo indicou consumo elevado e o valor registrado foi de 370 Wh.
A matriz de confusão e a curva precisão–recall mostram o desempenho no conjunto todo.

## Relatório e dados

O diretório `relatorio/` contém `main.tex` e as imagens correspondentes.
Para editar no Overleaf, importe o arquivo Overleaf_Consumo_Energia.zip
ou suba o conteúdo do diretório para um projeto novo.

Fonte das medições: Candanedo, L. (2017). *Appliances Energy Prediction*,
UCI Machine Learning Repository. Dados originais distribuídos sob
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[DOI e documentação da base](https://doi.org/10.24432/C5VC8G).

# Pipeline Preditivo de Churn — Tech Challenge Fase 1

Projeto da Fase 1: classificar clientes de uma operadora de telecomunicações com risco de cancelamento, da análise exploratória até um modelo servido por API.

O repositório já contém a estrutura do projeto, o dataset, o ML Canvas, a EDA e o baseline de Regressão Logística. As próximas etapas são a comparação de modelos, a API, os testes e o Model Card.

## Problema

A diretoria precisa antecipar o churn para acionar retenção. O dataset usado é o **Telco Customer Churn** (IBM), com 7.043 clientes e variáveis de perfil, serviços, contrato e cobrança.

## Estrutura

```
.
├── data/
│   ├── raw/                 # CSV original
│   └── processed/           # base limpa gerada no treino
├── docs/                    # ML Canvas, métricas e próximos passos
├── models/                  # artefatos do baseline (gerados no treino)
├── notebooks/               # experimentação (EDA + baseline)
├── scripts/                 # download dos dados e treino do baseline
├── src/                     # carga, limpeza e pré-processamento
├── tests/                   # testes (Etapa 3)
├── requirements.txt
└── README.md
```

## Setup

Recomendado: Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O CSV já está em `data/raw/`. Para baixar de novo:

```bash
python scripts/download_data.py
```

## Como executar

Treinar o baseline e salvar métricas:

```bash
python scripts/train_baseline.py
```

Abrir a EDA:

```bash
jupyter notebook notebooks/01_eda_e_baseline.ipynb
```

Seed usada em todo o fluxo: `42`.

## Entregáveis

| Item | Onde está |
|---|---|
| ML Canvas | `docs/ml_canvas.md` |
| Métricas técnicas e de negócio | `docs/metricas.md` |
| EDA + baseline | `notebooks/01_eda_e_baseline.ipynb` |
| Script reproduzível do baseline | `scripts/train_baseline.py` |
| Próximos passos | `docs/proximos_passos.md` |

## Métricas definidas

- **Técnica principal:** AUC-ROC
- **Apoio:** F1, recall, precision e PR-AUC
- **Negócio:** recall de churners (priorizar quem realmente vai cancelar)

A acurácia sozinha não escolhe o modelo: prever sempre "não cancela" já acerta cerca de 73,5%.

## Próximas etapas

1. Random Forest, MLP, validação cruzada e modelo campeão
2. Refatoração em `src/`, testes com pytest e API FastAPI (`/health` e `/predict`)
3. Model Card, README final e vídeo STAR

O checklist completo está em [`docs/proximos_passos.md`](docs/proximos_passos.md).

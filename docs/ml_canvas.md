# ML Canvas — Predição de Churn

## 1. Problema de negócio

Uma operadora de telecomunicações perde clientes em ritmo acelerado. A diretoria precisa identificar, com antecedência, quem tem maior risco de cancelar o contrato para acionar retenção (oferta, upgrade, contato humano) antes do churn.

**Decisão apoiada pelo modelo:** priorizar a fila de retenção com os clientes de maior propensão de cancelamento.

## 2. Stakeholders

| Papel | Interesse |
|---|---|
| Diretoria / Finanças | Reduzir perda de receita recorrente |
| Retenção / CRM | Receber uma lista acionável de clientes em risco |
| Atendimento | Entender motivos associados ao cancelamento |
| Ciência de dados / engenharia | Entregar um score reproduzível via API |
| Cliente final | Receber oferta pertinente, sem abordagem excessiva |

## 3. Tarefa de ML

Classificação binária supervisionada:

- **Alvo:** `Churn` (Yes = 1, No = 0)
- **Unidade:** um cliente
- **Saída esperada:** probabilidade de churn e classe prevista

## 4. Dados

- Fonte: Telco Customer Churn (IBM), 7.043 registros e 21 colunas
- Features: perfil do cliente, serviços, contrato e cobrança
- Qualidade conhecida: 11 valores em branco em `TotalCharges`, todos com `tenure = 0`
- Limitação: base fictícia e estática; não há série temporal nem custo real de retenção

## 5. Métricas

Detalhamento em [`docs/metricas.md`](metricas.md).

| Tipo | Métrica | Por quê |
|---|---|---|
| Técnica principal | AUC-ROC | Mede a capacidade de ranquear churners acima de não churners, independente do limiar |
| Técnica de apoio | F1, Recall, Precision, PR-AUC | A classe positiva é minoria (~26,5%) |
| Negócio | Recall de churners | Cada churner não detectado é uma chance perdida de retenção |
| Negócio | Taxa de churn e ticket médio | Traduz o score em impacto financeiro aproximado |

A acurácia sozinha **não** será usada para escolher o modelo: um classificador que sempre prevê "não cancela" já acerta cerca de 73,5%.

## 6. Baseline

Regressão Logística (Scikit-Learn) com pré-processamento em pipeline, seed `42` e `class_weight="balanced"` para compensar o desbalanceamento.

Resultados no conjunto de teste (20% estratificado) estão em `models/baseline_metrics.json` e no notebook `notebooks/01_eda_e_baseline.ipynb`.

## 7. Restrições e riscos

- O modelo aponta associação, não causa
- Variáveis como `gender` devem ser monitoradas para viés
- Falso positivo gera custo de oferta; falso negativo gera perda do cliente
- A API futura deve receber as mesmas colunas usadas no treino

## 8. Critério de sucesso da Fase 1

1. Baseline documentado e reproduzível
2. Comparação posterior com árvore/ensemble e MLP
3. Modelo campeão servido em FastAPI (`/health` e `/predict`)
4. Testes mínimos com pytest e Model Card

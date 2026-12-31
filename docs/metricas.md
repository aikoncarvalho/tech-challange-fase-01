# Métricas técnicas e de negócio

## Contexto

No dataset, cerca de **26,5%** dos clientes cancelaram (`Churn = Yes`). A base é desbalanceada: prever sempre "não cancela" gera acurácia alta e utilidade zero para retenção.

## Métrica técnica principal: AUC-ROC

A AUC-ROC mede se o modelo atribui scores maiores aos clientes que de fato cancelaram. Ela é adequada porque:

- não depende de um limiar fixo de 0,5
- permite comparar Regressão Logística, Random Forest e MLP na Etapa 2
- combina bem com uma operação que vai ranquear clientes para uma campanha

**Referência do baseline (Etapa 1):** ver `models/baseline_metrics.json`.

## Métricas técnicas de apoio

| Métrica | Interpretação neste problema |
|---|---|
| **Recall** | Dos clientes que cancelaram, quantos o modelo encontrou |
| **Precision** | Dos clientes marcados como risco, quantos realmente cancelaram |
| **F1** | Equilíbrio entre precision e recall na classe churn |
| **PR-AUC** | Qualidade do ranking na classe minoritária |
| **Acurácia** | Apenas acompanhamento; não decide o campeão |

## Métricas de negócio

1. **Recall de churners**  
   Meta operacional inicial: identificar a maior parte dos cancelamentos reais, mesmo com mais falsos positivos. Uma campanha de retenção costuma ser mais barata do que perder o cliente.

2. **Clientes em risco por faixa de score**  
   Exemplo de uso: top 20% de maior probabilidade entram na fila de retenção.

3. **Impacto financeiro aproximado**  
   `clientes_salvos ≈ TP × taxa_sucesso_retencao`  
   `receita_preservada ≈ clientes_salvos × MonthlyCharges × meses_restantes`  
   Os valores exatos de custo de oferta e LTV não estão no dataset; o cálculo fica como estimativa para a diretoria.

## Limiar de decisão

O baseline usa limiar **0,5** com `class_weight="balanced"`. Na Etapa 2 o grupo pode revisar o limiar com base em precision/recall, sem mudar a métrica principal de comparação (AUC-ROC).

## O que fica para as próximas etapas

- Repetir as mesmas métricas para Random Forest e MLP
- Validação cruzada
- Tabela comparativa e escolha do campeão

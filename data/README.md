# Dados

## Fonte

Dataset público **Telco Customer Churn** (IBM Sample Data Sets):

- URL: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- Espelho comum no Kaggle: `blastchar/telco-customer-churn`
- Arquivo local: `data/raw/Telco-Customer-Churn.csv`
- SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

São 7.043 clientes de uma operadora fictícia, com 21 colunas (atributos demográficos, serviços contratados, cobrança e o alvo `Churn`).

## Pastas

| Pasta | Conteúdo |
|---|---|
| `raw/` | CSV original, sem alteração |
| `processed/` | `telco_clean.csv`, gerado por `python scripts/train_baseline.py` |

## Como baixar de novo

```bash
python scripts/download_data.py
```

O script confere o checksum. Se o arquivo já existir e estiver íntegro, nada é baixado outra vez.

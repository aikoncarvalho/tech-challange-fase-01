# Próximos passos do grupo

A estrutura do repositório, os dados, o ML Canvas, a EDA e o baseline de Regressão Logística já estão no projeto.

## Etapa 2 — Modelagem e avaliação

- [ ] Treinar Random Forest (ou outro ensemble) com o mesmo split e seed
- [ ] Treinar `MLPClassifier`
- [ ] Aplicar validação cruzada
- [ ] Montar tabela comparativa (Logística vs Árvore vs MLP)
- [ ] Escolher o modelo campeão e salvar `.joblib`
- [ ] Registrar os experimentos (planilha, JSON ou log)

## Etapa 3 — Engenharia e API

- [ ] Refatorar pré-processamento e predição do campeão em `src/`
- [ ] Criar FastAPI com `GET /health` e `POST /predict`
- [ ] Escrever pelo menos dois testes com pytest
- [ ] Atualizar `requirements.txt` com FastAPI, Uvicorn, pytest e httpx

## Etapa 4 — Documentação e vídeo

- [ ] Preencher o Model Card (`docs/model_card.md`)
- [ ] Completar o README com a execução da API
- [ ] Gravar o vídeo STAR (até 5 minutos)


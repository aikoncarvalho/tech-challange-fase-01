"""Compara os três modelos exigidos, escolhe o campeão e salva o resultado.

Uso:  python -m src.train
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.config import COMPARISON_PATH, MODEL_PATH, RANDOM_STATE, TEST_SIZE
from src.data import clean_data, load_raw_data, split_features_target
from src.evaluate import cross_validate_model
from src.preprocess import build_preprocessor


def get_models() -> dict:
    """Os três modelos pedidos no enunciado, do mais simples ao mais complexo.

    Nenhum usa pesos de classe, para que as probabilidades sejam comparáveis e
    reflitam o churn real. A floresta e a rede são contidas contra sobreajuste.
    """
    return {
        "Regressão Logística": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "MLPClassifier": MLPClassifier(
            hidden_layer_sizes=(16,),
            alpha=1.0,
            early_stopping=True,
            max_iter=500,
            random_state=RANDOM_STATE,
        ),
    }


def build_pipeline(model) -> Pipeline:
    """Junta o pré-processamento e o modelo em um só objeto."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def split_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Lê, limpa e separa os dados com o mesmo corte do baseline."""
    X, y = split_features_target(clean_data(load_raw_data()))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def compare_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Validação cruzada estratificada, com as mesmas partes para todos."""
    rows = []
    for name, model in get_models().items():
        scores = cross_validate_model(build_pipeline(model), X, y)
        rows.append(
            {
                "Modelo": name,
                **scores["média"],
                "Desvio AUC-ROC": scores.loc["AUC-ROC", "desvio"],
            }
        )
    return pd.DataFrame(rows)


def choose_champion(results: pd.DataFrame) -> str:
    """Modelo mais simples a até 1 desvio-padrão da maior AUC-ROC.

    ``results`` deve estar ordenado do modelo mais simples ao mais complexo.
    """
    best = results.loc[results["AUC-ROC"].idxmax()]
    minimum = best["AUC-ROC"] - best["Desvio AUC-ROC"]
    return results.loc[results["AUC-ROC"] >= minimum, "Modelo"].iloc[0]


def main() -> None:
    """Compara os modelos só com o treino e grava a tabela e o campeão."""
    X_train, _, y_train, _ = split_data()

    results = compare_models(X_train, y_train)
    champion = choose_champion(results)
    print(results.round(3).to_string(index=False))
    print(f"\nCampeão: {champion}")

    pipeline = build_pipeline(get_models()[champion]).fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    results.to_csv(COMPARISON_PATH, index=False, lineterminator="\n")
    print(f"Modelo salvo em {MODEL_PATH}")


if __name__ == "__main__":
    main()

"""Treina o baseline de Regressão Logística e salva métricas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data import (  # noqa: E402
    clean_data,
    load_raw_data,
    save_processed_data,
    split_features_target,
)
from src.preprocess import build_preprocessor  # noqa: E402


def evaluate(y_true, y_pred, y_proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def main() -> None:
    raw = load_raw_data()
    cleaned = clean_data(raw)
    save_processed_data(cleaned)

    X, y = split_features_target(cleaned)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = evaluate(y_test, y_pred, y_proba)
    metrics.update(
        {
            "model": "LogisticRegression",
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "threshold": 0.5,
        }
    )

    BASELINE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, BASELINE_MODEL_PATH)
    BASELINE_METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Baseline treinado.")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Modelo salvo em: {BASELINE_MODEL_PATH}")
    print(f"Métricas salvas em: {BASELINE_METRICS_PATH}")


if __name__ == "__main__":
    main()

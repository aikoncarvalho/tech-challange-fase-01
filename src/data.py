"""Carga e limpeza do dataset Telco Customer Churn."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from src.config import (
    DATA_SHA256,
    DATA_URL,
    ID_COL,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COL,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw_data(
    destination: Path = RAW_DATA_PATH,
    url: str = DATA_URL,
    expected_sha256: str = DATA_SHA256,
) -> Path:
    """Baixa o CSV bruto se ele ainda não existir e confere o checksum."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        urlretrieve(url, destination)

    actual = _sha256(destination)
    if actual != expected_sha256:
        raise ValueError(
            f"Checksum inesperado para {destination}: {actual}. "
            f"Esperado: {expected_sha256}."
        )
    return destination


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Lê o CSV original, baixando-o se necessário."""
    if not path.exists():
        download_raw_data(path)
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica a limpeza mínima definida na EDA.

    Decisões:
    - `TotalCharges` vem como texto e tem 11 valores em branco, todos com
      `tenure = 0` (clientes novos). Esses casos viram 0.0.
    - `Churn` é convertido para 1 (Yes) e 0 (No).
    - `customerID` é mantido para rastreio e removido só na modelagem.
    """
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    tenure_zero = cleaned["tenure"] == 0
    cleaned.loc[tenure_zero, "TotalCharges"] = cleaned.loc[
        tenure_zero, "TotalCharges"
    ].fillna(0.0)

    if cleaned["TotalCharges"].isna().any():
        missing = int(cleaned["TotalCharges"].isna().sum())
        raise ValueError(
            f"Ainda existem {missing} valores ausentes em TotalCharges "
            "após a limpeza."
        )

    if cleaned[TARGET_COL].dtype == object or str(cleaned[TARGET_COL].dtype) == "str":
        cleaned[TARGET_COL] = (cleaned[TARGET_COL] == "Yes").astype(int)

    cleaned = cleaned.drop_duplicates()
    return cleaned.reset_index(drop=True)


def save_processed_data(
    df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def split_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X e y, removendo o identificador do cliente."""
    features = df.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
    target = df[TARGET_COL]
    return features, target

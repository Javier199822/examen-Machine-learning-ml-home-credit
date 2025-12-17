import os
import json
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from joblib import load
from fastapi import FastAPI
from pydantic import BaseModel, Field


# =========================
# Paths y carga de artifacts
# =========================
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ART_DIR = os.path.join(ROOT, "artifacts")

MODEL_PATH = os.path.join(ART_DIR, "champion_model.joblib")
SCHEMA_PATH = os.path.join(ART_DIR, "feature_schema.json")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"No se encontró el modelo en: {MODEL_PATH}")

if not os.path.exists(SCHEMA_PATH):
    raise FileNotFoundError(f"No se encontró el schema en: {SCHEMA_PATH}")

model = load(MODEL_PATH)

with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
    schema = json.load(f)

ALL_COLUMNS = schema.get("all_columns", [])
# Nota: num_cols y cat_cols son informativos, el pipeline ya sabe qué hacer
NUM_COLS = schema.get("num_cols", [])
CAT_COLS = schema.get("cat_cols", [])


# =========================
# FastAPI app
# =========================
app = FastAPI(
    title="Home Credit Risk API",
    version="1.0",
    description=(
        "API REST para evaluar riesgo de incumplimiento (default) en solicitudes de crédito "
        "usando un modelo entrenado con Home Credit Default Risk."
    )
)


# =========================
# Modelos Pydantic
# =========================
class RiskRequest(BaseModel):
    """
    Recibe un diccionario con features del solicitante.
    Debe coincidir con las columnas usadas en el entrenamiento (feature_schema.json).
    """
    features: Dict[str, Any] = Field(
        ...,
        example={
            "AMT_INCOME_TOTAL": 180000.0,
            "AMT_CREDIT": 450000.0,
            "DAYS_BIRTH": -12000,
            "NAME_CONTRACT_TYPE": "Cash loans"
        }
    )


class RiskResponse(BaseModel):
    probability_default: float
    decision: str
    threshold_approve: float
    threshold_reject: float
    notes: Optional[str] = None


# =========================
# Helpers
# =========================
def build_dataframe(payload: Dict[str, Any]) -> pd.DataFrame:
    """
    Convierte el diccionario de entrada en DataFrame y asegura todas las columnas esperadas.
    - Si faltan columnas, las crea con NaN (el pipeline imputará).
    - Si sobran columnas, las ignora para evitar errores.
    """
    df = pd.DataFrame([payload])

    
    if not ALL_COLUMNS:
        return df

    # Agregar columnas faltantes
    for col in ALL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    # Dejar SOLO columnas esperadas (evita ruido)
    df = df[ALL_COLUMNS]
    return df


def decision_from_probability(p: float, approve_thr=0.20, reject_thr=0.35) -> str:
    """
    Regla de negocio (para pauta):
    - p < 0.20  -> APROBAR
    - 0.20-0.35 -> REVISIÓN MANUAL
    - p >= 0.35 -> RECHAZAR
    """
    if p < approve_thr:
        return "APROBAR"
    elif p < reject_thr:
        return "REVISIÓN MANUAL"
    else:
        return "RECHAZAR"


# =========================
# Endpoints
# =========================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "n_expected_features": len(ALL_COLUMNS)
    }


@app.post("/evaluate_risk", response_model=RiskResponse)
def evaluate_risk(req: RiskRequest):
    # Umbrales definidos por consigna
    approve_thr = 0.20
    reject_thr = 0.35

    X = build_dataframe(req.features)

    # Predicción: probabilidad de clase positiva (default)
    proba = float(model.predict_proba(X)[:, 1][0])

    decision = decision_from_probability(proba, approve_thr=approve_thr, reject_thr=reject_thr)

    return RiskResponse(
        probability_default=round(proba, 6),
        decision=decision,
        threshold_approve=approve_thr,
        threshold_reject=reject_thr,
        notes="Regla: <0.20 APROBAR | 0.20-0.35 REVISIÓN MANUAL | >=0.35 RECHAZAR"
    )

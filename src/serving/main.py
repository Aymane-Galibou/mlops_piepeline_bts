import logging
import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
import mlflow
import pandas as pd

from pipeline.build_categories import align_categories, build_category_map
from pipeline.static_data import CATEGORICAL_COLS, FEATURE_COLS, model_name
from serving.validation import LightGbmInput

load_dotenv()
logger = logging.getLogger("uvicorn.error")

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "candidate")
MODEL_VERSION = os.getenv("MLFLOW_MODEL_VERSION")  # Optional override, e.g. "1"

mlflow.set_tracking_uri(TRACKING_URI)

model = None
model_uri = (
    f"models:/{model_name}/{MODEL_VERSION}"
    if MODEL_VERSION
    else f"models:/{model_name}@{MODEL_ALIAS}"
)

try:
    model = mlflow.lightgbm.load_model(model_uri)
    logger.info("Loaded MLflow model from %s", model_uri)
except Exception as exc:
    logger.exception("Failed to load MLflow model from %s: %s", model_uri, exc)
    model = None

app = FastAPI(title=f"{model_name} Serving API")


def _prepare_features(payload: LightGbmInput) -> pd.DataFrame:
    row = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
    df = pd.DataFrame([row])
    df.columns = [c.lower() for c in df.columns]

    expected_features = model.feature_name() if model is not None else FEATURE_COLS
    for col in expected_features:
        if col not in df.columns:
            df[col] = None

    df = df[expected_features].copy()
    active_cats = [c for c in CATEGORICAL_COLS if c in expected_features]
    for col in active_cats:
        df[col] = df[col].astype("category")
    return df


@app.get("/")
def redirect_response():
    return RedirectResponse(url="/welcome")


@app.get("/welcome")
def welcome():
    if model is not None:
        return {
            "ok": True,
            "description": "welcome to the /welcome endpoint",
            "model_uri": model_uri,
            "features": model.feature_name(),
        }
    return {
        "ok": False,
        "description": "We couldn't load the model due to issues",
        "model_uri": model_uri,
    }


@app.get("/health/{item_id}")
def health(item_id: int):
    return {
        "ok": True,
        "description": "health check endpoint",
        "model_loaded": model is not None,
        "parameter": item_id,
    }


@app.post("/predict/")
async def calculate_prediction(input: LightGbmInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded from {model_uri}",
        )

    X = _prepare_features(input)
    prob = float(model.predict(X)[0])
    return {
        "model_uri": model_uri,
        "delay_probability": prob,
        "predicted_delayed": int(prob >= 0.5),
    }
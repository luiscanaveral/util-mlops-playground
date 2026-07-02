#!/usr/bin/env python3
"""
FastAPI Model Serving Application
==================================
Serves the trained Random Forest model via REST API.
Includes endpoints for prediction, health check, and model info.

Usage:
    uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
"""

import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MLOps Iris Classifier API",
    description="Serves a trained Random Forest model with monitoring integration",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths (overridable via environment variables)
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pkl")
CONFIG_PATH = os.environ.get("CONFIG_PATH", "configs/preprocess_config.json")

# Global state (loaded at startup)
model = None
preprocess_config = None
feature_names = []


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class IrisFeatures(BaseModel):
    """Iris flower measurements following sklearn's Iris dataset schema."""
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class PredictionResponse(BaseModel):
    prediction: int
    class_name: str
    probabilities: List[float]
    model_version: str


class BatchPredictionInput(BaseModel):
    samples: List[IrisFeatures]


class BatchPredictionResponse(BaseModel):
    predictions: List[int]
    class_names: List[str]
    probabilities: List[List[float]]
    n_samples: int


# ---------------------------------------------------------------------------
# Startup Event
# ---------------------------------------------------------------------------


@app.on_event("startup")
def load_model_and_config():
    """Load model and preprocessing config at app startup."""
    global model, preprocess_config, feature_names

    if not os.path.exists(MODEL_PATH):
        print(f"WARNING: Model not found at {MODEL_PATH}")
        return

    try:
        model_dict = joblib.load(MODEL_PATH)
        model = model_dict["model"]
        feature_names = model_dict.get("feature_names", [])
        print(f"Model loaded from {MODEL_PATH}")
        print(f"Model type: {type(model).__name__}")
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return

    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH) as f:
                preprocess_config = json.load(f)
            print(f"Preprocess config loaded from {CONFIG_PATH}")
        except Exception as e:
            print(f"WARNING: Could not load config: {e}")
    else:
        print(f"WARNING: Config not found at {CONFIG_PATH}")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _get_class_name(prediction: int) -> str:
    """Map numeric prediction to Iris species name."""
    mapping = {0: "setosa", 1: "versicolor", 2: "virginica"}
    return mapping.get(prediction, "unknown")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/info", tags=["System"])
def model_info():
    return {
        "model_loaded": model is not None,
        "model_type": type(model).__name__ if model else None,
        "model_path": MODEL_PATH,
        "feature_names": feature_names,
        "n_features": len(feature_names),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([features.dict()])
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0].tolist()
    return PredictionResponse(
        prediction=int(pred),
        class_name=_get_class_name(int(pred)),
        probabilities=proba,
        model_version="1.0",
    )


@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Prediction"])
def batch_predict(data: BatchPredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    records = [s.dict() for s in data.samples]
    df = pd.DataFrame(records)
    predictions = model.predict(df).tolist()
    probabilities = model.predict_proba(df).tolist()
    return BatchPredictionResponse(
        predictions=predictions,
        class_names=[_get_class_name(int(p)) for p in predictions],
        probabilities=probabilities,
        n_samples=len(predictions),
    )


@app.get("/", tags=["UI"])
def root():
    return {
        "message": "MLOps Iris Classifier API",
        "docs": "/docs",
        "endpoints": {
            "GET /health": "Health check",
            "GET /info": "Model metadata",
            "POST /predict": "Single prediction",
            "POST /batch_predict": "Batch prediction",
        },
    }

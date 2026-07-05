from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError, field_validator


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("smart-agriculture-api")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_tuned_model.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
SHAP_PATH = MODEL_DIR / "shap_data.npz"

CROP_TYPES = {"Rice": 0, "Wheat": 1, "Maize": 2, "Cotton": 3, "Sugarcane": 4}
SOIL_TYPES = {"Clay": 0, "Loam": 1, "Sandy": 2, "Silt": 3}
IRRIGATION_TYPES = {"Drip": 0, "Sprinkler": 1, "Flood": 2}
PESTICIDE_USED = {"No": 0, "Yes": 1}
CLASS_LABELS = {0: "No Pest/Disease", 1: "Pest/Disease Likely"}


class PredictionInput(BaseModel):
    Crop_Type: int = Field(..., ge=0, le=4)
    Soil_Type: int = Field(..., ge=0, le=3)
    Temperature: float = Field(..., ge=-10, le=60)
    Humidity: float = Field(..., ge=0, le=100)
    Rainfall: float = Field(..., ge=0, le=1000)
    Soil_Moisture: float = Field(..., ge=0, le=100)
    pH_Level: float = Field(..., ge=0, le=14)
    Nitrogen_Level: float = Field(..., ge=0, le=500)
    Phosphorus_Level: float = Field(..., ge=0, le=500)
    Potassium_Level: float = Field(..., ge=0, le=500)
    Irrigation_Type: int = Field(..., ge=0, le=2)
    Pesticide_Used: int = Field(..., ge=0, le=1)
    Previous_Yield_MT: float = Field(..., ge=0, le=100)
    NPK_Total: float | None = Field(None, ge=0, le=1500)
    Temp_Humidity_Index: float | None = Field(None, ge=0, le=6000)

    @field_validator("*", mode="before")
    @classmethod
    def reject_blank_values(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            raise ValueError("blank values are not allowed")
        return value

    def as_feature_dict(self) -> dict[str, Any]:
        data = self.model_dump()
        if data["NPK_Total"] is None:
            data["NPK_Total"] = (
                data["Nitrogen_Level"]
                + data["Phosphorus_Level"]
                + data["Potassium_Level"]
            )
        if data["Temp_Humidity_Index"] is None:
            data["Temp_Humidity_Index"] = data["Temperature"] * data["Humidity"]
        return data


class PredictionOutput(BaseModel):
    prediction: int
    label: str
    confidence: float = Field(..., ge=0, le=1)
    probabilities: dict[str, float]


class BatchPredictionOutput(BaseModel):
    row: int
    prediction: int
    label: str
    confidence: float = Field(..., ge=0, le=1)
    probabilities: dict[str, float]


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float


app = FastAPI(
    title="Smart Agriculture Pest & Disease Prediction API",
    description=(
        "Production API for predicting crop pest or disease risk from "
        "agronomic and soil condition features."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_artifacts() -> tuple[Any, Any, np.lib.npyio.NpzFile | None]:
    try:
        loaded_model = joblib.load(MODEL_PATH)
        loaded_scaler = joblib.load(SCALER_PATH)
        logger.info("Loaded model from %s", MODEL_PATH)
        logger.info("Loaded scaler from %s", SCALER_PATH)
    except Exception as exc:
        logger.exception("Failed to load model artifacts")
        raise RuntimeError(f"Could not load model artifacts: {exc}") from exc

    loaded_shap = None
    if SHAP_PATH.exists():
        try:
            loaded_shap = np.load(SHAP_PATH, allow_pickle=True)
            logger.info("Loaded SHAP data from %s", SHAP_PATH)
        except Exception:
            logger.exception("SHAP data could not be loaded; feature importance disabled")

    return loaded_model, loaded_scaler, loaded_shap


model, scaler, shap_data = load_artifacts()
FEATURE_NAMES = list(getattr(scaler, "feature_names_in_", PredictionInput.model_fields.keys()))


def normalize_category(value: Any, mapping: dict[str, int], field_name: str) -> int:
    if pd.isna(value):
        raise ValueError(f"{field_name} is required")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in mapping:
            return mapping[stripped]
        if stripped.isdigit():
            return int(stripped)
        raise ValueError(f"{field_name} must be one of: {', '.join(mapping)}")
    return int(value)


def frame_from_inputs(inputs: list[PredictionInput]) -> pd.DataFrame:
    records = [item.as_feature_dict() for item in inputs]
    return pd.DataFrame(records, columns=FEATURE_NAMES)


def predict_frame(df: pd.DataFrame) -> list[PredictionOutput]:
    scaled = scaler.transform(df[FEATURE_NAMES])
    probabilities = model.predict_proba(scaled)
    classes = [int(value) for value in getattr(model, "classes_", [0, 1])]

    results = []
    for row_probabilities in probabilities:
        best_index = int(np.argmax(row_probabilities))
        predicted_class = classes[best_index]
        probability_map = {
            CLASS_LABELS.get(class_id, str(class_id)): float(probability)
            for class_id, probability in zip(classes, row_probabilities)
        }
        results.append(
            PredictionOutput(
                prediction=predicted_class,
                label=CLASS_LABELS.get(predicted_class, str(predicted_class)),
                confidence=float(row_probabilities[best_index]),
                probabilities=probability_map,
            )
        )
    return results


def parse_csv_payload(df: pd.DataFrame) -> list[PredictionInput]:
    missing_columns = [column for column in FEATURE_NAMES if column not in df.columns]
    optional_engineered = {"NPK_Total", "Temp_Humidity_Index"}
    missing_required = [column for column in missing_columns if column not in optional_engineered]
    if missing_required:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required CSV columns: {', '.join(missing_required)}",
        )

    working = df.copy()
    working["Crop_Type"] = working["Crop_Type"].apply(
        lambda value: normalize_category(value, CROP_TYPES, "Crop_Type")
    )
    working["Soil_Type"] = working["Soil_Type"].apply(
        lambda value: normalize_category(value, SOIL_TYPES, "Soil_Type")
    )
    working["Irrigation_Type"] = working["Irrigation_Type"].apply(
        lambda value: normalize_category(value, IRRIGATION_TYPES, "Irrigation_Type")
    )
    working["Pesticide_Used"] = working["Pesticide_Used"].apply(
        lambda value: normalize_category(value, PESTICIDE_USED, "Pesticide_Used")
    )

    records = []
    errors = []
    for row_number, payload in enumerate(working.to_dict(orient="records"), start=1):
        try:
            records.append(PredictionInput(**payload))
        except ValidationError as exc:
            errors.append({"row": row_number, "errors": exc.errors()})

    if errors:
        raise HTTPException(status_code=422, detail=errors[:20])
    return records


@app.get("/", summary="Health check")
async def read_root() -> dict[str, str]:
    return {"status": "ok", "message": "Smart Agriculture API is running"}


@app.get("/health", summary="Readiness check")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "feature_count": len(FEATURE_NAMES),
        
    }


@app.get("/metadata", summary="Get model input metadata")
async def metadata() -> dict[str, Any]:
    return {
        "features": FEATURE_NAMES,
        "categories": {
            "Crop_Type": CROP_TYPES,
            "Soil_Type": SOIL_TYPES,
            "Irrigation_Type": IRRIGATION_TYPES,
            "Pesticide_Used": PESTICIDE_USED,
        },
        "class_labels": CLASS_LABELS,
        "docs_url": "/docs",
    }


@app.post("/predict", response_model=PredictionOutput, summary="Predict one record")
async def predict(data: PredictionInput) -> PredictionOutput:
    try:
        result = predict_frame(frame_from_inputs([data]))[0]
        logger.info("Single prediction: %s with %.3f confidence", result.label, result.confidence)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Single prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post(
    "/predict_csv",
    response_model=list[BatchPredictionOutput],
    summary="Predict records from CSV",
)
async def predict_csv(file: UploadFile = File(...)) -> list[BatchPredictionOutput]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted")

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        inputs = parse_csv_payload(df)
        predictions = predict_frame(frame_from_inputs(inputs))
        logger.info("Batch prediction completed for %s records", len(predictions))
        return [
            BatchPredictionOutput(row=index, **prediction.model_dump())
            for index, prediction in enumerate(predictions, start=1)
        ]
    except HTTPException:
        raise
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8 encoded") from exc
    except pd.errors.ParserError as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("CSV prediction failed")
        raise HTTPException(status_code=500, detail=f"CSV prediction failed: {exc}") from exc


@app.get(
    "/feature_importance",
    response_model=list[FeatureImportanceItem],
    summary="Get global feature importance",
)
async def get_feature_importance() -> list[FeatureImportanceItem]:
    if shap_data is not None:
        shap_values = shap_data["shap_values"]
        features = [str(feature) for feature in shap_data["features"]]
        average_importance = np.mean(np.abs(shap_values), axis=0)
        importance = [
            FeatureImportanceItem(feature=feature, importance=float(score))
            for feature, score in zip(features, average_importance)
        ]
    elif hasattr(model, "feature_importances_"):
        importance = [
            FeatureImportanceItem(feature=feature, importance=float(score))
            for feature, score in zip(FEATURE_NAMES, model.feature_importances_)
        ]
    else:
        raise HTTPException(status_code=404, detail="Feature importance is not available")

    return sorted(importance, key=lambda item: item.importance, reverse=True)

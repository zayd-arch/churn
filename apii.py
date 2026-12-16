from contextlib import asynccontextmanager
import json
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
import joblib
import pandas as pd
from pydantic import BaseModel


class DataInput(BaseModel):
    Gender: str
    Senior_Citizen: str
    Partner: str
    Dependents: str
    Phone_Service: str
    Multiple_Lines: str
    Internet_Service: str
    Online_Security: str
    Online_Backup: str
    Device_Protection: str
    Tech_Support: str
    Streaming_TV: str
    Streaming_Movies: str
    Contract: str
    Paperless_Billing: str
    Payment_Method: str


class PredictionRes(BaseModel):
    roc_auc: float
    f1_score: float
    clf_report: str
    best_params: str
    class_idx: int
    predicted_class: str


COLUMN_RENAME_MAP: dict[str, str] = {
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load("churn_lr_pipeline.joblib")
    with open("metrics.json", encoding="utf-8") as f:
        app.state.metrics = json.load(f)
    app.state.target_names = ["no", "yes"]
    try:
        yield
    finally:
        app.state.model = None
        app.state.metrics = None


app = FastAPI(lifespan=lifespan)


@app.post("/predict_churn", response_model=PredictionRes)
def predict(payload: DataInput, request: Request) -> PredictionRes:
    model = getattr(request.app.state, "model", None)
    metrics: dict[str, Any] | None = getattr(request.app.state, "metrics", None)
    target_names: list[str] = getattr(
        request.app.state, "target_names", ["no", "yes"]
    )

    if model is None or metrics is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or metrics not loaded",
        )

    features = pd.DataFrame([payload.model_dump()])
    if COLUMN_RENAME_MAP:
        features = features.rename(columns=COLUMN_RENAME_MAP)

    try:
        idx = int(model.predict(features)[0])
        predicted_class = target_names[idx]
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Prediction failed: {exc}",
        ) from exc

    best_params = metrics.get("best_params", {})
    best_params_str = (
        best_params if isinstance(best_params, str) else json.dumps(best_params)
    )

    return PredictionRes(
        roc_auc=float(metrics["roc_auc"]),
        f1_score=float(metrics["f1_score"]),
        clf_report=str(metrics["classification_report"]),
        best_params=best_params_str,
        class_idx=idx,
        predicted_class=predicted_class,
    )

import os

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Cancer_Detection_Experiment")
MODEL_URI = os.getenv("MLFLOW_MODEL_URI")

mlflow.set_tracking_uri(TRACKING_URI)


def load_selected_model():
    """Load an explicitly configured model, or the highest-recall run in MLflow."""
    model_uri = MODEL_URI
    if not model_uri:
        client = MlflowClient(tracking_uri=TRACKING_URI)
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            raise RuntimeError(
                "MLflow experiment not found. Run 'python src/train.py' from the "
                "repository root before starting the API."
            )

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.recall_malignant DESC", "metrics.f1_malignant DESC"],
            max_results=1,
        )
        if not runs:
            raise RuntimeError(
                "No trained MLflow runs found. Run 'python src/train.py' first."
            )
        model_uri = f"runs:/{runs[0].info.run_id}/model"

    print(f"Loading MLflow model: {model_uri}")
    return mlflow.pyfunc.load_model(model_uri)


model = load_selected_model()
app = FastAPI(title="Breast Cancer Detection API")


class CancerData(BaseModel):
    radius_mean: float
    texture_mean: float
    perimeter_mean: float
    area_mean: float
    smoothness_mean: float
    compactness_mean: float
    concavity_mean: float
    concave_points_mean: float
    symmetry_mean: float
    fractal_dimension_mean: float
    radius_se: float
    texture_se: float
    perimeter_se: float
    area_se: float
    smoothness_se: float
    compactness_se: float
    concavity_se: float
    concave_points_se: float
    symmetry_se: float
    fractal_dimension_se: float
    radius_worst: float
    texture_worst: float
    perimeter_worst: float
    area_worst: float
    smoothness_worst: float
    compactness_worst: float
    concavity_worst: float
    concave_points_worst: float
    symmetry_worst: float
    fractal_dimension_worst: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: CancerData):
    try:
        feature_frame = pd.DataFrame([data.model_dump()])
        prediction = model.predict(feature_frame)
        return {"prediction": prediction.tolist()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Model prediction failed.") from exc

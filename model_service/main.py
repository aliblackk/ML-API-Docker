from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from typing import Optional


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


app = FastAPI(title="Iris ML API")

MODEL_PATH = "model/iris_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    load_error: Optional[str] = None
except Exception as e:
    model = None
    load_error = str(e)

CLASS_NAMES = ["setosa", "versicolor", "virginica"]


@app.get("/")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: IrisFeatures):
    """Make a prediction from the 4 iris features.

    Request JSON example:
    {
      "sepal_length": 5.1,
      "sepal_width": 3.5,
      "petal_length": 1.4,
      "petal_width": 0.2
    }
    """
    if model is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded: {load_error}")

    X = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]])

    try:
        pred = model.predict(X)
        pred_index = int(pred[0])
        pred_name = CLASS_NAMES[pred_index] if pred_index < len(CLASS_NAMES) else str(pred_index)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X).tolist()

        return {"prediction": pred_name, "prediction_index": pred_index, "probabilities": proba}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
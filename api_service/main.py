from fastapi import FastAPI, HTTPException
import requests

app = FastAPI(title="API Gateway")

MODEL_URL = "http://model_service:80/predict"


@app.get("/get-predict")
def get_predict():
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    try:
        response = requests.post(MODEL_URL, json=payload)
        return response.json()

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
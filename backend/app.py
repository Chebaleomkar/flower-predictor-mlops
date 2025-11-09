from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import numpy as np
import tensorflow as tf
import joblib
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Iris Predictor")

origins = [
    "http://localhost:3000",  # for local dev
    "https://flower-predictor-iris-ann-mlops-elouce8l8.vercel.app",  # your Vercel frontend
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,           # allow only trusted domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load model and scaler at startup
MODEL_PATH = "models/iris_model.h5"
SCALER_PATH = "models/scaler.pkl"  # optional

model = tf.keras.models.load_model(MODEL_PATH)

scaler = None
try:
    scaler = joblib.load(SCALER_PATH)
    print("Loaded scaler from", SCALER_PATH)
except Exception as e:
    print("No scaler loaded (if you used a scaler during training, save it to models/scaler.pkl).", e)

# Keep the label mapping consistent with your training
LABELS = {0: "setosa", 1: "versicolor", 2: "virginica"}

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.post("/predict")
def predict(iris: IrisFeatures):
    features = np.array([[iris.sepal_length, iris.sepal_width, iris.petal_length, iris.petal_width]], dtype=float)
    if scaler is not None:
        features = scaler.transform(features)
    preds = model.predict(features)  # shape (1, num_classes) or (1,1)
    # Handle both probabilities or direct class predictions
    if preds.shape[-1] > 1:
        class_idx = int(np.argmax(preds, axis=1)[0])
        probability = float(np.max(preds))
    else:
        # binary / single-output
        class_idx = int(np.round(preds[0][0]))
        probability = float(preds[0][0])
    return {"class_index": class_idx, "class_name": LABELS.get(class_idx, str(class_idx)), "confidence": probability}

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}

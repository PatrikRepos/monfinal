"""Tiny FastAPI app that serves the classifier so the API can call it."""

from fastapi import FastAPI
from predict import Classifier
from pydantic import BaseModel, Field

clf = Classifier()

app = FastAPI(title="BANKING77 model service", version="0.1.0")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok", "intents": len(clf.id2label)}


@app.post("/predict")
def predict(req: PredictRequest):
    return clf.predict(req.text).to_dict()

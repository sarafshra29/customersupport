from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

app = FastAPI()

model = joblib.load("model.pkl")
vectorizer = joblib.load("features.pkl")

class TicketInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Ticket Classifier API Running"}

@app.post("/predict")
def predict(data: TicketInput):
    text_vector = vectorizer.transform([data.text])
    prediction = model.predict(text_vector)
    return {"prediction": str(prediction[0])}
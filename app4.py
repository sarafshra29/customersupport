from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

# Load trained model

model = joblib.load("model.pkl")

class TicketInput(BaseModel):
text: str

@app.get("/")
def home():
return {"message": "Ticket Classifier API Running"}

@app.post("/predict")
def predict(data: TicketInput):

```
prediction = model.predict([data.text])

return {
    "prediction": str(prediction[0])
}
```



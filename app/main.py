# app/main.py
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import pickle
import os

# App and Template Setup
app = FastAPI()
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))

# Load Model and Vectorizer
with open(os.path.join(os.path.dirname(__file__), "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(os.path.dirname(__file__), "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

# ✅ HTML Homepage Route
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# ✅ Prediction API Route
class ReviewInput(BaseModel):
    review: str

@app.post("/predict/")
async def predict_sentiment(data: ReviewInput):
    review = data.review.lower()
    review_vector = vectorizer.transform([review])
    prediction = model.predict(review_vector)[0]
    return {"sentiment": prediction}

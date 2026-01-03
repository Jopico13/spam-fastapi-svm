from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pickle

app = FastAPI()

# Templates
templates = Jinja2Templates(directory="templates")

# Load model
MODEL_PATH = "model.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    email = data.get("email")

    if not email:
        return {"error": "Email kosong"}

    prediction = model.predict([email])[0]
    confidence = model.predict_proba([email])[0].max()

    return {
        "prediction": "spam" if prediction == 1 else "ham",
        "confidence": round(float(confidence), 2)
    }
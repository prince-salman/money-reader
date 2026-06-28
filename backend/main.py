from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import random
import time

app = FastAPI(title="Money Reader API")

# Setup CORS to allow requests from the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For prototyping, allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mock data for demonstration
MOCK_CURRENCIES = [
    {"value": 1000, "label": "Seribu Rupiah"},
    {"value": 2000, "label": "Dua Ribu Rupiah"},
    {"value": 5000, "label": "Lima Ribu Rupiah"},
    {"value": 10000, "label": "Sepuluh Ribu Rupiah"},
    {"value": 20000, "label": "Dua Puluh Ribu Rupiah"},
    {"value": 50000, "label": "Lima Puluh Ribu Rupiah"},
    {"value": 100000, "label": "Seratus Ribu Rupiah"},
    {"value": 0, "label": "Uang tidak terdeteksi"}
]

@app.get("/")
def read_root():
    return {"message": "Money Reader API is running. Send POST to /predict"}

@app.post("/predict")
async def predict_currency(image: UploadFile = File(...)):
    # In a real application, you would:
    # 1. Read the image bytes: contents = await image.read()
    # 2. Pass the image to a TensorFlow/Keras or PyTorch model.
    # 3. Get the prediction result.
    
    # For this prototype, we will simulate a delay and return a random result
    time.sleep(1) # Simulate processing time
    
    # Let's heavily weight it towards success (80% chance of detecting something)
    is_success = random.random() < 0.8
    if is_success:
        result = random.choice(MOCK_CURRENCIES[:-1]) # Pick a random currency
    else:
        result = MOCK_CURRENCIES[-1] # "Uang tidak terdeteksi"
        
    return {
        "success": True,
        "filename": image.filename,
        "prediction": result
    }

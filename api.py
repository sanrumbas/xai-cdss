from fastapi import FastAPI, UploadFile, File
import shutil
from predict import predict

app = FastAPI()

@app.post("/predict/")
async def predict_api(file: UploadFile = File(...)):
    with open("temp.jpg", "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result, confidence = predict("temp.jpg")

    return {
        "prediction": result,
        "confidence": confidence
    }
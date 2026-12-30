
from fastapi import FastAPI, UploadFile, File, HTTPException
from app.services.dataset_service import inspect_dataset
import os
import shutil

app = FastAPI(
    title="ML Model Hub",
    description="A platform for training and evaluating machine learning models.",
    version="0.1.0"
)

UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Welcome to ML Model Hub!",
        "status": "Backend is running"
    }


@app.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are allowed"
        )

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        dataset_info = inspect_dataset(file_path)

        return {
            "filename": file.filename,
            "dataset_info": dataset_info
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process dataset: {str(e)}"
        )

    finally:
        await file.close()

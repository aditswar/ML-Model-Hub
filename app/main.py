from fastapi import FastAPI, UploadFile, File, HTTPException
from app.services.dataset_service import inspect_dataset
import os
import shutil
from pathlib import Path
from pydantic import BaseModel
from app.services.dataset_service import inspect_dataset, prepare_data

app = FastAPI(
    title="ML Model Hub",
    description="A platform for training and evaluating machine learning models.",
    version="0.1.0"
)

UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)

class TargetSelectionRequest(BaseModel):
    filename: str
    target_column: str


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

@app.post("/select-target")
def select_target(request: TargetSelectionRequest):

    # Validate the filename to prevent accessing files outside uploads/
    filename = request.filename

    if Path(filename).name != filename or not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid CSV filename"
        )

    file_path = Path(UPLOAD_DIR) / filename

    # Check whether the uploaded dataset exists
    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Dataset not found. Please upload it first."
        )

    try:
        X, y = prepare_data(str(file_path), request.target_column)

        return {
            "message": "Target column selected successfully",
            "filename": filename,
            "target_column": y.name,
            "feature_columns": X.columns.tolist(),
            "total_rows": len(X)
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
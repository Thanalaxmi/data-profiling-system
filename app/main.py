from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from app.llm_summary import generate_summary

import pandas as pd
import os
import uuid
import logging
import zipfile
import shutil

from app.image_engine import process_images
from app.profiler import profile_data
from app.decision_engine import decide_actions
from app.cleaning_engine import clean_data
from app.validation_engine import validate_data

app = FastAPI()

# 🌐 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 📜 Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 📁 Folders
UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "processed"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# 🔁 Global State
latest_df = None
latest_file_id = None
latest_profile = None
latest_data_type = None
latest_folder_path = None


# 🔄 Background Profiling
def run_profiling(df):
    global latest_profile
    logger.info("Profiling started...")
    latest_profile = profile_data(df)
    logger.info("Profiling completed!")


# 📤 Upload API
@app.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    data_type: str = "text"
):
    global latest_df, latest_file_id, latest_profile, latest_data_type, latest_folder_path

    try:
        file_id = str(uuid.uuid4())
        safe_name = file.filename.replace(" ", "_")

        folder_path = os.path.join(UPLOAD_FOLDER, file_id)
        os.makedirs(folder_path, exist_ok=True)

        file_path = os.path.join(folder_path, safe_name)

        with open(file_path, "wb") as f:
            f.write(await file.read())

        logger.info(f"File uploaded: {file.filename}")

        latest_data_type = data_type
        latest_file_id = file_id
        latest_folder_path = folder_path

        # 🧠 TEXT DATA
        if data_type == "text":

            if not (file.filename.endswith(".csv") or file.filename.endswith(".xlsx")):
                raise HTTPException(status_code=400, detail="Only CSV and Excel files are supported")

            try:
                if file.filename.endswith(".csv"):
                    try:
                        latest_df = pd.read_csv(file_path)
                    except:
                        latest_df = pd.read_csv(file_path, encoding="latin1")
                else:
                    latest_df = pd.read_excel(file_path)
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

            latest_profile = None
            background_tasks.add_task(run_profiling, latest_df)

            return {
                "message": "Text dataset uploaded. Profiling started...",
                "file_id": file_id,
                "rows": latest_df.shape[0],
                "columns": latest_df.shape[1]
            }

        # 🖼️ IMAGE DATA
        else:
            return {
                "message": "Image uploaded successfully",
                "file_id": file_id,
                "type": "image"
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 📊 Profile API
@app.get("/profile")
def get_profile():
    global latest_profile, latest_file_id

    if latest_profile is None:
        return {"status": "processing"}

    return {
        "status": "completed",
        "file_id": latest_file_id,
        "profile": latest_profile
    }


# 🚀 FULL PIPELINE
@app.get("/full_pipeline")
def full_pipeline():
    global latest_df, latest_file_id, latest_data_type, latest_folder_path

    if latest_data_type is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded")

    try:
        logger.info("Pipeline started")

        # 🖼️ IMAGE PIPELINE
        if latest_data_type == "image":

            original_folder = os.path.join(latest_folder_path, "original")
            os.makedirs(original_folder, exist_ok=True)

            for file in os.listdir(latest_folder_path):
                src = os.path.join(latest_folder_path, file)

                if os.path.isfile(src) and not file.startswith("aug_"):
                    shutil.copy(src, os.path.join(original_folder, file))

            result = process_images(latest_folder_path)
            processed_folder = result["processed_folder"]

            zip_path = os.path.join(PROCESSED_FOLDER, f"{latest_file_id}_images.zip")

            with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
                for file in os.listdir(processed_folder):
                    file_path = os.path.join(processed_folder, file)

                    if os.path.isfile(file_path):
                        zipf.write(file_path, file)

            return FileResponse(zip_path, filename="processed_images.zip")

        # 🧠 TEXT PIPELINE
        if latest_df is None:
            raise HTTPException(status_code=400, detail="No text dataset")

        initial_report = profile_data(latest_df)
        actions = decide_actions(initial_report)
        cleaned_df = clean_data(latest_df, actions)
        validation = validate_data(cleaned_df)

        cleaned_path = os.path.join(latest_folder_path, "cleaned.csv")
        cleaned_df.to_csv(cleaned_path, index=False)

        zip_path = os.path.join(PROCESSED_FOLDER, f"{latest_file_id}.zip")

        with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(cleaned_path, "cleaned.csv")

        return FileResponse(zip_path, filename="cleaned_dataset.zip")

    except Exception as e:
        logger.error(str(e))
        raise HTTPException(status_code=500, detail=str(e))


# 🤖 LLM SUMMARY API
@app.get("/llm_summary")
def llm_summary():
    global latest_df, latest_file_id, latest_data_type

    if latest_data_type is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded")

    try:
        if latest_data_type == "image":
            return {"summary": "Only for text datasets"}

        sample_df = latest_df.sample(min(200, len(latest_df)))

        before_report = profile_data(sample_df)
        actions = decide_actions(before_report)
        cleaned_df = clean_data(sample_df, actions)
        after_report = profile_data(cleaned_df)

        summary = generate_summary(before_report, after_report, actions, sample_df)

        return {
            "file_id": latest_file_id,
            "summary": summary,
            "actions_used": actions
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 📊 VISUALIZATION API (NEW)
@app.get("/visualization")
def get_visualization():
    global latest_df, latest_data_type

    if latest_data_type is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded")

    try:
        if latest_data_type == "image":
            return {"message": "Only for text datasets"}

        df_sample = latest_df.sample(min(200, len(latest_df)))

        before_report = profile_data(df_sample)
        actions = decide_actions(before_report)
        cleaned_df = clean_data(df_sample, actions)
        after_report = profile_data(cleaned_df)

        return {
            "missing_values": {
                "before": {k: v["percentage"] for k, v in before_report["missing_values"].items()},
                "after": {k: v["percentage"] for k, v in after_report["missing_values"].items()}
            },
            "outliers": {
                "before": before_report.get("outliers", {}),
                "after": after_report.get("outliers", {})
            },
            "duplicates": {
                "before": before_report.get("duplicates", 0),
                "after": after_report.get("duplicates", 0)
            },
            "actions": actions
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
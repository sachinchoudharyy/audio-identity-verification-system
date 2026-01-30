from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
import shutil
import os
import json

from pipelines.identity_pipeline import run_identity_pipeline

app = FastAPI(
    title="AI Identity Verification API",
    description="Multimodal biometric verification system",
    version="1.0"
)

UPLOAD_DIR = "data/input"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/verify-identity")
async def verify_identity(
    video: UploadFile = File(...),
    expected_identity: str = Form(...)
):
    try:
        video_path = os.path.join(UPLOAD_DIR, video.filename)

        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        # Convert JSON string → Python dict
        expected_identity_dict = json.loads(expected_identity)

        result = run_identity_pipeline(video_path, expected_identity_dict)

        clean_entities = [[ent[0]] for ent in result["entities"]]

        return JSONResponse({
            "status": "success",
            "data": {
                "transcript": result["transcript"],
                "entities": clean_entities,
                "semantic_score": result["semantic_score"],
                "stress_score": result["stress_score"],
                "hesitation_score": result["hesitation_score"],
                "trust_score": result["trust_score"]
            }
        })

    except Exception as e:
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

from . import artbox_core as ac
from . import csp_solver, ga_solver
from .feature_extraction import CLIP_NAME, FEATURE_EXTRACTION_VERSION, probe_files_status
CLIP_EXTRACTOR_LOADED = False

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR = BACKEND_DIR / "uploads"
JOB_DIR = BACKEND_DIR / "jobs"
PARAMS = json.loads((BACKEND_DIR / "params.json").read_text(encoding="utf-8"))
GA_PARAMS = json.loads((BACKEND_DIR / "ga_params.json").read_text(encoding="utf-8"))

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
JOB_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILES = 500  # same maximum artwork count used in the notebook's main experiments
MAX_FILE_BYTES = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
K_FIXED = int(PARAMS["K"])
DEFAULT_THRESHOLD = float(PARAMS["threshold"])
CAP_FACTOR = float(PARAMS["cap_factor"])

# Jobs are kept in memory for the lifetime of this local server process.
JOBS: dict[str, dict] = {}

app = FastAPI(title="ArtBox API", version="1.0.0")


class GroupRequest(BaseModel):
    job_id: str
    algorithm: Literal["CSP", "GA"]
    time_limit_s: float = Field(default=60.0, ge=1.0, le=120.0)


def _safe_filename(name: str) -> str:
    base = Path(name or "artwork").name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return base[:100] or "artwork.jpg"


def _save_upload(file: UploadFile, job_folder: Path) -> tuple[Path, str]:
    original_name = file.filename or "artwork.jpg"
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type for '{original_name}'. Upload JPG, PNG, WEBP, BMP or TIFF images.")

    content = file.file.read(MAX_FILE_BYTES + 1)
    if not content:
        raise ValueError(f"'{original_name}' is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise ValueError(f"'{original_name}' is larger than 20 MB.")

    stored_name = f"{uuid.uuid4().hex[:12]}_{_safe_filename(original_name)}"
    path = job_folder / stored_name
    path.write_bytes(content)
    try:
        with Image.open(path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        path.unlink(missing_ok=True)
        raise ValueError(f"'{original_name}' is not a readable image.") from exc
    return path, original_name


def _write_features_csv(job_id: str, items: list[dict]) -> Path:
    folder = JOB_DIR / job_id
    rows = []
    for item in items:
        rows.append({
            "id": item["id"],
            "image_file": item["filename"],
            "medium": item["medium"],
            "theme": item["theme"],
            "color": item["color"],
            "style": item["style"],
            "medium_confidence": item["confidence"]["medium"],
            "theme_confidence": item["confidence"]["theme"],
            "color_confidence": item["confidence"]["color"],
            "style_confidence": item["confidence"]["style"],
            "color_hsv_diagnostic": item.get("color_hsv_diagnostic"),
            "color_hsv_chromatic_fraction": item.get("color_hsv_chromatic_fraction"),
            "color_methods_agree": item.get("color_methods_agree"),
            "medium_alternative": item.get("alternatives", {}).get("medium", {}).get("label"),
            "theme_alternative": item.get("alternatives", {}).get("theme", {}).get("label"),
            "color_alternative": item.get("alternatives", {}).get("color", {}).get("label"),
            "style_alternative": item.get("alternatives", {}).get("style", {}).get("label"),
        })
    target = folder / "features.csv"
    pd.DataFrame(rows).to_csv(target, index=False)
    return target


@app.get("/api/health")
def health():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "unknown"
    return {
        "status": "ok",
        "service": "ArtBox API",
        "clip_model": CLIP_NAME,
        "feature_extraction_version": FEATURE_EXTRACTION_VERSION,
        "device": device,
        "model_loaded": CLIP_EXTRACTOR_LOADED,
        "probe_files": probe_files_status(),
        "K": K_FIXED,
        "threshold": DEFAULT_THRESHOLD,
        "max_artworks_per_run": MAX_FILES,
    }


@app.post("/api/extract")
def extract_features(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Please select at least four artwork images.")
    if len(files) < K_FIXED:
        raise HTTPException(status_code=400, detail=f"Upload at least {K_FIXED} images to create {K_FIXED} groups.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"A maximum of {MAX_FILES} images is supported per run.")

    job_id = uuid.uuid4().hex
    job_folder = JOB_DIR / job_id
    upload_folder = UPLOAD_DIR / job_id
    job_folder.mkdir(parents=True, exist_ok=True)
    upload_folder.mkdir(parents=True, exist_ok=True)

    saved: list[tuple[Path, str]] = []
    try:
        for upload in files:
            saved.append(_save_upload(upload, upload_folder))
        from .feature_extraction import get_extractor
        extractor = get_extractor()  # first request downloads the pretrained CLIP weights if not cached
        global CLIP_EXTRACTOR_LOADED
        CLIP_EXTRACTOR_LOADED = True
        predictions = extractor.predict_paths([p for p, _ in saved])
    except ValueError as exc:
        for folder in (job_folder, upload_folder):
            if folder.exists():
                for child in folder.iterdir():
                    child.unlink(missing_ok=True)
                folder.rmdir()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Keep a useful server-side message while avoiding a full traceback in the browser.
        raise HTTPException(status_code=503, detail=f"Feature extraction failed. Check the backend terminal and model download/network access. Details: {exc}") from exc

    items = []
    for (path, original_name), prediction in zip(saved, predictions):
        item_id = uuid.uuid4().hex[:12]
        items.append({
            "id": item_id,
            "filename": original_name,
            "image_url": f"/uploads/{job_id}/{path.name}",
            "medium": prediction["medium"],
            "theme": prediction["theme"],
            "color": prediction["color"],
            "style": prediction["style"],
            "confidence": {
                "medium": prediction["medium_confidence"],
                "theme": prediction["theme_confidence"],
                "color": prediction["color_confidence"],
                "style": prediction["style_confidence"],
            },
            "alternatives": {
                "medium": {"label": prediction["medium_alternative"], "confidence": prediction["medium_alternative_confidence"]},
                "theme": {"label": prediction["theme_alternative"], "confidence": prediction["theme_alternative_confidence"]},
                "color": {"label": prediction["color_alternative"], "confidence": prediction["color_alternative_confidence"]},
                "style": {"label": prediction["style_alternative"], "confidence": prediction["style_alternative_confidence"]},
            },
            "diagnostics": {
                "color_hsv": prediction["color_hsv_diagnostic"],
                "color_hsv_chromatic_fraction": prediction["color_hsv_chromatic_fraction"],
                "color_methods_agree": prediction["color_methods_agree"],
            },
        })

    csv_path = _write_features_csv(job_id, items)
    JOBS[job_id] = {
        "items": items,
        "sources": extractor.sources,
        "algorithm_result": None,
        "features_csv": str(csv_path),
    }
    return {
        "job_id": job_id,
        "count": len(items),
        "model": CLIP_NAME,
        "feature_version": FEATURE_EXTRACTION_VERSION,
        "sources": extractor.sources,
        "items": items,
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="This analysis session was not found. Upload the images again if the server was restarted.")
    return {
        "job_id": job_id,
        "count": len(job["items"]),
        "items": job["items"],
        "sources": job.get("sources", {}),
        "grouping": job["algorithm_result"],
    }


@app.get("/api/jobs/{job_id}/features.csv")
def download_features(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis session not found.")
    path = Path(job["features_csv"])
    return FileResponse(path, media_type="text/csv", filename="ArtBox_features.csv")


@app.get("/api/jobs/{job_id}/grouping.csv")
def download_grouping(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis session not found.")
    path = JOB_DIR / job_id / "grouping.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Grouping has not been generated yet.")
    return FileResponse(path, media_type="text/csv", filename="ArtBox_grouping.csv")


@app.post("/api/group")
def group_artworks(request: GroupRequest):
    job = JOBS.get(request.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analysis session not found. Upload images again.")

    items = job["items"]
    n = len(items)
    if n < K_FIXED:
        raise HTTPException(status_code=400, detail=f"At least {K_FIXED} images are required.")
    if n > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"A maximum of {MAX_FILES} images is supported.")

    df = pd.DataFrame([{
        "id": item["id"],
        "image_file": item["filename"],
        "medium": item["medium"],
        "theme": item["theme"],
        "color": item["color"],
        "style": item["style"],
    } for item in items])

    similarity = ac.similarity_matrix(df)
    capacity = math.ceil(CAP_FACTOR * n / K_FIXED)
    threshold = DEFAULT_THRESHOLD

    if request.algorithm == "CSP":
        solver_result = csp_solver.csp_solve(
            similarity,
            K=K_FIXED,
            capacity=capacity,
            threshold=threshold,
            seed=0,
            time_limit=request.time_limit_s,
            mrv=True,
            fc=True,
            symmetry=True,
            value_order=True,
        )
        assignment = solver_result["assign"]
        status = solver_result["status"]
        runtime = solver_result["runtime"]
        extra = {
            "nodes": solver_result["nodes"],
            "backtracks": solver_result["backtracks"],
        }
        if assignment is None:
            result = {
                "algorithm": "CSP",
                "status": status,
                "message": "CSP did not find a valid grouping within the selected time limit. Try fewer images or use the tested threshold and settings.",
                "metrics": {
                    "runtime_s": round(runtime, 4),
                    "quality": None,
                    "C2": None,
                    "C3": None,
                    "violations": None,
                    "valid": False,
                    "capacity": capacity,
                    "K": K_FIXED,
                    "threshold": threshold,
                    **extra,
                },
                "groups": [],
            }
            job["algorithm_result"] = result
            return result
    else:
        ga_options = {k: GA_PARAMS[k] for k in ga_solver.DEFAULTS if k in GA_PARAMS}
        solver_result = ga_solver.ga_solve(
            similarity,
            K=K_FIXED,
            capacity=capacity,
            threshold=threshold,
            seed=0,
            time_limit=request.time_limit_s,
            **ga_options,
        )
        assignment = solver_result["assign"]
        status = solver_result["status"]
        runtime = solver_result["runtime"]
        extra = {
            "generations": solver_result["generations"],
            "evaluations": solver_result["evaluations"],
            "restarts": solver_result["restarts"],
        }

    evaluation = ac.evaluate(assignment, similarity, K_FIXED, capacity, threshold)
    group_rows = ac.group_table(df, assignment)
    groups = []
    for group_id in range(K_FIXED):
        members_idx = [i for i, assigned in enumerate(assignment) if int(assigned) == group_id]
        members = [items[i] for i in members_idx]
        if members:
            summary = group_rows.loc[group_id].to_dict() if group_id in group_rows.index else {}
        else:
            summary = {feature: "No artworks assigned" for feature in ac.FEATURES}
        groups.append({
            "group_id": group_id + 1,
            "size": len(members),
            "summary": summary,
            "items": members,
        })

    result = {
        "algorithm": request.algorithm,
        "status": status,
        "message": "Grouping completed." if evaluation["valid"] else "The algorithm returned a grouping, but one or more constraints are violated. Review the warning and metrics.",
        "metrics": {
            "runtime_s": round(float(runtime), 4),
            "quality": round(float(evaluation["quality"]), 4),
            "C2": int(evaluation["C2"]),
            "C3": int(evaluation["C3"]),
            "violations": int(evaluation["violations"]),
            "valid": bool(evaluation["valid"]),
            "capacity": capacity,
            "K": K_FIXED,
            "threshold": threshold,
            **extra,
        },
        "groups": groups,
    }
    job["algorithm_result"] = result
    result_folder = JOB_DIR / request.job_id
    result_folder.mkdir(parents=True, exist_ok=True)
    (result_folder / "grouping_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    grouped_rows = df.copy()
    grouped_rows["group"] = [int(value) + 1 for value in assignment]
    grouped_rows.to_csv(result_folder / "grouping.csv", index=False)
    return result


# Serve uploaded artwork images and the four-page HTML/CSS/JavaScript frontend.
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

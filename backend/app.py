"""Browser-facing server for the Ideogram 4.6 studio (DiffusionBear vendored mflux).

Serves the single-page UI, accepts generation jobs, stores reference uploads,
and persists named workflows (the "saved workflows which work for editing").

Run:  ./start.sh
"""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from engine import (
    ENGINE_DIR,
    MODES,
    OUTPUT_DIR,
    ROOT,
    UNSUPPORTED_MODES,
    UPLOAD_DIR,
    WORKFLOW_DIR,
    engine,
)

app = FastAPI(title="Ideogram Studio", version="2.0.0")

RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1088, 832),
    "3:4": (832, 1088),
    "3:2": (1184, 768),
    "2:3": (768, 1184),
    "16:9": (1280, 720),
    "16:9-hi": (1536, 864),
    "9:16": (736, 1280),
}


def _check_dims(width: int | None, height: int | None) -> None:
    """Fail at submit time, not inside the worker after the job is accepted."""
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")
    w, h = width, height
    if w is None or h is None:
        return
    if w % 16 or h % 16:
        raise ValueError(f"width and height must be multiples of 16; got {w}x{h}")


def _jsonable(job: dict | None) -> dict | None:
    if job is None:
        return None
    out = {k: v for k, v in job.items() if k != "params"}
    return out


# --------------------------------------------------------------------- UI
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((ENGINE_DIR / "ui.html").read_text())


# ----------------------------------------------------------------- status
@app.get("/api/status")
async def status() -> dict:
    with engine._jobs_lock:
        jobs = [ _jsonable(j) for j in engine._jobs.values() ]
    jobs.sort(key=lambda j: j["created_at"], reverse=True)
    return {
        **engine.status,
        "presets": {k: list(v) for k, v in RESOLUTION_PRESETS.items()},
        "jobs": jobs[:20],
    }


@app.get("/api/jobs/{job_id}")
async def job_status(job_id: str) -> JSONResponse:
    job = engine.job(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return JSONResponse(_jsonable(job))


# ------------------------------------------------------------- generation
@app.post("/api/generate")
async def generate(
    mode: str = Form("t2i"),
    prompt: str = Form(...),
    seed: str = Form("42"),
    steps: str = Form("12"),
    snapback: str = Form("1"),
    width: str = Form(""),
    height: str = Form(""),
    output_resolution: str = Form("1024"),
    low_ram: str = Form(""),
    images: list[UploadFile] = File(default=[]),
) -> JSONResponse:
    if mode in UNSUPPORTED_MODES:
        raise HTTPException(400, f"{mode} is not supported on this path: {UNSUPPORTED_MODES[mode]}")
    if mode not in MODES:
        raise HTTPException(400, f"unknown mode {mode!r}; expected one of {sorted(MODES)}")

    width_i = int(width) if width else None
    height_i = int(height) if height else None
    try:
        _check_dims(width_i, height_i)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    ref_paths: list[str] = []
    for up in images:
        if not up.filename:
            continue
        suffix = Path(up.filename).suffix.lower() or ".png"
        dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:12]}{suffix}"
        dest.write_bytes(await up.read())
        ref_paths.append(str(dest))

    params: dict[str, Any] = {
        "mode": mode,
        "prompt": prompt,
        "seed": int(seed or 42),
        "steps": int(steps or 12),
        "snapback": snapback,
        "output_resolution": int(output_resolution or 1024),
        "low_ram": bool(low_ram),
        "width": width_i,
        "height": height_i,
        "image_paths": ref_paths,
    }

    job_id = engine.submit(params)
    return JSONResponse({"job_id": job_id})


# ----------------------------------------------------------------- images
@app.get("/api/images")
async def images() -> dict:
    out = []
    if OUTPUT_DIR.exists():
        for p in sorted(OUTPUT_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta = p.with_suffix(".json")
            info = json.loads(meta.read_text()) if meta.exists() else {}
            out.append({"name": p.name, "size": p.stat().st_size, "meta": info})
    return {"images": out}


@app.get("/api/images/{name}")
async def image(name: str) -> FileResponse:
    path = (OUTPUT_DIR / name).resolve()
    if OUTPUT_DIR.resolve() not in path.parents or not path.exists():
        raise HTTPException(404, "no such image")
    return FileResponse(path, media_type="image/png")


# -------------------------------------------------------------- workflows
def _workflow_files() -> list[Path]:
    if not WORKFLOW_DIR.exists():
        return []
    return sorted(WORKFLOW_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


@app.get("/api/workflows")
async def list_workflows() -> dict:
    out = []
    for p in _workflow_files():
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        out.append({"id": p.stem, **data})
    return {"workflows": out}


@app.post("/api/workflows")
async def save_workflow(body: dict) -> JSONResponse:
    name = (body.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "name is required")
    safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip().replace(" ", "-")
    WORKFLOW_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "mode": body.get("mode", "edit"),
        "prompt": body.get("prompt", ""),
        "seed": body.get("seed", 42),
        "steps": body.get("steps", 12),
        "snapback": body.get("snapback", True),
        "width": body.get("width"),
        "height": body.get("height"),
        "output_resolution": body.get("output_resolution", 1024),
        "preset": body.get("preset"),
        "notes": body.get("notes", ""),
    }
    (WORKFLOW_DIR / f"{safe}.json").write_text(json.dumps(payload, indent=2))
    return JSONResponse({"id": safe, **payload})


@app.delete("/api/workflows/{wid}")
async def delete_workflow(wid: str) -> JSONResponse:
    path = (WORKFLOW_DIR / f"{wid}.json").resolve()
    if WORKFLOW_DIR.resolve() not in path.parents or not path.exists():
        raise HTTPException(404, "no such workflow")
    path.unlink()
    return JSONResponse({"deleted": wid})


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "model": engine.status["model_id"], "loaded": engine.status["loaded"]}

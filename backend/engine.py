"""mflux engine for Ideogram 4.6 dev (MLX 4-bit) — DiffusionBear vendored build.

t2i uses the resident direct Ideogram46.generate_image. Reference editing
(img2img/edit) uses the staged mflux Ideogram46Adapter, which the vendored txt2img
generate_image path does not expose. The staged adapter is vendored from
DiffusionBear (MIT) as backend/staged_mflux.py.

Modes
-----
t2i     -> Ideogram46.generate_image(seed, prompt, num_inference_steps, height, width)
img2img -> staged adapter: VAE-encode reference -> denoise with reference_latents
           + reference_mask -> decode
edit    -> same as img2img (reference edit)

There is no inpaint path: this checkpoint has no mask input. `inpaint` is rejected
with a clear message instead of being silently ignored.

Reference edits use a resident staged adapter (keep_resident): after the first
edit the text encoder, DiT and VAE stay loaded, so consecutive edits skip the
~9.7 GB reload. t2i uses the separate direct model; switching modes evicts the
other backend, so only one full model is resident at a time and the first job of
a new mode is cold.

Progress: phase transitions (loading -> denoising -> decoding -> saving) and
elapsed time, not step counts. Do not fake a progress bar from a step count we do
not have.

Resolution: output width/height must be multiples of 16. Reference images must be
at least 256px per side (the staged adapter enforces its own caps).
"""

from __future__ import annotations

import json
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from mflux.models.ideogram4.variants.txt2img.ideogram46 import Ideogram46
from PIL import Image

import mlx as mx

from staged_mflux import Ideogram46Adapter

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models" / "ideogram-4.6-dev-mlx-4bit"


def resolve_model_dir() -> Path:
    """The hub repo nests the model under image-model/; a `--include` fetch puts
    the components at the top level. Accept either layout."""
    for candidate in (MODEL_ROOT, MODEL_ROOT / "image-model"):
        if (candidate / "transformer" / "config.json").exists():
            return candidate
    return MODEL_ROOT


MODEL_DIR = resolve_model_dir()
OUTPUT_DIR = ROOT / "outputs"
WORKFLOW_DIR = ROOT / "workflows"
UPLOAD_DIR = ROOT / "uploads"

MODEL_ID = "Ouinche/Ideogram-4.6-dev-MLX-4bit"
BASE_MODEL = "ideogram-ai/Ideogram-4.6-dev"

# mode -> human label
MODES = {
    "t2i": "Text to image",
    "img2img": "Image to image (restyle / relight)",
    "edit": "Reference edit",
}
# modes that are not supported at all
UNSUPPORTED_MODES = {
    "inpaint": "this checkpoint has no mask input",
}

DIM_MODULUS = 16  # PATCH(2) * AE_SCALE(8) in the Ideogram 4.6 pipeline


def _check_dims(width: int | None, height: int | None) -> None:
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")
    w, h = width, height
    if w is None or h is None:
        return
    if w % DIM_MODULUS or h % DIM_MODULUS:
        raise ValueError(
            f"width and height must be multiples of {DIM_MODULUS}; got {w}x{h}"
        )


class Engine:
    def __init__(self) -> None:
        self._model: Any = None
        self._edit_adapter: Any = None  # resident staged adapter for edits (keep_resident)
        self._gen_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._jobs_lock = threading.Lock()
        self._listeners: list[Any] = []
        self.active_job: dict | None = None
        # ONE worker thread for the life of the process. MLX Metal streams are
        # thread-local, so a cached model must always be evaluated on the thread
        # that created it -- a fresh thread per job makes it unevaluable.
        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None

    # ------------------------------------------------------------------ jobs
    def new_job(self, params: dict) -> str:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "state": "queued",
            "phase": "queued",
            "step": 0,
            "total_steps": 0,
            "progress": 0.0,
            "message": "waiting for model",
            "params": params,
            "result": None,
            "error": None,
            "traceback": None,
            "created_at": time.time(),
            "finished_at": None,
        }
        with self._jobs_lock:
            self._jobs[job_id] = job
        return job_id

    def submit(self, params: dict) -> str:
        """Queue a job onto the single worker thread and return its id.

        Generation is serialized on one long-lived thread so the model and its
        Metal streams always belong to the same thread.
        """
        job_id = self.new_job(params)
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_loop, name="ideogram-worker", daemon=True)
            self._worker.start()
        self._queue.put(job_id)
        return job_id

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self._run_job(job_id)
            except Exception:  # noqa: BLE001 - _run_job records errors on the job
                pass
            finally:
                self._queue.task_done()

    def job(self, job_id: str) -> dict | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def _emit(self, job: dict | None) -> None:
        for fn in list(self._listeners):
            try:
                fn(job)
            except Exception:
                pass

    # ------------------------------------------------------------------ model
    @property
    def status(self) -> dict:
        return {
            "model_dir": str(MODEL_DIR),
            "model_id": MODEL_ID,
            "base_model": BASE_MODEL,
            "loaded": self._model is not None or self._edit_adapter is not None,
            "edit_resident": self._edit_adapter is not None,
            "modes": {k: v for k, v in MODES.items()},
            "unsupported_modes": UNSUPPORTED_MODES,
            "dim_modulus": DIM_MODULUS,
        }

    def _load(self, job: dict | None) -> Any:
        with self._load_lock:
            if self._model is not None:
                return self._model
            if job is not None:
                job.update(phase="loading", message="loading Ideogram 4.6 4-bit weights (~9.7 GB)", progress=0.02)
                self._emit(job)
            self._model = None
            if not MODEL_DIR.exists():
                raise FileNotFoundError(
                    f"model weights not found at {MODEL_DIR}. Run the download step "
                    f"(`hf download Ouinche/Ideogram-4.6-dev-MLX-4bit --local-dir {MODEL_DIR}`)."
                )
            try:
                model = Ideogram46(model_path=str(MODEL_DIR))
            except Exception as exc:
                raise RuntimeError(
                    f"failed to load Ideogram 4.6 from {MODEL_DIR}: {exc}. "
                    "Check that mflux is the DiffusionBear vendored build "
                    "(mflux.models.ideogram4), that every component directory has its "
                    "index json, and that disk space is free."
                ) from exc
            self._model = model
            if job is not None:
                job.update(phase="ready", message="model ready", progress=0.05)
                self._emit(job)
            return model

    def _free_memory(self) -> None:
        try:
            mx.clear_cache()
        except Exception:
            pass

    def _ensure_edit_adapter(self) -> Ideogram46Adapter:
        """Return the resident staged adapter for edits, creating it once.

        The adapter caches its text encoder / DiT / VAE across calls, so after the
        first edit the ~9.7 GB reload is skipped. The t2i direct model does not
        serve edits and is freed when this adapter becomes resident (one full
        model resident at a time).
        """
        if self._edit_adapter is None:
            self._model = None
            self._free_memory()
            self._edit_adapter = Ideogram46Adapter(
                "ideogram-4.6-dev-fp8", str(MODEL_DIR), 4, None,
                phase_cb=None, keep_resident=True,
            )
        return self._edit_adapter

    def _generate_reference(self, job: dict | None, prompt: str, ref_paths: list[str], width: int, height: int, steps: int, seed: int, adapter: Ideogram46Adapter) -> Image.Image:
        """Reference editing via the resident staged Ideogram46Adapter.

        The adapter caches its text encoder / DiT / VAE across calls (keep_resident),
        so consecutive edits skip the weight reload; t2i uses the separate direct
        model. This path exists because the vendored txt2img generate_image does
        not expose reference conditioning.
        """
        adapter._pending_size = (width, height)

        if job is not None:
            job.update(phase="encoding", message="encoding reference", progress=0.15)
            self._emit(job)
        reference = adapter.encode_references(ref_paths, width, height, None, seed, steps)

        if job is not None:
            job.update(phase="encoding", message="encoding prompt", progress=0.4)
            self._emit(job)
        adapter._pending_reference_grids = reference.get("reference_grids")
        embeddings = adapter.encode(prompt, "", 0.0)

        if job is not None:
            job.update(phase="denoising", message=f"denoising {steps} steps (with reference)", progress=0.5)
            self._emit(job)
        latents = adapter.denoise(prompt, "", width, height, steps, 0.0, seed, embeddings, reference=reference)

        if job is not None:
            job.update(phase="decoding", message="decoding latent", progress=0.9)
            self._emit(job)
        image = adapter.decode(latents["latents"], width, height, latents)
        return image

    # ------------------------------------------------------------ generation
    def _run_job(self, job_id: str) -> None:
        job = self.job(job_id)
        if job is None:
            return
        params = dict(job["params"])
        mode = params.get("mode", "t2i")
        self.active_job = job

        try:
            with self._gen_lock:
                if mode in UNSUPPORTED_MODES:
                    raise ValueError(f"{mode} is not supported: {UNSUPPORTED_MODES[mode]}.")
                if mode not in MODES:
                    raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(MODES)}")

                prompt = (params.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("prompt is required")

                refs = [p for p in (params.get("image_paths") or []) if p]
                if mode in ("img2img", "edit") and not refs:
                    raise ValueError(f"{mode} needs at least one reference image")

                seed = int(params.get("seed", 42))
                steps = int(params.get("steps") or 12)
                if not 1 <= steps <= 50:
                    raise ValueError(f"steps must be 1..50, got {steps}")

                width = int(params["width"]) if params.get("width") else None
                height = int(params["height"]) if params.get("height") else None
                out_res = int(params.get("output_resolution") or 1024)

                if width is None and height is None:
                    width = height = out_res
                _check_dims(width, height)

                if mode == "t2i":
                    if self._edit_adapter is not None:
                        # t2i uses the direct model; free the resident edit adapter
                        self._edit_adapter = None
                        self._free_memory()
                    if job is not None:
                        job.update(phase="denoising", message="encoding prompt", progress=0.06)
                        self._emit(job)
                    model = self._load(job)
                    if job is not None:
                        job.update(phase="denoising", message=f"denoising {steps} steps", progress=0.08)
                        self._emit(job)
                    t0 = time.time()
                    generated = model.generate_image(
                        seed=seed,
                        prompt=prompt,
                        num_inference_steps=steps,
                        height=height,
                        width=width,
                    )
                    elapsed = time.time() - t0
                    image = generated if isinstance(generated, Image.Image) else generated.image
                    if image.mode != "RGB":
                        image = image.convert("RGB")
                else:
                    # reference edit / img2img: resident staged adapter (components
                    # cached after the first edit); free the t2i direct model first
                    self._model = None
                    self._free_memory()
                    adapter = self._ensure_edit_adapter()
                    t0 = time.time()
                    image = self._generate_reference(job, prompt, refs, width, height, steps, seed, adapter)
                    elapsed = time.time() - t0

                if job is not None:
                    job.update(phase="saving", message="saving image", progress=0.98)
                    self._emit(job)
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                name = f"{mode}_{seed}_{int(time.time())}_{job_id}.png"
                out_path = OUTPUT_DIR / name
                if image.mode != "RGB":
                    image = image.convert("RGB")
                image.save(out_path)

                meta = {
                    "mode": mode,
                    "prompt": prompt,
                    "seed": seed,
                    "steps": steps,
                    "width": width,
                    "height": height,
                    "output_resolution": out_res,
                    "image_paths": [Path(p).name for p in refs],
                    "variant": "ideogram46_vendored" if mode == "t2i" else "ideogram46_staged_reference",
                    "model": MODEL_ID,
                    "base_model": BASE_MODEL,
                    "elapsed_sec": round(elapsed, 2),
                    "note": "guidance-free: no CFG/negative prompt/strength on this path",
                }
                out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

                job.update(
                    state="done",
                    phase="done",
                    progress=1.0,
                    message=f"done in {elapsed:.1f}s",
                    result={"image": name, "path": str(out_path), "elapsed_sec": round(elapsed, 2)},
                    finished_at=time.time(),
                )
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI verbatim
            job.update(
                state="error",
                phase="error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
                finished_at=time.time(),
            )
        finally:
            self._emit(job)
            self.active_job = None


engine = Engine()

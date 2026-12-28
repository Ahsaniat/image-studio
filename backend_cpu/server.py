"""FastAPI server for the CPU-only Bonsai pipeline.

Drop-in API for the studio frontend: same `/backends`, `/generate` and
`/generate/compare` contract as `backend/server.py`, but backed by the
sequential-residency PyTorch pipeline in `backend_cpu.pipeline` instead of
MLX/mflux. One generation runs at a time; a lock protects the in-process
stage-swap and keeps peak memory to a single resident stage.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import logging
import os
import resource
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from backend_cpu.model_store import ModelDownloader, model_installed
from backend_cpu.pipeline import DEFAULT_GUIDANCE, DEFAULT_STEPS, generate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = "/var/tmp/image-studio-cpu/model"
DEFAULT_MAX_SEQUENCE_LENGTH = 512

CPU_BACKENDS = ("bonsai-ternary-mlx", "bonsai-ternary-cpu")
ALIASES = {"bonsai-ternary-mlx": "bonsai-ternary-mlx", "bonsai-ternary-cpu": "bonsai-ternary-mlx"}

_downloader = ModelDownloader()


def _model_dir() -> str:
    return (
        os.getenv("IMAGE_STUDIO_CPU_MODEL_DIR")
        or os.getenv("MFLUX_STUDIO_BAKED_MODEL_PATH")
        or DEFAULT_MODEL_DIR
    )


def _trim_prompt() -> bool:
    raw = os.getenv("IMAGE_STUDIO_CPU_TRIM_PROMPT", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _reset_hwm() -> None:
    """Reset the kernel high-water mark so peak RSS is per generation."""
    try:
        Path("/proc/self/clear_refs").write_text("5\n")
    except OSError:
        pass


def _peak_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    seed: int = 42
    steps: int = Field(default=DEFAULT_STEPS, ge=1)
    guidance: float = Field(default=DEFAULT_GUIDANCE, ge=0.0)
    backend: str | None = Field(default=None)
    height: int = Field(default=512, ge=32)
    width: int = Field(default=512, ge=32)
    model_path: str | None = Field(default=None)
    tiled_vae: bool | None = Field(default=None)
    max_sequence_length: int | None = Field(default=None, ge=1)


class CompareRequest(BaseModel):
    prompt: str = Field(min_length=1)
    seed: int = 42
    steps: int = Field(default=DEFAULT_STEPS, ge=1)
    guidance: float = Field(default=DEFAULT_GUIDANCE, ge=0.0)
    height: int = Field(default=512, ge=32)
    width: int = Field(default=512, ge=32)
    backends: list[str] = Field(default_factory=lambda: ["bonsai-ternary-mlx"])
    tiled_vae: bool | None = None
    max_sequence_length: int | None = Field(default=None, ge=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.lock = asyncio.Lock()
    app.state.prompt_cache = {}
    installed = model_installed(_model_dir())
    log.info(
        "CPU backend ready model_dir=%s trim_prompt=%s model_installed=%s",
        _model_dir(), _trim_prompt(), installed,
    )
    yield


app = FastAPI(lifespan=lifespan)


def _backends_payload() -> dict:
    model_dir = Path(_model_dir())
    healthy = model_installed(model_dir)
    status = _downloader.status(model_dir)
    reason = None
    if not healthy:
        reason = "model_downloading" if status.get("downloading") else "model_missing"
    return {
        "kind": "mlx",  # the frontend understands the local (non-remote) kind as "mlx"
        "supported_families": ["bonsai-ternary"],
        "default_family": "bonsai-ternary",
        "healthy": healthy,
        "reason": reason,
        "cpu": True,
        "model_dir": str(model_dir),
        "model_installed": healthy,
    }


@app.get("/backends")
async def get_backends(force_disable: bool = False) -> dict:
    return _backends_payload()


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True, "model_installed": model_installed(_model_dir()), "cpu": True}


@app.get("/health")
async def health() -> dict:
    installed = model_installed(_model_dir())
    return {"ok": installed, "model_installed": installed, "cpu": True}


@app.get("/model")
async def get_model() -> dict:
    return _downloader.status(_model_dir())


@app.post("/model/download")
async def download_model() -> dict:
    return _downloader.start(_model_dir())


@app.post("/model/cancel")
async def cancel_model_download() -> dict:
    return _downloader.cancel()


def _render_image(request: GenerateRequest) -> tuple[bytes, float, float | None]:
    model_dir = request.model_path or _model_dir()
    seq_len = (
        int(request.max_sequence_length)
        if request.max_sequence_length is not None
        else int(os.getenv("IMAGE_STUDIO_CPU_MAX_SEQUENCE_LENGTH", DEFAULT_MAX_SEQUENCE_LENGTH))
    )
    trim = _trim_prompt()
    cache_key = (request.prompt, seq_len, trim)

    _reset_hwm()
    gen_start = time.perf_counter()

    def on_stage(name: str, seconds: float) -> None:
        log.info("stage=%s seconds=%.1f", name, seconds)

    image, timings = generate(
        model_dir,
        request.prompt,
        height=request.height,
        width=request.width,
        steps=request.steps,
        seed=request.seed,
        guidance=request.guidance,
        max_sequence_length=seq_len,
        prompt_cache=app.state.prompt_cache,
        prompt_cache_key=cache_key,
        trim_prompt=trim,
        tiling=True if request.tiled_vae is None else bool(request.tiled_vae),
        on_stage=on_stage,
    )
    wall = time.perf_counter() - gen_start
    peak_mb = _peak_rss_mb()
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    log.info("generate done wall=%.1fs peak=%.0fMB timings=%s", wall, peak_mb or 0.0, timings)
    del image
    gc.collect()
    return buf.getvalue(), wall, peak_mb


@app.post("/generate", response_class=Response)
async def generate_image(request: GenerateRequest) -> Response:
    if request.backend is not None and request.backend not in ALIASES:
        raise HTTPException(
            status_code=400,
            detail=f"CPU backend only serves {list(CPU_BACKENDS)}; got {request.backend!r}.",
        )
    if request.height % 32 or request.width % 32:
        raise HTTPException(status_code=400, detail="height and width must be multiples of 32.")
    if not model_installed(request.model_path or _model_dir()):
        raise HTTPException(
            status_code=409,
            detail="The Bonsai model is not installed. Download it from the studio first.",
        )
    lock: asyncio.Lock = app.state.lock
    async with lock:
        try:
            image_bytes, wall, peak_mb = await asyncio.to_thread(lambda: _render_image(request))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("generation failed")
            raise HTTPException(status_code=500, detail=f"CPU generation failed: {exc}") from exc
    headers = {"X-Wall-Seconds": f"{wall:.3f}", "X-CPU-Backend": "1"}
    if peak_mb is not None:
        headers["X-Peak-Memory-MB"] = f"{peak_mb:.1f}"
    return Response(content=image_bytes, media_type="image/png", headers=headers)


@app.post("/generate/compare")
async def generate_compare(request: CompareRequest) -> dict:
    if not request.backends:
        raise HTTPException(status_code=400, detail="backends must contain at least one entry.")
    for backend in request.backends:
        if backend not in ALIASES:
            raise HTTPException(status_code=400, detail=f"Unknown backend {backend!r}.")
    if request.height % 32 or request.width % 32:
        raise HTTPException(status_code=400, detail="height and width must be multiples of 32.")
    if not model_installed(_model_dir()):
        raise HTTPException(
            status_code=409,
            detail="The Bonsai model is not installed. Download it from the studio first.",
        )
    lock: asyncio.Lock = app.state.lock
    results = []
    async with lock:
        for backend in request.backends:
            single = GenerateRequest(
                prompt=request.prompt,
                seed=request.seed,
                steps=request.steps,
                guidance=request.guidance,
                backend=backend,
                height=request.height,
                width=request.width,
                tiled_vae=request.tiled_vae,
                max_sequence_length=request.max_sequence_length,
            )
            image_bytes, wall, _peak = await asyncio.to_thread(lambda: _render_image(single))
            results.append(
                {
                    "backend": backend,
                    "png_b64": base64.b64encode(image_bytes).decode("ascii"),
                    "wall_seconds": wall,
                    "swap_seconds": 0.0,
                }
            )
    return {"results": results}


__all__ = ["app", "GenerateRequest", "CompareRequest", "CPU_BACKENDS"]

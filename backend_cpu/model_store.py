"""On-demand download of the Bonsai ternary checkpoint from Hugging Face.

The checkpoint is never bundled with the package. The UI asks the backend for
model status via `GET /model`, starts a download with `POST /model/download`,
and polls `/model` for byte-accurate progress. Downloads are resumable per
file (`.part` + HTTP Range) and files that are already complete are skipped.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi, hf_hub_url

DEFAULT_MODEL_REPO = "prism-ml/bonsai-image-ternary-4B-mlx-2bit"

# Only the files the CPU pipeline reads. This skips the duplicate tokenizer
# copies inside text_encoder-mlx-4bit/, README/assets and docs (~15 MB).
REQUIRED_FILES: tuple[str, ...] = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/added_tokens.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "text_encoder-mlx-4bit/config.json",
    "text_encoder-mlx-4bit/model.safetensors",
    "transformer-packed-mflux/config.json",
    "transformer-packed-mflux/diffusion_pytorch_model.safetensors",
    "transformer-packed-mflux/quantization_config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


def model_installed(model_dir: str | Path) -> bool:
    root = Path(model_dir)
    for rel in REQUIRED_FILES:
        path = root / rel
        try:
            if not path.is_file() or path.stat().st_size == 0:
                return False
        except OSError:
            return False
    return True


def _scan_complete_bytes(model_dir: str | Path) -> tuple[int, int]:
    root = Path(model_dir)
    done_bytes = 0
    done_files = 0
    for rel in REQUIRED_FILES:
        path = root / rel
        try:
            if path.is_file() and path.stat().st_size > 0:
                done_bytes += path.stat().st_size
                done_files += 1
                continue
        except OSError:
            pass
        part = root / (rel + ".part")
        try:
            if part.is_file():
                done_bytes += part.stat().st_size
        except OSError:
            pass
    return done_bytes, done_files


class _Cancelled(Exception):
    pass


class ModelDownloader:
    """Single-slot background downloader with resumable streaming."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {}

    def _snapshot(self, model_dir: str | Path) -> dict[str, Any]:
        root = Path(model_dir)
        installed = model_installed(root)
        with self._lock:
            state = dict(self._state)
        if state.get("model_dir") != str(root):
            # No download tracked for this directory yet: report what is on disk.
            done_bytes, done_files = _scan_complete_bytes(root)
            state = {
                "repo": os.getenv("IMAGE_STUDIO_CPU_MODEL_REPO", DEFAULT_MODEL_REPO),
                "model_dir": str(root),
                "downloading": False,
                "cancelled": False,
                "error": None,
                "current_file": None,
                "files_done": done_files,
                "files_total": len(REQUIRED_FILES),
                "downloaded_bytes": done_bytes,
                "total_bytes": 0,
                "percent": 100.0 if installed else 0.0,
            }
        state["installed"] = installed
        state["required_files"] = list(REQUIRED_FILES)
        if installed:
            state["downloading"] = False
            state["error"] = None
            state["cancelled"] = False
            state["percent"] = 100.0
            state["current_file"] = None
        return state

    def status(self, model_dir: str | Path) -> dict[str, Any]:
        return self._snapshot(model_dir)

    def start(self, model_dir: str | Path) -> dict[str, Any]:
        root = Path(model_dir)
        repo = os.getenv("IMAGE_STUDIO_CPU_MODEL_REPO", DEFAULT_MODEL_REPO)
        with self._lock:
            if model_installed(root):
                pass
            elif self._thread is not None and self._thread.is_alive():
                return self._snapshot(root)
            else:
                self._stop.clear()
                self._state = {
                    "repo": repo,
                    "model_dir": str(root),
                    "downloading": True,
                    "cancelled": False,
                    "error": None,
                    "current_file": None,
                    "files_done": 0,
                    "files_total": len(REQUIRED_FILES),
                    "downloaded_bytes": 0,
                    "total_bytes": 0,
                    "percent": 0.0,
                    "started_at": time.time(),
                }
                self._thread = threading.Thread(
                    target=self._run, args=(root, repo), name="model-download", daemon=True
                )
                self._thread.start()
        return self._snapshot(root)

    def cancel(self) -> dict[str, Any]:
        self._stop.set()
        with self._lock:
            model_dir = self._state.get("model_dir")
        if model_dir:
            return self._snapshot(model_dir)
        return {}

    def _set(self, **updates: Any) -> None:
        with self._lock:
            self._state.update(updates)
            total = self._state.get("total_bytes") or 0
            done = self._state.get("downloaded_bytes") or 0
            self._state["percent"] = round(min(100.0, 100.0 * done / total), 1) if total else 0.0

    def _run(self, root: Path, repo: str) -> None:
        try:
            root.mkdir(parents=True, exist_ok=True)
            api = HfApi()
            info = api.model_info(repo, files_metadata=True, timeout=20)
            sizes = {
                sibling.rfilename: int(sibling.size or 0)
                for sibling in info.siblings
                if getattr(sibling, "rfilename", None)
            }
            missing = [f for f in REQUIRED_FILES if f not in sizes]
            if missing:
                raise RuntimeError(f"Checkpoint repo is missing expected files: {missing[:3]}")
            total = sum(sizes[f] for f in REQUIRED_FILES)
            done_bytes = 0
            files_done = 0
            for rel in REQUIRED_FILES:
                dest = root / rel
                try:
                    if dest.is_file() and dest.stat().st_size == sizes[rel]:
                        done_bytes += sizes[rel]
                        files_done += 1
                except OSError:
                    pass
            self._set(
                total_bytes=total,
                downloaded_bytes=done_bytes,
                files_done=files_done,
                files_total=len(REQUIRED_FILES),
            )

            for rel in REQUIRED_FILES:
                if self._stop.is_set():
                    raise _Cancelled
                expected = sizes[rel]
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_file() and dest.stat().st_size == expected:
                    continue

                part = dest.with_name(dest.name + ".part")
                part_size = part.stat().st_size if part.is_file() else 0
                if part_size > expected:
                    with open(part, "wb"):
                        pass
                    part_size = 0

                self._set(current_file=rel, downloaded_bytes=done_bytes + part_size)
                headers = {"user-agent": "prism-image-studio-cpu/0.1"}
                token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
                if token:
                    headers["authorization"] = f"Bearer {token}"
                if part_size > 0:
                    headers["Range"] = f"bytes={part_size}-"

                url = hf_hub_url(repo_id=repo, filename=rel)
                with requests.get(
                    url, headers=headers, stream=True, allow_redirects=True, timeout=(20, 120)
                ) as response:
                    if response.status_code not in (200, 206, 416):
                        raise RuntimeError(f"Download failed for {rel}: HTTP {response.status_code}")
                    if response.status_code == 416:
                        part_size = expected
                    else:
                        if part_size > 0 and response.status_code == 200:
                            # Server ignored Range: restart this file from zero.
                            part_size = 0
                        mode = "ab" if part_size > 0 and response.status_code == 206 else "wb"
                        written = part_size
                        with open(part, mode) as handle:
                            for chunk in response.iter_content(chunk_size=1024 * 1024):
                                if self._stop.is_set():
                                    raise _Cancelled
                                if not chunk:
                                    continue
                                handle.write(chunk)
                                written += len(chunk)
                                self._set(downloaded_bytes=done_bytes + written)
                        if expected and written != expected:
                            raise RuntimeError(
                                f"Incomplete download for {rel}: got {written} of {expected} bytes"
                            )
                    part_size = expected

                os.replace(part, dest)
                done_bytes += expected
                files_done += 1
                self._set(
                    downloaded_bytes=done_bytes,
                    files_done=files_done,
                    current_file=rel,
                )

            if not model_installed(root):
                raise RuntimeError("Download finished but required files are missing")
            self._set(downloading=False, current_file=None, completed_at=time.time(), percent=100.0)
        except _Cancelled:
            self._set(downloading=False, cancelled=True, current_file=None)
        except Exception as exc:  # noqa: BLE001
            self._set(downloading=False, error=str(exc)[:500], current_file=None)


__all__ = [
    "DEFAULT_MODEL_REPO",
    "REQUIRED_FILES",
    "ModelDownloader",
    "model_installed",
]

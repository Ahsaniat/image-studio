# Linux `.deb` packaging for Prism Image Studio

This directory builds a self-hosted Linux package for the `image-studio` web UI. It is a fork addition: it replaces the heavy Next.js frontend with the lightweight Vite + React SPA and single-file Hono server in `frontend-lite/`, while leaving the upstream `frontend/` untouched.

## What the package installs

- `/opt/image-studio/dist` — production Vite build (index.html, one JS bundle, one CSS file, local fonts and brand assets, under 1 MB).
- `/opt/image-studio/server/index.mjs` — bundled Hono + static-file server (about 38 KB, no runtime node_modules). When started it also spawns and supervises the local CPU backend daemon, and stops it on exit.
- `/opt/image-studio/node/bin/node` — Node.js 22.22.1 binary only (no npm/corepack/headers).
- `/opt/image-studio/venv` — Python 3.12 environment with CPU-only PyTorch, transformers, diffusers, FastAPI and hf-hub for `backend_cpu` (about 880 MB unpacked; no model weights).
- `/opt/image-studio/backend`, `/opt/image-studio/backend_gpu`, `/opt/image-studio/backend_cpu`, `/opt/image-studio/docs` — original backend source, the CPU-only backend source and documentation.
- `/var/lib/image-studio/models/bonsai-ternary` — empty writable directory where the model is downloaded on demand from the UI.
- `/opt/image-studio/bin/image-studio` — launcher that opens the UI.
- `/opt/image-studio/bin/image-studio-backend-setup` — notes for enabling a generation backend.
- `/lib/systemd/system/image-studio.service` — serves the UI on `http://127.0.0.1:3000`.
- `/etc/default/image-studio` — runtime configuration for backend URL, port and host.
- `/usr/share/applications/image-studio.desktop` and the icon.

## Hardware and model requirement

The package includes the CPU-only backend and its Python/torch environment, so
it can generate on an x86-64 Linux host with Python 3.12 and enough RAM (about
3 GB peak for 512×512, 4 GB recommended). It requires AVX2/AVX-512 and ~4 GB
free disk for the downloaded checkpoint.

Model weights are **not** bundled. On first launch the studio shows a
"Download the Bonsai model" panel; clicking Download fetches the ternary
checkpoint (~3.9 GB) from `prism-ml/bonsai-image-ternary-4B-mlx-2bit` on
Hugging Face into `/var/lib/image-studio/models/bonsai-ternary`, with progress
and resume support. Generation is disabled until it finishes.

Remote backends remain supported: set `BACKEND_MANAGE=0` and `BACKEND_URL` to
an Apple Silicon Mac (MLX) or NVIDIA CUDA (gemlite) backend in
`/etc/default/image-studio`.

## Build

```sh
packaging/linux/build-deb.sh
```

Requirements: Node.js 20+, npm, `uv`, Python 3.12, `dpkg-deb`, `curl`, `tar`, `xz`, and network access (for npm and the pinned Python wheels in `backend-requirements.txt`). The script:

1. Installs dependencies and builds `frontend-lite/` (Vite client + esbuild-bundled Hono server).
2. Downloads Node.js 22.22.1 and extracts only `bin/node` and its licence.
3. Creates `/opt/image-studio/venv` with Python 3.12 and the pinned CPU backend requirements, trimming test/header files.
4. Copies the backend sources (excluding `__pycache__`) and documentation.
5. Writes the Debian control files and builds the package.

Output:

```text
dist/image-studio_<version>_amd64.deb
```

The version defaults to `0.1.0+git<short-sha>`. Override with `VERSION=...`.

## Install

```sh
sudo apt install ./dist/image-studio_<version>_amd64.deb
```

or:

```sh
sudo dpkg -i ./dist/image-studio_<version>_amd64.deb
sudo apt -f install
```

The post-install script creates the `image-studio` system user, enables the service and starts it. Open `http://127.0.0.1:3000` or run `image-studio` to open the UI.

```sh
systemctl status image-studio
journalctl -u image-studio -f
```

## Point at a real backend

Edit `/etc/default/image-studio`. For a remote Mac/GPU backend:

```sh
BACKEND_URL=http://your-mac-or-gpu-backend:8000
BACKEND_MANAGE=0
```

For the bundled CPU backend, keep `BACKEND_MANAGE=1` and
`BACKEND_PYTHON=/opt/image-studio/venv/bin/python`, and optionally change
`IMAGE_STUDIO_CPU_MODEL_DIR`.

Then restart:

```sh
sudo systemctl restart image-studio
```

## Uninstall

```sh
sudo apt remove image-studio
```

Add `purge` if you also want the `image-studio` system user removed.

## License

Upstream `image-studio` is Apache 2.0. The package includes the upstream `LICENSE` and `ATTRIBUTIONS.md`.

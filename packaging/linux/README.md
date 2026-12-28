# Linux `.deb` packaging for Prism Image Studio

This directory builds a self-hosted Linux package for the `image-studio` web UI. It is a fork addition and does not modify the original application logic except enabling Next.js standalone output in `frontend/next.config.ts`.

## What the package installs

- `/opt/image-studio/app` — production Next.js frontend with static assets and public files.
- `/opt/image-studio/node` — bundled Node.js 22.22.1 runtime for `amd64`.
- `/opt/image-studio/backend`, `/opt/image-studio/backend_gpu`, `/opt/image-studio/backend_cpu`, `/opt/image-studio/docs` — original backend source, the CPU-only backend source and documentation.
- `/opt/image-studio/bin/image-studio` — launcher that opens the UI.
- `/opt/image-studio/bin/image-studio-backend-setup` — notes for enabling a generation backend.
- `/lib/systemd/system/image-studio.service` — serves the UI on `http://127.0.0.1:3000`.
- `/etc/default/image-studio` — runtime configuration for backend URL, port and host.
- `/usr/share/applications/image-studio.desktop` and the icon.

## Hardware requirement

The original application generates images with FLUX.2 Klein. The generation backend requires one of:

- Apple Silicon macOS with MLX and the pinned PrismML `mflux`/`mlx` packages.
- An NVIDIA CUDA GPU host for `backend_gpu/` (H100-class reference performance).

This package installs the UI on ordinary `amd64` Linux. On a machine without one of those backends, the UI loads in discovery-failed mode and generation returns an error until `NEXT_PUBLIC_BACKEND_URL` points to a running backend. The package does not bundle the multi-gigabyte Python model stack or model checkpoints.

The package also ships the source of `backend_cpu/`, a CPU-only sequential-residency backend for x86-64 hosts without MLX or CUDA. It is source-only in the package: set up a Python environment with `torch` (CPU), `transformers`, `diffusers`, `fastapi`, `uvicorn` and the Bonsai ternary checkpoint as described in [`docs/cpu-backend.md`](../../docs/cpu-backend.md), then run `python -m backend_cpu serve --port 8000`.

## Build

```sh
packaging/linux/build-deb.sh
```

Requirements: Node.js 20+, npm, `dpkg-deb`, `curl`, `tar`, `xz`. The script:

1. Builds the frontend in standalone mode.
2. Downloads and bundles Node.js 22.22.1 for `amd64`.
3. Copies the backend source and documentation.
4. Writes the Debian control files and builds the package.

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

Edit `/etc/default/image-studio`:

```sh
NEXT_PUBLIC_BACKEND_URL=http://your-mac-or-gpu-backend:8000
```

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

# Linux `.deb` packaging for Prism Image Studio

This directory builds a self-hosted Linux package for the `image-studio` web UI. It is a fork addition: it replaces the heavy Next.js frontend with the lightweight Vite + React SPA and single-file Hono server in `frontend-lite/`, while leaving the upstream `frontend/` untouched.

## What the package installs

- `/opt/image-studio/dist` — production Vite build (index.html, one JS bundle, one CSS file, local fonts and brand assets, under 1 MB).
- `/opt/image-studio/server/index.mjs` — bundled Hono + static-file server (about 35 KB, no runtime node_modules).
- `/opt/image-studio/node/bin/node` — Node.js 22.22.1 binary only (no npm/corepack/headers; saves about 80 MB).
- `/opt/image-studio/backend`, `/opt/image-studio/backend_gpu`, `/opt/image-studio/backend_cpu`, `/opt/image-studio/docs` — original backend source, the CPU-only backend source and documentation.
- `/opt/image-studio/bin/image-studio` — launcher that opens the UI.
- `/opt/image-studio/bin/image-studio-backend-setup` — notes for enabling a generation backend.
- `/lib/systemd/system/image-studio.service` — serves the UI on `http://127.0.0.1:3000`.
- `/etc/default/image-studio` — runtime configuration for backend URL, port and host.
- `/usr/share/applications/image-studio.desktop` and the icon.

## Hardware requirement

The original application generates images with FLUX.2 Klein. The generation backend requires one of:

- The CPU-only backend in `backend_cpu/` on an x86-64 host (source-only in the package; needs Python + torch and the ~3.9 GB checkpoint, see [`docs/cpu-backend.md`](../../docs/cpu-backend.md)).
- Apple Silicon macOS with MLX and the pinned PrismML `mflux`/`mlx` packages.
- An NVIDIA CUDA GPU host for `backend_gpu/` (H100-class reference performance).

The package does not bundle the multi-gigabyte Python model stack or model checkpoints. Without a running backend the UI loads in discovery-failed mode until `BACKEND_URL` (or `NEXT_PUBLIC_BACKEND_URL`) points at one.

## Build

```sh
packaging/linux/build-deb.sh
```

Requirements: Node.js 20+, npm, `dpkg-deb`, `curl`, `tar`, `xz`. The script:

1. Installs dependencies and builds `frontend-lite/` (Vite client + esbuild-bundled Hono server).
2. Downloads Node.js 22.22.1 and extracts only `bin/node` and its licence.
3. Copies the backend sources and documentation.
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
BACKEND_URL=http://your-mac-gpu-or-cpu-backend:8000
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

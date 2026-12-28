# CPU-only backend (`backend_cpu/`)

`backend_cpu/` runs Bonsai Image 4B ternary natively on an x86-64 CPU with no
GPU, no CUDA and no MLX runtime. It is API-compatible with `backend/server.py`
(`GET /backends`, `POST /generate`, `POST /generate/compare`), so the existing
Next.js studio works unchanged against it.

The upstream Mac backend needs Apple MLX and the CUDA arm needs an NVIDIA GPU.
This backend uses the same `prism-ml/bonsai-image-ternary-4B-mlx-2bit`
checkpoint (packed uint32 MLX weights + scales/biases) and dequantizes weights
on the fly in PyTorch.

## Architecture: sequential residency

Only one model stage is resident in memory at a time, mirroring the on-device
"load, run, evict" pipeline:

| Stage | Resident component | Peak memory (approx) | Notes |
| :--- | :--- | ---: | :--- |
| 1. Text encode | Qwen3-4B 4-bit encoder | one decoder layer + embeddings (~0.5 GB) | Layers are built one at a time from the memory-mapped safetensors file, run, and freed. Captures hidden states from layers 9, 18 and 27 as `(B, L, 3 * 2560)`. Prompt is trimmed to its real tokens by default. |
| 2. Denoise | Ternary Flux2 transformer (packed 2-bit g128) | ~2.4 GB RSS | Built on the `meta` device; the 100 matrix-heavy linears become `TernaryLinear` modules holding only the packed uint32 words + BF16 scales/biases. `_unpack_codes` + `dequant_affine` unpack output-row chunks on the fly, multiply, and discard the chunk. FlowMatch-Euler with the mflux empirical-`mu` shift, 4 steps, guidance 1.0. |
| 3. Decode | Flux2 VAE (FP32) | ~0.6 GB | `bn` denormalisation, unpatchify, tiled VAE decode, then the VAE is freed. |

After each stage the module is deleted (`del`), `gc.collect()` runs, and only
the small stage output (prompt embeddings, latents, PNG) carries over to the
next stage. Prompt embeddings are kept in a small cache (4 entries) across
requests so repeated prompts skip stage 1.

## Correctness notes

- Packed weights were verified bit-for-bit against MLX
  `mx.dequantize(..., bits=2, group_size=128, mode="affine")` on the ternary
  layers.
- The Qwen3 streaming encoder reproduces the MLX reference `Qwen3TextEncoder`
  prompt embeddings (cosine similarity > 0.99999 on the test prompt).
- A subtle bug worth knowing about: constructing `Qwen3Config` from a raw JSON
  dict leaves `_attn_implementation` unset; `create_causal_mask` then returns
  `None` and every decoder layer silently runs full bidirectional attention
  over padding tokens, which turns the output image into scrambled stripes.
  `_load_config` pins `sdpa` explicitly; `tests/test_text_encoder_config.py`
  guards the regression.

## Setup

Requirements: Python 3.12, ~4 GB free disk for the checkpoint, ~1.5 GB for the
Python environment, x86-64 CPU with AVX2/AVX-512 (AVX-512 recommended), and at
least ~4 GB free RAM during a 512x512 render (~3 GB peak RSS).

```sh
python3 -m venv /path/to/venv
/path/to/venv/bin/pip install \
  torch --index-url https://download.pytorch.org/whl/cpu
/path/to/venv/bin/pip install \
  transformers diffusers safetensors accelerate pillow numpy \
  fastapi uvicorn huggingface_hub

# Download the checkpoint (about 3.9 GB)
huggingface-cli download prism-ml/bonsai-image-ternary-4B-mlx-2bit \
  --local-dir /var/tmp/image-studio-cpu/model \
  --include "*.json" "*.safetensors" "*.txt" "*.jinja" "*.md"
```

The checkpoint root must contain `transformer-packed-mflux/`,
`text_encoder-mlx-4bit/`, `tokenizer/`, `vae/` and `scheduler/`.

## Downloading the model from the UI

The checkpoint is not bundled with the installer. With the backend server
running, the studio exposes:

- `GET /model` — status: `installed`, `downloading`, `percent`,
  `downloaded_bytes`, `total_bytes`, `current_file`, `files_done`, `files_total`, `error`
- `POST /model/download` — starts a background download of
  `prism-ml/bonsai-image-ternary-4B-mlx-2bit` (only the 16 files the CPU
  pipeline reads, about 3.87 GB) into `IMAGE_STUDIO_CPU_MODEL_DIR`
- `POST /model/cancel` — stops the download; partial files are kept as
  `.part` and resumed on the next attempt

The UI shows a "Download the Bonsai model" panel whenever `/model` reports
`installed: false`; after it finishes the render form unlocks automatically.
The download uses Hugging Face Hub file URLs and supports `HF_TOKEN` if the
repository ever becomes gated. Override the repository with
`IMAGE_STUDIO_CPU_MODEL_REPO`.

## Run

Single image:

```sh
python -m backend_cpu generate \
  "a red apple on a wooden table" \
  --width 512 --height 512 --steps 4 --seed 42 \
  --output out.png
```

HTTP server (same API as the upstream backend):

```sh
python -m backend_cpu serve --host 127.0.0.1 --port 8000
```

`GET /backends` reports `kind: "mlx"`, `supported_families: ["bonsai-ternary"]`
and `healthy: true` (plus `"cpu": true`) so the stock studio UI lists the
Bonsai ternary family. The server serialises generations behind an
`asyncio.Lock` because the pipeline holds one stage resident at a time.

### Environment variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `IMAGE_STUDIO_CPU_MODEL_DIR` | `/var/tmp/image-studio-cpu/model` | Checkpoint root. `MFLUX_STUDIO_BAKED_MODEL_PATH` is also honoured. |
| `IMAGE_STUDIO_CPU_MAX_SEQUENCE_LENGTH` | `512` | Token cap for the text encoder (trimmed prompts are usually much shorter). |
| `IMAGE_STUDIO_CPU_TRIM_PROMPT` | `1` | Set `0` to pad prompts to the full sequence length (slower; closer to the padded MLX reference). |

## Measured timings

Intel Core i3-1115G4 (2 cores / 4 threads, AVX-512), 4 threads, 11 GB RAM, with
other workloads running on the machine:

| Size | Steps | Text encode | Transformer | VAE | Total | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 256 | 4 | 18.6 s | 193.7 s | 5.5 s | 218 s | 2.8 GB |
| 512 × 512 | 4 | 63.1 s | 294.0 s | 18.2 s | 376 s | 3.0 GB |

Both runs used prompt `"a red apple on a wooden table"`, seed 42, trimmed
prompt (19 tokens). The transformer dominates and scales roughly linearly with
token count (`(W/16) * (H/16)` image tokens plus the trimmed prompt). A
512 × 512 render finishes in about 6.3 minutes on this 2-core CPU; under
heavier load it can take longer, so the frontend's render timeout is 30 minutes.
The VAE stage uses `enable_tiling()`.

## Linux `.deb` and user install

The local user install on this machine runs:

- UI: `image-studio.service` (`systemctl --user`), `http://127.0.0.1:3000`
- CPU backend: `image-studio-backend.service` (`systemctl --user`), `http://127.0.0.1:8000`
- Config: `~/.config/image-studio-cpu.env`
- Model + venv: `/var/tmp/image-studio-cpu/`

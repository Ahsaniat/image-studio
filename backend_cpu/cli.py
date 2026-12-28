"""Command line entry point for the CPU-only Bonsai backend.

    python -m backend_cpu generate "a red apple on a wooden table" --width 512 --height 512 --steps 4
    python -m backend_cpu serve --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

DEFAULT_MODEL_DIR = "/var/tmp/image-studio-cpu/model"


def _cmd_generate(args: argparse.Namespace) -> int:
    from backend_cpu.pipeline import DEFAULT_GUIDANCE, generate

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_dir = args.model_dir or os.getenv("IMAGE_STUDIO_CPU_MODEL_DIR") or DEFAULT_MODEL_DIR
    output = Path(args.output) if args.output else Path(f"bonsai_{args.width}x{args.height}_seed{args.seed}.png")

    def on_stage(name: str, seconds: float) -> None:
        print(f"[stage] {name}: {seconds:.1f}s", flush=True)

    t0 = time.perf_counter()
    image, timings = generate(
        model_dir,
        args.prompt,
        height=args.height,
        width=args.width,
        steps=args.steps,
        seed=args.seed,
        max_sequence_length=args.max_sequence_length,
        guidance=args.guidance if args.guidance is not None else DEFAULT_GUIDANCE,
        trim_prompt=not args.no_trim,
        tiling=not args.no_tiling,
        on_stage=on_stage,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print(f"saved {output} ({image.size[0]}x{image.size[1]}) total={time.perf_counter()-t0:.1f}s")
    print(json.dumps(timings))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.model_dir:
        os.environ["IMAGE_STUDIO_CPU_MODEL_DIR"] = args.model_dir
    uvicorn.run(
        "backend_cpu.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
        timeout_keep_alive=120,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend_cpu")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Render one PNG on the CPU pipeline.")
    gen.add_argument("prompt")
    gen.add_argument("--model-dir", default=None)
    gen.add_argument("--width", type=int, default=512)
    gen.add_argument("--height", type=int, default=512)
    gen.add_argument("--steps", type=int, default=4)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--guidance", type=float, default=None)
    gen.add_argument("--max-sequence-length", type=int, default=512)
    gen.add_argument("--output", "-o", default=None)
    gen.add_argument("--no-trim", action="store_true", help="Pad the prompt to max_sequence_length.")
    gen.add_argument("--no-tiling", action="store_true", help="Disable tiled VAE decode.")
    gen.set_defaults(func=_cmd_generate)

    serve = sub.add_parser("serve", help="Run the FastAPI server on the CPU pipeline.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model-dir", default=None)
    serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

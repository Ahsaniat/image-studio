"""CPU sequential-residency pipeline for Bonsai Image 4B ternary.

Stage 1 loads the streaming Qwen3 text encoder, computes prompt embeddings,
and evicts the encoder. Stage 2 loads the packed ternary transformer, runs
the FlowMatch-Euler denoise loop with on-the-fly dequantized linears, and
evicts the transformer. Stage 3 loads the FP32 VAE, decodes the latents, and
returns a PIL image. Only one stage is resident at a time.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, MutableMapping

import numpy as np
import torch
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler, Flux2Pipeline
from diffusers.pipelines.flux2.pipeline_flux2 import retrieve_timesteps

from backend_cpu.text_encoder import KLEIN_OUTPUT_LAYERS, Qwen3StreamingEncoder
from backend_cpu.transformer import load_ternary_transformer
from backend_cpu.vae import load_vae

log = logging.getLogger(__name__)

DEFAULT_GUIDANCE = 1.0
DEFAULT_STEPS = 4


def _mflux_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def _load_scheduler(model_dir: Path) -> FlowMatchEulerDiscreteScheduler:
    sched_dir = model_dir / "scheduler"
    if sched_dir.is_dir():
        return FlowMatchEulerDiscreteScheduler.from_pretrained(str(sched_dir))
    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=3.0,
        use_dynamic_shifting=True,
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=256,
        max_image_seq_len=4096,
    )


@torch.no_grad()
def generate(
    model_dir: str | Path,
    prompt: str,
    *,
    height: int = 512,
    width: int = 512,
    steps: int = DEFAULT_STEPS,
    seed: int = 0,
    max_sequence_length: int = 512,
    guidance: float = DEFAULT_GUIDANCE,
    prompt_embeds: torch.Tensor | None = None,
    prompt_cache: MutableMapping[Any, torch.Tensor] | None = None,
    prompt_cache_key: Any = None,
    trim_prompt: bool = True,
    scheduler: FlowMatchEulerDiscreteScheduler | None = None,
    tiling: bool = True,
    on_stage: Callable[[str, float], None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    model_dir = Path(model_dir)
    if height % 32 or width % 32:
        raise ValueError(f"height={height} and width={width} must be multiples of 32")

    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    # Stage 1: text encoder, then evict it. Prompt embeddings are tiny (a few
    # hundred KB to a few MB), so keeping a small cache of them costs nothing
    # next to the encoder and makes repeated prompts/seeds much cheaper.
    if prompt_embeds is None and prompt_cache is not None and prompt_cache_key in prompt_cache:
        prompt_embeds = prompt_cache[prompt_cache_key]
    if prompt_embeds is None:
        encoder = Qwen3StreamingEncoder(model_dir)
        prompt_embeds = encoder.encode(
            prompt, max_sequence_length=max_sequence_length, trim=trim_prompt
        )
        del encoder
        gc.collect()
        if prompt_cache is not None and prompt_cache_key is not None:
            while len(prompt_cache) >= 4:
                prompt_cache.pop(next(iter(prompt_cache)))
            prompt_cache[prompt_cache_key] = prompt_embeds
    timings["text_encode"] = time.perf_counter() - t0
    if on_stage:
        on_stage("text_encode", timings["text_encode"])

    t1 = time.perf_counter()
    # Stage 2: packed ternary transformer, then evict it.
    transformer, handle = load_ternary_transformer(model_dir)
    try:
        if scheduler is None:
            scheduler = _load_scheduler(model_dir)
        text_ids = Flux2Pipeline._prepare_text_ids(prompt_embeds)
        vae_cfg = json.loads((model_dir / "vae" / "config.json").read_text())
        vae_scale_factor = 2 ** (len(vae_cfg["block_out_channels"]) - 1)
        h_lat = 2 * (height // (vae_scale_factor * 2))
        w_lat = 2 * (width // (vae_scale_factor * 2))
        in_channels_latents = transformer.config.in_channels // 4

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise_shape = (1, in_channels_latents * 4, h_lat // 2, w_lat // 2)
        latents_4d = torch.randn(noise_shape, generator=gen, dtype=torch.float32)
        latent_ids = Flux2Pipeline._prepare_latent_ids(latents_4d)
        latents = Flux2Pipeline._pack_latents(latents_4d)
        image_seq_len = latents.shape[1]

        mu = _mflux_empirical_mu(image_seq_len=image_seq_len, num_steps=steps)
        sigmas = np.linspace(1.0, 1.0 / steps, steps)
        if hasattr(scheduler.config, "use_flow_sigmas") and scheduler.config.use_flow_sigmas:
            sigmas = None
        timesteps, _ = retrieve_timesteps(
            scheduler, steps, torch.device("cpu"), sigmas=sigmas, mu=mu
        )
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(0)

        guidance_t = torch.full([1], guidance, dtype=torch.float32)
        guidance_t = guidance_t.expand(latents.shape[0])
        for step_idx, t in enumerate(timesteps):
            step_t0 = time.perf_counter()
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            noise_pred = transformer(
                hidden_states=latents,
                timestep=timestep / 1000,
                guidance=guidance_t,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_ids,
                return_dict=False,
            )[0]
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            log.info(
                "transformer step %d/%d done in %.1fs", step_idx + 1, len(timesteps),
                time.perf_counter() - step_t0,
            )
        timings["transformer"] = time.perf_counter() - t1
        if on_stage:
            on_stage("transformer", timings["transformer"])
    finally:
        del transformer
        try:
            handle.__exit__(None, None, None)
        except Exception:
            pass
        gc.collect()

    t2 = time.perf_counter()
    # Stage 3: VAE decode, then evict it.
    vae = load_vae(model_dir, tiling=tiling)
    try:
        latents = Flux2Pipeline._unpack_latents_with_ids(latents, latent_ids)
        latents = latents.to(torch.float32)
        bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents.dtype)
        bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
            latents.dtype
        )
        latents = latents * bn_std + bn_mean
        latents = Flux2Pipeline._unpatchify_latents(latents)
        image = vae.decode(latents, return_dict=False)[0]
    finally:
        del vae
        gc.collect()
    timings["vae"] = time.perf_counter() - t2
    timings["total"] = time.perf_counter() - t0
    if on_stage:
        on_stage("vae", timings["vae"])

    img = image[0].clamp(-1.0, 1.0).float()
    img = (img + 1.0) * 127.5
    img = img.clamp(0.0, 255.0).round().to(torch.uint8)
    img = img.permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(img, mode="RGB"), timings

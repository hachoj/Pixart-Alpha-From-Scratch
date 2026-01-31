import functools
import os
import sys
from typing import cast

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchdiffeq
from einops import rearrange
from torch.amp import autocast
from models.gemma import get_shared_gemma, clear_shared_gemma

from models.mmDiT.dit import DiT
from models.vae import get_shared_vae, clear_shared_vae


def strip_orig_mod(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    def clean_key(key: str) -> str:
        cleaned = key.replace("_orig_mod", "")
        return cleaned.lstrip(".")

    return {clean_key(k): v for k, v in state_dict.items()}


@functools.lru_cache(maxsize=1)
def _load_model(model_path):
    mmDiT_config: dict[str, int] = {
        "in_dim": 16,
        "dim": 1152,
        "cond_dim": 256,
        "text_dim": 2048,
        "num_heads": 16,
        "mlp_ratio": 4,
        "num_blocks": 28,
        "patch_size": 2,
        "base_image_size": 32,  # Stays at 32 for multi-resolution support
    }
    model = DiT(**mmDiT_config)

    if os.path.exists(model_path):
        state_dict = torch.load(os.path.abspath(model_path), map_location="cpu")[
            "model_ema"
        ]
        state_dict = strip_orig_mod(state_dict)
    else:
        raise ValueError("Invalid model path")

    model.load_state_dict(state_dict)
    return model


def clear_model_cache():
    """Clear the cached DiT model to free up GPU memory with proper synchronization."""
    import time
    _load_model.cache_clear()
    clear_shared_vae()
    clear_shared_gemma()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        time.sleep(0.5)  # Give GPU time to actually free memory




@torch.inference_mode()
def generate_samples(
    model,
    noise,
    text_tokens,
    text_mask,
    num_steps=24,
    num_save_steps=24,
    guidance_scale=4.0,
    alpha=1.75,
):
    text_tokens = text_tokens.to(device=noise.device)
    text_mask = text_mask.to(device=noise.device)
    if text_mask.dtype is not torch.bool:
        text_mask = text_mask.bool()
    if num_save_steps == 1:
        save_times = torch.tensor([0.0, 1.0], device=noise.device)
    else:
        save_times = torch.linspace(0.0, 1.0, num_save_steps, device=noise.device)

    def vector_field(s, y):
        denom = 1 + (alpha - 1) * (1 - s)
        t = s / denom
        dtds = alpha / (denom * denom)
        t_batch = torch.full((y.shape[0],), t, device=y.device, dtype=y.dtype)
        with autocast(
            device_type=y.device.type,
            dtype=torch.bfloat16,
            enabled=(y.device.type == "cuda"),
        ):
            if guidance_scale == 1.0:
                out = model(y, t_batch, text_tokens, text_mask)
            else:
                y_cat = torch.cat([y, y], dim=0)
                t_cat = torch.cat([t_batch, t_batch], dim=0)
                text_tokens_uncond = torch.zeros_like(text_tokens)
                text_mask_uncond = torch.zeros_like(text_mask, dtype=torch.bool)
                tokens_cat = torch.cat([text_tokens, text_tokens_uncond], dim=0)
                masks_cat = torch.cat([text_mask, text_mask_uncond], dim=0)
                out_cat = model(y_cat, t_cat, tokens_cat, masks_cat)
                out_cond, out_uncond = out_cat.chunk(2, dim=0)
                out = out_uncond + guidance_scale * (out_cond - out_uncond)
        if isinstance(dtds, torch.Tensor):
            dtds = dtds.to(device=y.device, dtype=y.dtype)
        else:
            dtds = torch.tensor(dtds, device=y.device, dtype=y.dtype)
        return out.to(y.dtype) * dtds

    sol = torchdiffeq.odeint(
        vector_field,
        noise,
        save_times,
        method="euler",
        options={"step_size": 1.0 / num_steps},
    )

    if isinstance(sol, tuple):
        if len(sol) != 1:
            raise TypeError(
                f"Expected single-state solution tensor, got tuple of length {len(sol)}."
            )
        sol = sol[0]

    sol = cast(torch.Tensor, sol)
    sol = sol.permute(1, 0, 2, 3, 4)
    if num_save_steps == 1:
        sol = sol[:, -1:, ...]
    return sol


def generate(
    model_path: str,
    prompt: str | list[str],
    seed: int | None = None,
    device: str = "cuda",
    max_input_length: int = 320,
    pair_noise: bool = False,
    alpha: float = 1.75,
    guidance_scale: float = 4.0,
    num_steps: int = 24,
):
    """
    Generate a 512x512 image from a text prompt using Stage 5/6 model.

    Args:
        model_path: Path to the model checkpoint
        prompt: Text prompt (or list of prompts) describing the image to generate
        seed: Random seed for noise generation (optional)
        device: Device to run generation on (default: "cuda")
        max_input_length: Maximum length for tokenized input (default: 320)
        alpha: Sampling time bias (1.0 = no change)
        guidance_scale: CFG scale (1.0 = no guidance)

    Returns:
        torch.Tensor of shape [3, 512, 512] (or [B, 3, 512, 512])
        with the final generated image
    """
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    batch_size = len(prompts)

    # Set seed if provided
    if seed is not None:
        torch.manual_seed(seed)

    # Load model, VAE, and text encoder
    model = _load_model(model_path)
    model = model.to(device=device)
    model.eval()

    vae = get_shared_vae()
    vae = vae.to(device=device)

    gemma, tokenizer = get_shared_gemma(device=device)

    # Tokenize and encode text
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=max_input_length,
        return_tensors="pt",
    )
    text_inputs = {
        "input_ids": text_inputs["input_ids"].to(device=device),
        "attention_mask": text_inputs["attention_mask"].to(device=device),
    }

    with torch.inference_mode():
        with autocast(
            device_type=device,
            dtype=torch.bfloat16,
            enabled=(device == "cuda"),
        ):
            text_tokens = gemma.encoder(**text_inputs).last_hidden_state

    text_mask = text_inputs["attention_mask"].bool()

    # Generate noise - 16x64x64 latents for 512x512 output
    if pair_noise and batch_size % 2 == 0:
        base_noise = torch.randn(
            (batch_size // 2, 16, 64, 64),
            dtype=torch.float32,
            device=device,
        )
        noise = base_noise.repeat(2, 1, 1, 1)
    else:
        noise = torch.randn((batch_size, 16, 64, 64), dtype=torch.float32, device=device)

    # Generate final latents
    generated_latents = generate_samples(
        model,
        noise,
        text_tokens,
        text_mask,
        num_steps=num_steps,
        num_save_steps=1,
        guidance_scale=guidance_scale,
        alpha=alpha,
    )  # Shape: [B, 1, 16, 64, 64]

    # Denormalize latents
    LATENT_MEAN = 0.177456
    scaling_factor = vae.config.scaling_factor  # pyrefly:ignore
    generated_latents = (generated_latents + LATENT_MEAN) / scaling_factor

    # Prepare for VAE decode
    vae_param = next(vae.parameters())
    vae_device = vae_param.device
    vae_dtype = vae_param.dtype
    generated_latents = generated_latents.to(device=vae_device, dtype=vae_dtype)

    # Decode final timestep
    final_latents = generated_latents[:, -1]
    decoded_images = vae.decode(final_latents)[0]  # Shape: [B, 3, 512, 512]

    # Clamp to [0, 1]
    decoded_images = decoded_images.clamp(0, 1)

    # Return final image
    if batch_size == 1:
        return decoded_images[0]
    return decoded_images

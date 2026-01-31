import functools
import torch
from diffusers.models import AutoencoderKL


def create_vae():
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/stable-diffusion-3-medium-diffusers",
        subfolder="vae",
        torch_dtype=torch.bfloat16,
    )
    return vae


@functools.lru_cache(maxsize=1)
def get_shared_vae():
    vae = create_vae()
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    return vae


def clear_shared_vae():
    get_shared_vae.cache_clear()

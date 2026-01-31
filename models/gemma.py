import functools

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


@functools.lru_cache(maxsize=1)
def get_shared_gemma(device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained("google/t5gemma-xl-xl-ul2")
    gemma = AutoModelForSeq2SeqLM.from_pretrained(
        "google/t5gemma-xl-xl-ul2",
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    gemma = gemma.model
    gemma.eval()
    for param in gemma.parameters():
        param.requires_grad = False
    return gemma, tokenizer


def clear_shared_gemma():
    get_shared_gemma.cache_clear()

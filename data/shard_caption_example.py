"""
Example: shard + caption + VAE-encode into latent shards.

This file is a sanitized copy of an internal sharding/captioning pipeline script.
It is meant to show the *structure* of the data generation process:

1) Stream a webdataset shard
2) Decode/resize images
3) Caption images with a vision-language model served by vLLM
4) Tokenize captions for a text encoder
5) Encode images into latents with a VAE
6) Save fixed-size `.pt` shards containing latents + token ids + attention masks

It intentionally does NOT include any real dataset identifiers/URLs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from io import BytesIO
from typing import Any, Iterable

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Guard against stale SLURM scratch paths in TorchInductor/Triton caches.
cache_root = os.path.join(os.path.expanduser("~"), ".cache", "pixart_vllm")
cache_dirs = {
    "TORCHINDUCTOR_CACHE_DIR": os.path.join(cache_root, "torchinductor"),
    "TORCH_COMPILE_CACHE_DIR": os.path.join(cache_root, "torch_compile"),
    "TRITON_CACHE_DIR": os.path.join(cache_root, "triton"),
    "TMPDIR": os.path.join(cache_root, "tmp"),
    "TMP": os.path.join(cache_root, "tmp"),
    "TEMP": os.path.join(cache_root, "tmp"),
}

for key, path in cache_dirs.items():
    current = os.environ.get(key)
    if not current or current.startswith("/scratch/local/"):
        os.makedirs(path, exist_ok=True)
        os.environ[key] = path

from PIL import Image, ImageOps
from diffusers.models import AutoencoderKL
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, AutoTokenizer
from vllm import LLM, SamplingParams
import torch
import torchvision.transforms.v2 as v2
import webdataset as wds


def _parse_json_safely(blob: Any) -> dict[str, Any] | None:
    if blob is None:
        return None
    if isinstance(blob, dict):
        return blob
    if isinstance(blob, (bytes, bytearray)):
        try:
            return json.loads(blob.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
    if isinstance(blob, str):
        try:
            return json.loads(blob)
        except json.JSONDecodeError:
            return None
    return None


def _pick_image_bytes(sample: dict[str, Any]) -> bytes | None:
    for ext in ("jpg", "jpeg", "png"):
        val = sample.get(ext)
        if isinstance(val, (bytes, bytearray)):
            return bytes(val)
    return None


def _decode_pil_image_safely(image_bytes: bytes) -> Image.Image | None:
    try:
        with Image.open(BytesIO(image_bytes)) as im:
            im.load()
            return im.convert("RGB")
    except (OSError, ValueError):
        return None


def _normalize_quotes(text: str) -> str:
    return (
        text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Example sharding + captioning pipeline (anonymized dataset)."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        required=True,
        help=(
            "Template URL for webdataset shards, e.g. "
            "'https://host/path/train_{i:04d}.tar' (must include '{i}')."
        ),
    )
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--out-dir", type=str, default="data/stageX/example_dataset")
    parser.add_argument("--records-per-shard", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=112)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--max-shard-retries", type=int, default=3)
    parser.add_argument("--retry-backoff-sec", type=int, default=5)
    parser.add_argument("--min-side", type=int, default=512)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=None)
    return parser.parse_args()


def prepare_inputs_for_vllm(messages, processor):
    prompt = processor.apply_chat_template(  # pyrefly:ignore
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )

    mm_data = {}
    if image_inputs is not None:
        mm_data["image"] = image_inputs
    if video_inputs is not None:
        mm_data["video"] = video_inputs  # pyrefly:ignore

    return {
        "prompt": prompt,
        "multi_modal_data": mm_data,
        "mm_processor_kwargs": video_kwargs,
    }


def iter_images_from_webdataset(args: argparse.Namespace) -> Iterable[Image.Image]:
    end_shard = args.end_shard if args.end_shard is not None else args.num_shards
    for shard_idx in range(args.start_shard, end_shard):
        if shard_idx % args.world_size != args.rank:
            continue
        url = args.base_url.format(i=shard_idx)
        print(f"Reading {url}...")

        for attempt in range(args.max_shard_retries):
            total_samples = 0
            decoded_samples = 0
            kept_samples = 0

            ds = wds.WebDataset(
                url,
                shardshuffle=False,
                handler=wds.handlers.warn_and_continue,
                empty_check=False,
            )

            for sample in ds:
                total_samples += 1

                image_bytes = _pick_image_bytes(sample)
                if image_bytes is None:
                    continue

                img = _decode_pil_image_safely(image_bytes)
                if img is None:
                    continue
                decoded_samples += 1

                if img.size[0] <= args.min_side or img.size[1] <= args.min_side:
                    continue
                kept_samples += 1
                yield img

            if total_samples > 0:
                print(
                    f"Shard {shard_idx:04d} stats: "
                    f"total={total_samples} decoded={decoded_samples} kept={kept_samples} "
                    f"dropped={total_samples - kept_samples}"
                )
                break

            if attempt < args.max_shard_retries - 1:
                sleep_for = args.retry_backoff_sec * (attempt + 1)
                print(f"Shard {shard_idx:04d} empty, retrying in {sleep_for}s...")
                time.sleep(sleep_for)
            else:
                raise RuntimeError(f"Shard {shard_idx:04d} yielded no samples.")


def main(args: argparse.Namespace) -> None:
    # Prompts are kept inline for the public example.
    long_prompt = (
        "Describe the image in rich detail for a text-to-image training caption. "
        "Mention key subjects, attributes, environment, and style. Avoid named artists."
    )
    short_prompt = (
        "Write a short caption describing the main content. Avoid named artists."
    )

    os.makedirs(args.out_dir, exist_ok=True)

    # These defaults are placeholders; set env vars to match your environment/models.
    vlm_model = os.environ.get("VLM_MODEL", "your-vlm-model")
    text_tokenizer_model = os.environ.get("TEXT_TOKENIZER_MODEL", "your-text-tokenizer")
    vae_model_id = os.environ.get("VAE_MODEL_ID", "your-vae-model")
    max_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "2128"))
    qwen_image_size = int(os.environ.get("VLM_IMAGE_SIZE", "768"))
    mm_encoder_attn_backend = os.environ.get("VLLM_MM_ENCODER_ATTN_BACKEND", "TORCH_SDPA")
    attention_backend = os.environ.get("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")

    vae = AutoencoderKL.from_pretrained(
        vae_model_id,
        subfolder=os.environ.get("VAE_SUBFOLDER", "vae"),
        torch_dtype=torch.bfloat16,
    ).to(device="cuda")

    processor = AutoProcessor.from_pretrained(vlm_model, padding_side="left")
    llm = LLM(
        model=vlm_model,
        max_model_len=max_model_len,
        mm_encoder_attn_backend=mm_encoder_attn_backend,
        attention_backend=attention_backend,
        trust_remote_code=True,
        gpu_memory_utilization=0.70,
        enforce_eager=False,
        tensor_parallel_size=torch.cuda.device_count(),
        seed=0,
    )
    sampling_params = SamplingParams(
        temperature=0.30,
        top_p=0.8,
        top_k=40,
        max_tokens=args.max_tokens,
    )

    tokenizer = AutoTokenizer.from_pretrained(text_tokenizer_model)

    for param in vae.parameters():
        param.requires_grad = False
    vae.eval()

    latent_transform = v2.Compose(
        [
            v2.RGB(),
            v2.ToImage(),
            v2.ToDtype(torch.uint8, scale=False),
        ]  # pyrefly:ignore
    )

    def process_batches():
        batch_imgs: list[Image.Image] = []
        batch_vlm_imgs: list[Image.Image] = []
        for img in iter_images_from_webdataset(args):
            img_512 = ImageOps.fit(
                img, (512, 512), method=Image.BICUBIC, centering=(0.5, 0.0)
            )
            batch_imgs.append(img_512)
            batch_vlm_imgs.append(
                ImageOps.fit(
                    img,
                    (qwen_image_size, qwen_image_size),
                    method=Image.BICUBIC,
                    centering=(0.5, 0.0),
                )
            )

            if len(batch_imgs) >= args.batch_size:
                image_tensors = [latent_transform(im) for im in batch_imgs]
                yield {
                    "image_tensor": torch.stack(image_tensors, dim=0),
                    "vlm_images": batch_vlm_imgs,
                }
                batch_imgs = []
                batch_vlm_imgs = []

        if batch_imgs:
            image_tensors = [latent_transform(im) for im in batch_imgs]
            yield {"image_tensor": torch.stack(image_tensors, dim=0), "vlm_images": batch_vlm_imgs}

    dataloader = process_batches()

    records_per_shard = args.records_per_shard
    latent_buf = torch.empty((records_per_shard, 16, 64, 64), dtype=torch.bfloat16)
    long_token_buf = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int32)
    long_attention_mask = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int8)
    short_token_buf = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int32)
    short_attention_mask = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int8)

    record_idx = 0
    shard_number = args.rank

    for data in dataloader:
        iter_start = time.perf_counter()

        latent = data["image_tensor"].to(device="cuda", non_blocking=True)
        vlm_images = data["vlm_images"]

        latent = (latent / 255.0).to(dtype=torch.bfloat16)

        long_messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": long_prompt},
                    ],
                }
            ]
            for img in vlm_images
        ]
        short_messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": short_prompt},
                    ],
                }
            ]
            for img in vlm_images
        ]

        long_vllm_inputs = [prepare_inputs_for_vllm(msg, processor) for msg in long_messages]
        short_vllm_inputs = [prepare_inputs_for_vllm(msg, processor) for msg in short_messages]

        with torch.inference_mode():
            meanlogvar = vae._encode(latent)
            mean = meanlogvar[:, :16, :, :]

        long_outputs = llm.generate(long_vllm_inputs, sampling_params=sampling_params)  # pyrefly:ignore
        short_outputs = llm.generate(short_vllm_inputs, sampling_params=sampling_params)  # pyrefly:ignore

        long_text = [_normalize_quotes(out.outputs[0].text) for out in long_outputs]
        short_text = [_normalize_quotes(out.outputs[0].text) for out in short_outputs]

        if args.debug and long_text:
            os.makedirs("data/temp", exist_ok=True)
            debug_path = os.path.join(
                "data",
                "temp",
                f"example_rank{args.rank}_shard{shard_number:06d}_idx{record_idx}.png",
            )
            vlm_images[0].save(debug_path)
            print(f"Saved debug image to {debug_path}")
            print(f"Long caption: {long_text[0]}")
            print(f"Short caption: {short_text[0]}")

        long_input_ids = tokenizer(
            long_text,
            padding="max_length",
            truncation=True,
            max_length=args.max_tokens,
            return_tensors="pt",
        )
        short_input_ids = tokenizer(
            short_text,
            padding="max_length",
            truncation=True,
            max_length=args.max_tokens,
            return_tensors="pt",
        )

        long_tokens = long_input_ids["input_ids"]
        long_attn_mask = long_input_ids["attention_mask"]
        short_tokens = short_input_ids["input_ids"]
        short_attn_mask = short_input_ids["attention_mask"]

        batch_size = long_tokens.shape[0]

        if record_idx + batch_size >= records_per_shard:
            save_path = os.path.join(args.out_dir, f"shard_{shard_number:06d}.pt")
            torch.save(
                {
                    "latents": latent_buf,
                    "long_tokens": long_token_buf,
                    "long_attention_mask": long_attention_mask,
                    "short_tokens": short_token_buf,
                    "short_attention_mask": short_attention_mask,
                },
                save_path,
            )
            print(f"Saved {records_per_shard} records to {save_path}")

            shard_number += args.world_size
            record_idx = 0
            latent_buf = torch.empty((records_per_shard, 16, 64, 64), dtype=torch.bfloat16)
            long_token_buf = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int32)
            long_attention_mask = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int8)
            short_token_buf = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int32)
            short_attention_mask = torch.empty((records_per_shard, args.max_tokens), dtype=torch.int8)

        latent_buf[record_idx : record_idx + batch_size] = mean
        long_token_buf[record_idx : record_idx + batch_size] = long_tokens
        long_attention_mask[record_idx : record_idx + batch_size] = long_attn_mask
        short_token_buf[record_idx : record_idx + batch_size] = short_tokens
        short_attention_mask[record_idx : record_idx + batch_size] = short_attn_mask
        record_idx += batch_size

        if args.debug:
            end = time.perf_counter()
            print(f"Batch: {batch_size} records in {(end - iter_start):.2f}s (record_idx={record_idx})")


if __name__ == "__main__":
    main(parse_args())

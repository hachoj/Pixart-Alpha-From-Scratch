import copy
import os
import re
import time
from typing import cast

import hydra
import numpy as np
import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Format, MXFP8BlockScaling
import torch.nn as nn
import torch.nn.functional as F
import torchdiffeq
import wandb
from einops import rearrange, repeat
from omegaconf import DictConfig
from torch import Tensor
from torch.amp import autocast  # pyright:ignore

# DDP Code
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

# Dataloader
from data.data import LatentShardDatasetStage345

# Gemma
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def param_groups_weight_decay(
    model: nn.Module,
    weight_decay: float,
):
    decay = []
    no_decay = []

    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue

            full_name = f"{module_name}.{param_name}" if module_name else param_name

            if isinstance(module, (nn.LayerNorm, nn.RMSNorm, nn.Embedding)):
                no_decay.append(param)
            elif param_name == "adaLNembed":
                no_decay.append(param)
            elif param_name == "bias":
                no_decay.append(param)
            else:
                decay.append(param)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def ema_scheduler(decay, init_decay, step, warmup_steps):
    if step >= warmup_steps:
        return decay
    else:
        return ((decay - init_decay) / warmup_steps) * step + init_decay


def strip_orig_mod(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    def clean_key(key: str) -> str:
        cleaned = key.replace("_orig_mod", "")
        return cleaned.lstrip(".")

    return {clean_key(k): v for k, v in state_dict.items()}


@torch.no_grad()
def update_ema(model_ema, model, decay):
    sd = strip_orig_mod(model.module.state_dict())
    ema_sd = model_ema.state_dict()

    for k, v in sd.items():
        target_key = k
        if target_key in ema_sd and v.dtype.is_floating_point:
            ema_sd[target_key].mul_(decay).add_(v * (1 - decay))

    return model_ema


def single_sample_fn(
    model,
    noise,
    text_tokens,
    text_mask,
    num_steps=24,
    num_save_steps=6,
    guidance_scale=4.0,
):
    if noise.dim() == 3:
        noise = noise.unsqueeze(0)
    if text_tokens.dim() == 2:
        text_tokens = text_tokens.unsqueeze(0)
    if text_mask.dim() == 1:
        text_mask = text_mask.unsqueeze(0)

    samples = generate_samples(
        model,
        noise,
        text_tokens,
        text_mask,
        num_steps=num_steps,
        num_save_steps=num_save_steps,
        guidance_scale=guidance_scale,
    )
    return samples[0]


@torch.inference_mode()
def generate_samples(
    model,
    noise,
    text_tokens,
    text_mask,
    num_steps=24,
    num_save_steps=6,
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
        # Sampling is called outside the training autocast context.
        # If `noise`/`y` is BF16 but model params are FP32, Conv2d will error
        # (input BF16 vs bias FP32). Run forward under autocast on CUDA and
        # cast back to the ODE state's dtype.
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

    # torchdiffeq returns a tuple when y0 is a tuple; unwrap single-state cases.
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


def train(
    model,
    model_ema,
    gemma,
    tokenizer,
    optimizer,
    dataiter,
    vae,
    cfg,
    is_main,
    device,
    step_start=0,
):
    if cfg.wandb.enabled and is_main:
        wandb.init(
            project=cfg.wandb.project,
            config={  # optional; store hyperparameters
                "lr": cfg.train.lr,
                "batch_size": cfg.train.batch_size,
            },
            name=cfg.wandb.name,
            group="torch",
        )
        wandb.define_metric("train_step")
        wandb.define_metric("train/*", step_metric="train_step")
        wandb.define_metric("image/*", step_metric="train_step")

    # --- Transformer engine stuff ---
    mxfp8_format = Format.E4M3
    mxfp8_recipe = MXFP8BlockScaling(fp8_format=mxfp8_format)

    model_ema.eval()
    gemma.eval()
    vae.eval()

    grad_clip = float("inf")

    scaling_factor = vae.config.scaling_factor
    alpha = float(cfg.train.alpha)

    validation_noise = None
    validation_text_tokens = None
    validation_text_mask = None
    validation_text = []
    if is_main:
        validation_text = [
            "Put desired validation prompts here",
        ]

        validation_noise = torch.randn(
            (1, 16, 64, 64), dtype=torch.float32, device=device
        )
        validation_noise = repeat(
            validation_noise, "1 ... -> b ...", b=len(validation_text)
        )

        validation_inputs = tokenizer(
            validation_text,
            padding="max_length",
            truncation=True,
            max_length=cfg.train.max_input_length,
            return_tensors="pt",
        )
        validation_inputs = {
            "input_ids": validation_inputs["input_ids"].to(device=device),
            "attention_mask": validation_inputs["attention_mask"].to(device=device),
        }
        with torch.inference_mode():
            with autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                validation_text_tokens = gemma.encoder(
                    **validation_inputs
                ).last_hidden_state
        validation_text_mask = validation_inputs["attention_mask"].bool()

    start_time = time.time()

    for step in range(step_start, cfg.train.total_steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for micro_step in range(cfg.train.grad_accum):
            try:
                batch = next(dataiter)
            except StopIteration:
                break

            # the non blocking means that the CPU can keep working while
            # loading the data onto the GPU, basically just a speed up that
            # required pin memory also to be True
            latents = batch[0].to(device=device, non_blocking=True)
            caption = batch[1].to(device=device, non_blocking=True, dtype=torch.long)
            caption_mask = batch[2].to(
                device=device, non_blocking=True, dtype=torch.long
            )

            B = latents.shape[0]

            X1 = latents.to(dtype=torch.bfloat16) * scaling_factor
            # Mean shift to 0
            X1 = X1 - cfg.train.latent_mean

            # Noise tensor
            X0 = torch.randn(X1.shape, dtype=X1.dtype, device=device)

            eps = torch.randn((B,), device=device, dtype=torch.float32)
            t_base = torch.sigmoid(eps)

            t = t_base / (1 + (alpha - 1) * (1 - t_base))
            t = t.to(dtype=X1.dtype)

            t_mult = t[:, None, None, None]

            Xt = t_mult * X1 + (1 - t_mult) * X0
            V = X1 - X0

            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):  # pyrefly:ignore
                input_ids = {
                    "input_ids": caption,
                    "attention_mask": caption_mask,
                }
                with torch.no_grad():
                    text_embed = gemma.encoder(**input_ids).last_hidden_state
                text_mask = caption_mask.bool()
                drop_mask = torch.rand(B, device=device) < float(cfg.train.cfg_prob)
                text_embed[drop_mask] = 0
                text_mask[drop_mask] = 0

                with te.autocast(enabled=True, recipe=mxfp8_recipe):
                    pred = model(Xt, t, text_embed, text_mask)

            loss = F.mse_loss(V, pred) / cfg.train.grad_accum
            loss_sum += loss.detach()
            if micro_step >= cfg.train.grad_accum - 1:
                loss.backward()
            else:
                with model.no_sync():
                    loss.backward()

        for param in model.parameters():
            if param.requires_grad:
                if param.grad is not None:
                    param.main_grad.add_(param.grad)
                param.grad = param.main_grad.to(param.dtype)

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        for param in model.parameters():
            if param.requires_grad:
                param.main_grad.zero_()

        if cfg.wandb.enabled and (step + 1) % cfg.train.every_n_steps == 0:
            loss_detached = loss_sum
            dist.all_reduce(loss_detached, op=dist.ReduceOp.AVG)
            grad_norm_detached = grad_norm.detach()
            dist.all_reduce(grad_norm_detached, op=dist.ReduceOp.AVG)
            if is_main:
                wandb.log(
                    {
                        "train_step": step + 1,
                        "train/loss": loss_detached.item(),
                        "train/grad_norm": grad_norm_detached.item(),
                    }
                )
        if (step + 1) % cfg.train.every_n_ema == 0:
            decay = ema_scheduler(
                cfg.train.ema_decay, cfg.train.ema_init, step, cfg.train.ema_warmup
            )
            model_ema = update_ema(model_ema, model, decay=decay)
        if (step + 1) % cfg.train.every_n_checkpoint == 0 and is_main:
            save_dir = os.path.abspath(cfg.train.checkpoint_dir)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"model_{step + 1}.pt")
            torch.save(
                {
                    "model": model.module.state_dict(),
                    "model_ema": model_ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                },
                save_path,
            )
            # Remove anything more than 5 checkpoints (keep highest step numbers).
            # Only considers files matching model_<int>.pt in the checkpoint dir.
            checkpoints = []
            for fname in os.listdir(save_dir):
                m = re.fullmatch(r"model_(\d+)\.pt", fname)
                if m is None:
                    continue
                checkpoints.append((int(m.group(1)), os.path.join(save_dir, fname)))

            if len(checkpoints) > 5:
                checkpoints.sort(key=lambda x: x[0])  # ascending by step
                to_delete = checkpoints[: max(0, len(checkpoints) - 5)]
                for _, path in to_delete:
                    try:
                        os.remove(path)
                    except FileNotFoundError:
                        pass

        if cfg.wandb.enabled and (step + 1) % cfg.train.every_n_image == 0 and is_main:
            print("------------------------------")
            print(f" VAE device: {next(vae.parameters()).device}")
            print("------------------------------")

            model.eval()
            model_ema.eval()
            gemma.eval()
            vae.eval()
            assert (
                validation_noise is not None
                and validation_text_tokens is not None
                and validation_text_mask is not None
            )
            with torch.inference_mode():
                generated_latents_ema = generate_samples(
                    model_ema,
                    validation_noise,
                    validation_text_tokens,
                    validation_text_mask,
                    num_save_steps=1,
                    guidance_scale=cfg.train.cfg_guidance_scale,
                    alpha=alpha,
                )
                generated_latents_model = generate_samples(
                    model,
                    validation_noise,
                    validation_text_tokens,
                    validation_text_mask,
                    num_save_steps=1,
                    guidance_scale=cfg.train.cfg_guidance_scale,
                    alpha=alpha,
                )
            generated_latents_ema = (
                generated_latents_ema + cfg.train.latent_mean
            ) / vae.config.scaling_factor
            generated_latents_model = (
                generated_latents_model + cfg.train.latent_mean
            ) / vae.config.scaling_factor

            # Ensure VAE decode inputs match the VAE's device/dtype.
            vae_param = next(vae.parameters())
            vae_device = vae_param.device
            vae_dtype = vae_param.dtype
            generated_latents_ema = generated_latents_ema.to(
                device=vae_device, dtype=vae_dtype
            )
            generated_latents_model = generated_latents_model.to(
                device=vae_device, dtype=vae_dtype
            )
            decode_start_time = time.time()

            # [B,T,C,H,W]
            generated_latents_ema = generated_latents_ema.reshape(-1, 16, 64, 64)
            generated_latents_model = generated_latents_model.reshape(-1, 16, 64, 64)
            with torch.inference_mode():
                decoded_images_ema = vae.decode(generated_latents_ema)[0]
                decoded_images_model = vae.decode(generated_latents_model)[0]
            # EMA: 2 rows of 6, Regular: 2 rows of 6 (stacked vertically).
            bsz = decoded_images_ema.shape[0]
            rows = 2
            cols = 12
            if bsz != rows * cols:
                raise ValueError(f"Expected batch {rows * cols}, got {bsz}.")
            decoded_images_ema = rearrange(
                decoded_images_ema, "(r c) c2 h w -> c2 (r h) (c w)", r=rows, c=cols
            )
            decoded_images_model = rearrange(
                decoded_images_model, "(r c) c2 h w -> c2 (r h) (c w)", r=rows, c=cols
            )
            decoded_images = torch.cat(
                [decoded_images_ema, decoded_images_model], dim=1
            )
            decoded_images = (
                decoded_images.permute(1, 2, 0).clamp(0, 1).float().cpu().numpy()
                * 255.0
            ).astype(np.uint8)

            print(f"Time to decode latents: {(time.time() - decode_start_time):.4f} s.")
            end_time = time.time()
            if start_time is not None:
                wandb.log(
                    {f"train/{cfg.train.every_n_image} time": end_time - start_time}
                )

            caption = (
                "EMA rows then Regular rows; left to right is prompt order.\n"
                + "\n".join([f"{i}: {text}" for i, text in enumerate(validation_text)])
            )
            wandb.log({"image/examples": wandb.Image(decoded_images, caption=caption)})
            start_time = time.time()

            model.train()

        if step >= cfg.train.total_steps:
            break


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    # setup DDP
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    # world_size and rank are redundant on one node but good practice
    is_main: bool = True if rank == 0 else False

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl", init_method="env://"
    )  # nvidia collective communications library

    device = torch.device("cuda", local_rank)

    data_dirs = cfg.data.data_dirs
    dataset = LatentShardDatasetStage345.from_dirs(
        data_dirs, p_short=cfg.data.p_short, seed=cfg.data.seed
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.data.num_workers > 0),  # Since infinite dataloader
        drop_last=True,
    )
    dataiter = iter(dataloader)

    model = hydra.utils.instantiate(cfg.model)

    params = param_groups_weight_decay(model, cfg.train.weight_decay)
    optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, eps=1e-15)

    tokenizer = AutoTokenizer.from_pretrained("google/t5gemma-xl-xl-ul2")
    gemma = AutoModelForSeq2SeqLM.from_pretrained(
        "google/t5gemma-xl-xl-ul2",
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    gemma = gemma.model

    step_start = 0

    if os.path.exists(cfg.train.checkpoint_init_dir) and not cfg.train.is_restore:
        state_dict = torch.load(
            os.path.abspath(cfg.train.checkpoint_init_dir), map_location="cpu"
        )
        model.load_state_dict(strip_orig_mod(state_dict["model_ema"]))

        model_ema = copy.deepcopy(model)
    elif os.path.exists(cfg.train.checkpoint_init_dir) and cfg.train.is_restore:
        state_dict = torch.load(
            os.path.abspath(cfg.train.checkpoint_init_dir), map_location="cpu"
        )
        model.load_state_dict(strip_orig_mod(state_dict["model"]))
        model_ema = copy.deepcopy(model)
        model_ema.load_state_dict(state_dict["model_ema"])
        optimizer.load_state_dict(state_dict["optimizer"])
        step_start = state_dict["step"] + 1
    else:
        raise ValueError("No init model given.")

    vae = hydra.utils.instantiate(cfg.vae)
    vae = vae.to(device="cpu")
    if is_main:
        print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
        vae = vae.to(device=device)
        print(f"VAE number of parameters: {sum(p.numel() for p in vae.parameters())}")
        print(
            f"Gemma number of parameters: {sum(p.numel() for p in gemma.parameters())}"
        )

    # move to devices
    model = model.to(device=device)
    model = torch.compile(model)
    model_ema = model_ema.to(device=device)
    model = DDP(model, device_ids=[local_rank])

    for param in model_ema.parameters():
        param.requires_grad = False
    for param in vae.parameters():
        param.requires_grad = False
    for param in gemma.parameters():
        param.requires_grad = False
    model_ema.eval()
    gemma.eval()
    vae.eval()

    # --- Initializing 'main_grad' for fp8 -> fp32 fused kernels ---
    for param in model.parameters():
        if param.requires_grad:
            param.main_grad = torch.zeros_like(  # pyright:ignore
                param, dtype=torch.float32
            )  # pyright:ignore

    train(
        model,
        model_ema,
        gemma,
        tokenizer,
        optimizer,
        dataiter,
        vae,
        cfg,
        is_main,
        device,
        step_start,
    )

    dist.destroy_process_group()  # DDP cleanup


if __name__ == "__main__":
    main()

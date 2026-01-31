# PixArt-Alpha From Scratch (PyTorch)

Training-first, paper-driven implementation of a PixArt-α–style **latent rectified flow Transformer** (DiT family), built around a **five-stage** curriculum.

Earlier JAX/Equinox/Grain version: https://github.com/hachoj/PixelArt-Alpha-Equinox-Grain

## Results (samples)

Sample generations (see `figures/`):

<table>
  <tr>
    <td><img src="figures/pixart-2.png" alt="Sample output" width="240"/></td>
    <td><img src="figures/pixart-2 (1).png" alt="Sample output" width="240"/></td>
    <td><img src="figures/pixart-2 (2).png" alt="Sample output" width="240"/></td>
  </tr>
  <tr>
    <td><img src="figures/pixart-2 (3).png" alt="Sample output" width="240"/></td>
    <td><img src="figures/pixart-3.png" alt="Sample output" width="240"/></td>
    <td><img src="figures/pixart-3 (1).png" alt="Sample output" width="240"/></td>
  </tr>
  <tr>
    <td><img src="figures/pixart-4.png" alt="Sample output" width="240"/></td>
    <td><img src="figures/pixart-4 (1).png" alt="Sample output" width="240"/></td>
    <td><img src="figures/pixart-4 (2).png" alt="Sample output" width="240"/></td>
  </tr>
</table>

## What this repo is

- **Training code only** for a rectified-flow DiT in latent space (no inference app, no cluster scripts, no notebook experiments).
- A stage-by-stage curriculum inspired by PixArt-α, with separate `train_stage*.py` entrypoints and Hydra configs.
- **MXFP8 training** via NVIDIA Transformer Engine (TE), including **fused wgrad accumulation**.

## What is intentionally not in this repo

- **Model weights / checkpoints** (publish separately, e.g. Hugging Face or a download URL).
- **Datasets and derived artifacts** (shards/latents, logs, `wandb/`, `outputs/`, etc.).
- **Infrastructure / non-core code** (apps/UIs, scripts, notebooks, tests, one-off utilities).

## Repository layout

- `train_stage*.py` — training entrypoints per stage
- `configs/` — Hydra configs (data/model/train/vae/optim/wandb)
- `models/` — model components
- `data/data.py` — minimal dataloader code used by training
- `data/shard_caption_example.py` — **anonymized** example of a sharding/captioning/latents pipeline (for structure only)
- `figures/` — sample outputs for the README
- `bib.bib` — BibTeX references

## Running training

All `train_stage*.py` scripts are **DDP-first** and expect to be launched with `torchrun`.

Example (single node):

```bash
# Stage 1 (class-conditioned)
torchrun --standalone --nproc_per_node=8 train_stage1.py data=stage1 train=stage1 model=ccdit wandb=none

# Stage 2–5 (text-conditioned)
torchrun --standalone --nproc_per_node=8 train_stage2.py data=stage2 train=stage2 model=mmdit wandb=none
```

Notes:

- The default `configs/config.yaml` points at stage 5; override `data=... train=... model=... wandb=...` on the CLI as shown above.
- Data directories like `data/stage*/` are expected to exist locally (but are intentionally not tracked/published).

## Dependencies (no lockfile; system-specific builds)

This project depends on system-specific builds (notably Transformer Engine), so it does not ship a strict `requirements.txt`. The core Python packages used throughout training/modeling are:

- `torch` (PyTorch, incl. `torch.distributed` / DDP)
- `numpy`
- `hydra-core`, `omegaconf`
- `einops`, `jaxtyping`
- `transformers` (text encoders/tokenizers)
- `torchdiffeq` (ODE sampler used by the rectified-flow formulation)
- `transformer-engine` (NVIDIA TE, MXFP8 + fused wgrad accumulation)
- `wandb` (optional; set `wandb=none` to disable)

## References

BibTeX lives in `bib.bib`. Primary starting points:

- Chen et al., “PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis”, 2023 (arXiv:2310.00426).
- Esser et al., “Scaling Rectified Flow Transformers for High-Resolution Image Synthesis”, ICML 2024.
 
See `bib.bib` for the full list used during development.

## License

MIT. See `LICENSE`.

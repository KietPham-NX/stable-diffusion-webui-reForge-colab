# Colab launcher

Google Colab launcher for this reForge fork. Targets the model families
**MOSS (MOSSImage)**, **ANIMA**, **MiniMax H3 (MiniMaxH3Image / PAN2)** and **SDXL**.

## Usage

Open `Reforge_Colab.ipynb` in Colab on a GPU runtime and run the cells top to
bottom.

## What the cells do

1. **Config** — keys, Drive toggles and model URL lists, grouped per family.
   Standalone text encoders (MOSS / ANIMA / MiniMax H3) go in
   `TEXT_ENCODER_URLS` and land in `models/text_encoders/`.
2. **Install** — clones this repo and builds an isolated venv at `/content/venv`
   with the engine reForge pins (torch 2.15.0 + xformers 0.0.36 from the CUDA 13
   index) and the repo's pinned libraries, including gradio 6.33.0. Colab's
   preinstalled torch never leaks in. When the GPU driver cannot run CUDA 13
   wheels (driver < 580) or the GPU is pre-Turing, the engine is explicitly
   downgraded to torch 2.14.1 (cu126) and the UI launches with SDP attention
   instead of xformers. `setup.py` logs which engine was selected and why.
3. **Downloads** — Drive links and aria2 downloads into the right model folders.
4. **Extensions** — clones the extension list and fetches ADetailer / upscaler /
   ControlNet models.
5. **Optional** — ArcEnCiel save paths and functional UI defaults (off by
   default; the UI keeps reForge's default style).
6. **Launch** — runs `launch.py` from the venv with `--share` and flags that
   exist on this fork (no Forge-only flags such as `--cuda-stream`).

## MOSS on a T4 (16 GB)

`Mossquerade_v1.safetensors` is INT8 ConvRot (5.41 GB), text encoder and VAE not
merged. Pair it with `qwen3.5_9b_w4a8_gptq` (7.34 GB) and `flux2-vae` (both from
`Comfy-Org/MOSS-Image`). The bf16 text encoder (19.31 GB) does not fit a T4's
16 GB VRAM nor Colab's 12.7 GB standard RAM. The notebook's T4 memory profile
cell sets `dynamic_vram: Enabled`, `vram_headroom: 1.0` and
`sd_text_encoder_device: CPU` (option names from `modules/shared_options.py`),
so the text encoder runs from RAM and the diffusion model owns the VRAM.

## Notes

- Everything outside the venv (downloads, extensions, config files) is
  filesystem work, so it runs in the notebook kernel; only `launch.py` runs in
  the venv.
- To update the engine pin later, edit the `TARGET_*` constants in `setup.py`.

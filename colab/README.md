# Colab launcher

Google Colab launcher for this reForge fork. Targets the model families
**MOSS (MOSSImage)**, **ANIMA**, **MiniMax H3 (MiniMaxH3Image / PAN2)** and **SDXL**.

## Usage

Open `Reforge_Colab.ipynb` in Colab on a GPU runtime and run the cells top to
bottom.

## What the cells do

1. **Config**: keys (empty by default, fill at run time), per-category
   `SAVE_*_TO_DRIVE` toggles, `LOW_VRAM_PROFILE` and `EXTRA_LAUNCH_ARGS`
   (default `--share --enable-insecure-extension-access`).
2. **Setup**: clones/pulls this repo and runs on Colab's **system Python, no
   venv**. The preinstalled torch/CUDA is kept when it sees the GPU; it is only
   replaced (via `pick_engine()`) when missing or GPU-blind. Packages from
   `requirements_versions.txt` are synced with
   `uv pip install --system --break-system-packages` (pip fallback) under
   `colab/constraints.txt` plus a pin on the installed torch/torchvision, then
   `pip check` logs conflicts without blocking. A fingerprint
   (`python`, `torch`, `cuda`, `repo_head`) in `/tmp/reforge_system_env.json`
   skips the sync on unchanged reruns. Drive mounts only when a `SAVE_*` box is
   ticked.
3. **Extensions & Models**: idempotent extension clones, then every model group
   downloads through one pool, `DOWNLOAD_WORKERS` files at a time (aria2, 16
   connections per file; HF `/blob/` to `/resolve/`, Civitai resolved through
   its API with SHA256 check); existing files are skipped.
4. **Launch**: moves old `ui-config.json` / `styles.csv` to `_ui_backup/` once,
   applies the T4 profile, and runs `launch.py` with reForge's default UI (no
   theme/layout flags), `--skip-torch-cuda-test` when cell 2 already saw the
   GPU, and `PIP_CONSTRAINT` / `UV_CONSTRAINT` set so extension installers keep
   the synced versions.

## MOSS on a T4 (16 GB)

`Mossquerade_v1.safetensors` is INT8 ConvRot (5.41 GB), text encoder and VAE not
merged. Pair it with `qwen3.5_9b_w4a8_gptq` (7.34 GB) and `flux2-vae` (both from
`Comfy-Org/MOSS-Image`). The bf16 text encoder (19.31 GB) does not fit a T4's
16 GB VRAM nor Colab's 12.7 GB standard RAM. `LOW_VRAM_PROFILE` sets `dynamic_vram: Enabled`, `vram_headroom: 1.0` and
`sd_text_encoder_device: Default` (option names from `modules/shared_options.py`):
dynamic VRAM offloads what does not fit, while text encoding on Colab's CPU stalls
for minutes. In the UI pick `qwen3.5_9b_w4a8_gptq` as Text Encoder and `flux2-vae`
as SD VAE: Automatic only matches the bf16 text encoder's name.

## Notes

- To loosen or tighten what Colab updates may change, edit
  `colab/constraints.txt` (keep it in agreement with `requirements_versions.txt`).
- `build_engine(reinstall=True)` forces a resync.

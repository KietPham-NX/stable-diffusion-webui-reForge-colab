"""Colab environment builder for stable-diffusion-webui-reForge.

Run from a notebook cell (``%run`` this file or import it), then call
``build_engine()``. It creates an isolated venv at /content/venv and installs
the engine reForge pins (torch 2.15.x + xformers when the index has it) plus
the repo's pinned libraries (gradio 6.33.0 among them) there, instead of
fighting Colab's preinstalled torch.

Model families this build targets: MOSS (MOSSImage), ANIMA, MiniMax H3
(MiniMaxH3Image / PAN2) and SDXL. Their standalone text encoders go to
models/text_encoders, VAEs to models/VAE, checkpoints to
models/Stable-diffusion (see the notebook's config cell).

Functions here are called from the notebook; nothing runs on import.
"""

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.parse import unquote

# ---------------------------------------------------------------- constants
# The engine reForge's modules/launch_utils.py installs when left alone.
TARGET_TORCH = "2.15.0"
TARGET_TORCHVISION = "0.29.2"
TARGET_XFORMERS = "0.0.36"
TARGET_MSLK = "1.4.0"
# Last builds that run on pre-Turing GPUs (mirrors launch_utils' legacy path).
LEGACY_TORCH = "2.14.1"
LEGACY_TORCHVISION = "0.29.1"

PYTORCH_INDEX = "https://download.pytorch.org/whl/{tag}"

DEFAULT_WEBUI = "/content/stable-diffusion-webui-reForge"
DEFAULT_VENV = "/content/venv"


# ---------------------------------------------------------------- helpers
def _run(cmd, step, cwd=None, env=None):
    """Run a command as a list (or shell string), fail loudly on error."""
    print(f"\n=== {step} ===")
    if isinstance(cmd, str):
        result = subprocess.run(cmd, shell=True, cwd=cwd, env=env)
    else:
        result = subprocess.run(cmd, cwd=cwd, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"{step} failed (exit {result.returncode})")
    return result


def _venv_python(venv):
    venv = Path(venv)
    return venv / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")


def _nvidia_smi(query):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            text=True, timeout=30,
        )
        return out.strip().splitlines()[0].strip()
    except Exception:
        return ""


def gpu_info():
    """Return (compute_cap float, driver_version float), zeros when unknown."""
    try:
        compute_cap = max(float(v) for v in _nvidia_smi("compute_cap").split(","))
    except Exception:
        compute_cap = 0.0
    try:
        driver = float(_nvidia_smi("driver_version").split(",")[0])
    except Exception:
        driver = 0.0
    return compute_cap, driver


def _index_has(index_url, package, version):
    """True when the wheel index page lists package-version (cheap probe)."""
    url = f"{index_url.rstrip('/')}/{package}/"
    try:
        html = urllib.request.urlopen(url, timeout=20).read().decode("utf-8", "ignore")
    except Exception:
        return False
    return f"{package}-{version}" in html


def pick_engine():
    """Choose the torch index/commands for this GPU driver.

    Returns a dict with TORCH_INDEX_URL, TORCH_COMMAND, XFORMERS_PACKAGE
    (or None when xformers is unavailable) and notes for the log.
    """
    compute_cap, driver = gpu_info()
    print(f"GPU: compute capability {compute_cap}, driver {driver}")

    def downgrade(reason):
        """torch 2.14.1 (cu126): the engine reForge itself uses for GPUs/drivers
        that cannot run the pinned torch 2.15.0, whose wheels only exist on the
        CUDA 13 index (verified on download.pytorch.org)."""
        index = PYTORCH_INDEX.format(tag="cu126")
        print(f"Downgrading engine to torch {LEGACY_TORCH} (cu126): {reason}")
        return {
            "TORCH_INDEX_URL": index,
            "TORCH_COMMAND": f"pip install torch=={LEGACY_TORCH} torchvision=={LEGACY_TORCHVISION} --extra-index-url {index}",
            "XFORMERS_PACKAGE": None,
            "torch": LEGACY_TORCH,
            "note": f"torch {LEGACY_TORCH} downgraded (cu126): {reason}",
        }

    if compute_cap and compute_cap < 7.5:
        return downgrade("pre-Turing GPU has no CUDA 13 kernels")

    if driver and driver < 580.0:
        return downgrade(f"driver {driver} cannot run CUDA 13 wheels")

    index = PYTORCH_INDEX.format(tag="cu134")
    if _index_has(index, "torch", TARGET_TORCH):
        command = f"pip install torch=={TARGET_TORCH} torchvision=={TARGET_TORCHVISION} --extra-index-url {index}"
        xformers = None
        if _index_has(index, "xformers", TARGET_XFORMERS) and _index_has(index, "mslk", TARGET_MSLK):
            xformers = f"--index-url {index} xformers=={TARGET_XFORMERS} mslk=={TARGET_MSLK}"
        print(f"Engine: torch {TARGET_TORCH} (cu134)"
              + (f" + xformers {TARGET_XFORMERS}" if xformers else " (no xformers wheel: SDP attention at launch)"))
        return {
            "TORCH_INDEX_URL": index,
            "TORCH_COMMAND": command,
            "XFORMERS_PACKAGE": xformers,
            "torch": TARGET_TORCH,
            "note": f"torch {TARGET_TORCH} (cu134)",
        }

    # Nothing usable on the pytorch indexes: plain PyPI as the last resort.
    print(f"WARNING: torch {TARGET_TORCH} not found on the usable pytorch indexes, using PyPI")
    return {
        "TORCH_INDEX_URL": "",
        "TORCH_COMMAND": f"pip install torch=={TARGET_TORCH} torchvision=={TARGET_TORCHVISION}",
        "XFORMERS_PACKAGE": None,
        "torch": TARGET_TORCH,
        "note": f"torch {TARGET_TORCH} (PyPI)",
    }


def create_venv(venv=DEFAULT_VENV, webui=DEFAULT_WEBUI):
    """Create the isolated venv (no system site packages: Colab's torch can't leak in)."""
    venv = Path(venv)
    python = _venv_python(venv)
    if python.exists():
        print(f"venv exists: {venv}")
        return python
    _run([sys.executable, "-m", "venv", str(venv)], f"Creating venv at {venv}")
    # Always keep pip fresh enough for the pinned wheels.
    _run([str(python), "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools>=77.0.3,<81"],
         "Upgrading pip/setuptools in venv")
    return python


def install_engine(python, engine, webui=DEFAULT_WEBUI, reinstall=False):
    """Install the chosen engine, then the repo's pinned libraries, into the venv."""
    python = str(python)
    webui = Path(webui)
    reqs = webui / "requirements_versions.txt"
    marker = Path(python).parent.parent / "engine.json"

    if marker.exists() and not reinstall:
        print(f"Engine already installed ({marker.read_text().strip()}), skipping. Set reinstall=True to redo.")
        return json.loads(marker.read_text())

    env = os.environ.copy()
    env.update({k: v for k, v in engine.items() if v and (k.startswith("TORCH") or k.startswith("XFORMERS"))})

    _run([python, "-m"] + engine["TORCH_COMMAND"].split(), "Installing pinned torch engine", env=env)
    _run([python, "-m", "pip", "install", "-r", str(reqs)], "Installing reForge pinned libraries (gradio 6.33.0 etc.)", env=env)
    if engine.get("XFORMERS_PACKAGE"):
        try:
            _run([python, "-m", "pip", "install"] + engine["XFORMERS_PACKAGE"].split(), "Installing xformers", env=env)
        except RuntimeError:
            print("xformers install failed: falling back to SDP attention at launch")
            engine["XFORMERS_PACKAGE"] = None

    marker.write_text(json.dumps(engine, indent=2))
    return engine


def verify(python):
    """Print what the venv actually runs. The versions that matter are here."""
    code = (
        "import torch, torchvision, gradio, json;"
        "info = {'torch': torch.__version__, 'torchvision': torchvision.__version__,"
        " 'gradio': gradio.__version__, 'cuda': torch.version.cuda,"
        " 'cuda_available': torch.cuda.is_available(),"
        " 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None};"
        "import importlib.metadata as m;"
        "info['xformers'] = (m.version('xformers') if __import__('importlib.util').util.find_spec('xformers') else None);"
        "print('VERIFY ' + json.dumps(info))"
    )
    out = subprocess.check_output([str(python), "-c", code], text=True)
    line = [l for l in out.splitlines() if l.startswith("VERIFY ")][0]
    info = json.loads(line[len("VERIFY "):])
    print("\n--- venv engine ---")
    for key, value in info.items():
        print(f"  {key}: {value}")
    if not info["cuda_available"]:
        print("WARNING: torch cannot see a GPU. Pick a GPU runtime before launching.")
    if info["gradio"] != "6.33.0":
        print(f"WARNING: gradio {info['gradio']} != reForge's pinned 6.33.0")
    return info


def build_engine(webui=DEFAULT_WEBUI, venv=DEFAULT_VENV, reinstall=False):
    """One call the notebook makes: venv + engine + verification."""
    engine = pick_engine()
    python = create_venv(venv=venv, webui=webui)
    engine = install_engine(python, engine, webui=webui, reinstall=reinstall)
    engine["python"] = str(python)
    engine["verify"] = verify(python)
    return engine


def launch_env(engine):
    """Environment for the launch cell: engine pins plus reForge's own knobs."""
    env = os.environ.copy()
    env["REQS_FILE"] = "requirements_versions.txt"
    env["WEBUI_LAUNCH_LIVE_OUTPUT"] = "1"
    for key in ("TORCH_INDEX_URL", "TORCH_COMMAND", "XFORMERS_PACKAGE"):
        if engine.get(key):
            env[key] = engine[key]
    return env


def launch_args(engine):
    """Launch flags that exist on reForge HEAD (no --cuda-stream: that is Forge-only)."""
    args = ["--share", "--enable-insecure-extension-access", "--disable-console-progressbars"]
    args.append("--xformers" if engine.get("XFORMERS_PACKAGE") else "--opt-sdp-attention")
    return args


# ---------------------------------------------------------------- repo / downloads
def clone_repo(url, path):
    """Clone the repo unless the path already exists (idempotent notebook cell)."""
    path = Path(path)
    if path.exists():
        print(f"repo already cloned: {path}")
        return path
    _run(["git", "clone", "--depth", "1", url, str(path)], f"Cloning {url}")
    return path


def clone_extension(url, extensions_dir):
    name = url.rstrip("/").split("/")[-1]
    target = Path(extensions_dir) / name
    if target.exists():
        print(f"extension exists: {name}")
        return target
    _run(["git", "clone", "--depth", "1", url, str(target)], f"Cloning extension {name}")
    return target


def ensure_aria2():
    if not shutil.which("aria2c"):
        _run("apt-get -y install -qq aria2", "Installing aria2")


def _resolve_url(url, civitai_key=""):
    """Normalize a model URL: HF /blob/ links, Civitai model-page links and keys."""
    if "modelVersionId=" in url and "/api/download/" not in url:
        version = url.split("modelVersionId=")[-1].split("&")[0]
        host = "/".join(url.split("/")[:3])
        url = f"{host}/api/download/models/{version}"
    url = url.replace("/blob/", "/resolve/")
    if "civitai" in url:
        url = f"{url}{'&' if '?' in url else '?'}token={civitai_key}"
    return url


def _head_filename(url, hf_token=""):
    """Ask the server which file this URL serves (Civitai content-disposition)."""
    headers = {"Authorization": f"Bearer {hf_token}"} if "huggingface.co" in url and hf_token else {}
    try:
        request = urllib.request.Request(url, headers=headers, method="HEAD")
        response = urllib.request.urlopen(request, timeout=30)
        disposition = response.headers.get("Content-Disposition", "")
        if "filename=" in disposition:
            name = disposition.split("filename=")[-1].strip(' ";')
            return unquote(name) or None
    except Exception:
        pass
    return None


def download(url, dest_dir, filename=None, civitai_key="", hf_token=""):
    """aria2c one file. Handles HF /blob/ links, Civitai links, HF tokens and Civitai keys."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = _resolve_url(url, civitai_key)

    filename = filename or unquote(url.split("/")[-1].split("?")[0])
    if not filename.endswith((".safetensors", ".ckpt", ".pt", ".pth", ".onnx", ".bin", ".sft", ".gguf")):
        filename = _head_filename(url, hf_token) or filename
    if filename.isdigit() or not Path(filename).suffix:
        filename = f"model_{filename}.safetensors"
    target = dest_dir / filename
    if target.exists():
        print(f"skip (exists): {filename}")
        return target

    headers = []
    if "huggingface.co" in url and hf_token:
        headers = [f"--header=Authorization: Bearer {hf_token}"]
    print(f"downloading: {filename}")
    _run(["aria2c", "--console-log-level=error", "-c", "-x", "16", "-s", "16", "-k", "1M",
          url, *headers, "-d", str(dest_dir), "-o", filename],
         f"aria2c {filename}")
    return target


def download_all(links, dest_dir, label, civitai_key="", hf_token=""):
    if not links:
        return
    print(f"\n--- {label} ({len(links)}) ---")
    for url in links:
        try:
            download(url, dest_dir, civitai_key=civitai_key, hf_token=hf_token)
        except RuntimeError as err:
            print(f"FAILED: {url} ({err})")


def link_dir(target, link):
    """Symlink link -> target, replacing anything already at link."""
    target, link = Path(target), Path(link)
    target.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.symlink_to(target, target_is_directory=True)
    print(f"linked: {link} -> {target}")


def category_dir(webui, drive_base, rel, to_drive):
    """Category destination: Drive or local, created, and visible to the UI.

    With to_drive the local webui path is symlinked to the Drive folder, so the
    files live on Drive but the UI still finds them.
    """
    local = Path(webui) / rel
    if not to_drive:
        local.mkdir(parents=True, exist_ok=True)
        return local
    drive = Path(drive_base) / rel
    drive.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
    link_dir(drive, local)
    return local


def register_magics(civitai_key="", hf_token=""):
    """Register the %download line magic (segsmaker-style: %cd $DIR, then %download URL)."""
    from IPython import get_ipython

    ip = get_ipython()
    if ip is None:
        raise RuntimeError("register_magics must run inside IPython/Colab")

    def download_magic(line):
        url = line.split(" #")[0].strip()
        if not url or url.startswith("#"):
            return
        try:
            download(url, os.getcwd(), civitai_key=civitai_key, hf_token=hf_token)
        except RuntimeError as err:
            print(f"FAILED: {url} ({err})")

    ip.register_magic_function(download_magic, magic_kind="line", magic_name="download")
    print("%download registered: %cd into a model folder, then %download <url>")

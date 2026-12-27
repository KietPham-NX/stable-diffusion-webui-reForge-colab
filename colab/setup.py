"""Colab environment builder for stable-diffusion-webui-reForge.

Run from a notebook cell (``%run`` this file or import it), then call
``build_engine()``. It runs on Colab's system Python (no venv): the
preinstalled torch/CUDA is kept when it can see the GPU, and only the missing
or mismatched packages from requirements_versions.txt are synced, under
colab/constraints.txt plus a pin on the installed torch. A fingerprint of
(python, torch, cuda, repo_head) skips the sync on unchanged reruns.

Model families this build targets: MOSS (MOSSImage), ANIMA, MiniMax H3
(MiniMaxH3Image / PAN2) and SDXL. Their standalone text encoders go to
models/text_encoders, VAEs to models/VAE, checkpoints to
models/Stable-diffusion (see the notebook's config cell).

Functions here are called from the notebook; nothing runs on import.
"""

import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlparse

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
ENV_MARKER = "/tmp/reforge_system_env.json"
RUNTIME_CONSTRAINTS = "/tmp/reforge_constraints.txt"
DEFAULT_LAUNCH_ARGS = "--share --enable-insecure-extension-access"
# Preinstalled on Colab, need protobuf>=5 and break if an older sync left protobuf 3.20:
# pytorch_lightning imports wandb and only catches ModuleNotFoundError.
COLAB_CONFLICTS = ("wandb",)
LOW_VRAM_SETTINGS = {
    "dynamic_vram": "Enabled",
    "vram_headroom": 1.0,
    # CPU text encoding of a 9B TE on Colab's 2 vCPUs stalls for minutes
    "sd_text_encoder_device": "Default",
    "sd_vae_dtype": "Automatic",
    "sd_unet_device": "Default",
}


# ---------------------------------------------------------------- helpers
def _run(cmd, step, cwd=None, env=None):
    """Run a command streaming its output live; fail loudly WITH the output tail."""
    print(f"\n=== {step} ===", flush=True)
    proc = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    tail = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail = (tail + [line])[-40:]
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{step} failed (exit {proc.returncode})\n{''.join(tail)[-2000:]}")
    return proc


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


def probe(python=sys.executable):
    """What the system Python runs now: python/torch/cuda versions, GPU and xformers."""
    code = (
        "import json, platform, importlib.util as u, importlib.metadata as m\n"
        "info = {'python': platform.python_version(), 'torch': None, 'torchvision': None,"
        " 'cuda': None, 'cuda_available': False, 'gpu': None,"
        " 'xformers': m.version('xformers') if u.find_spec('xformers') else None,"
        " 'gradio': m.version('gradio') if u.find_spec('gradio') else None}\n"
        "try:\n"
        "    import torch\n"
        "    info.update(torch=torch.__version__, cuda=torch.version.cuda,"
        " cuda_available=torch.cuda.is_available())\n"
        "    info['gpu'] = torch.cuda.get_device_name(0) if info['cuda_available'] else None\n"
        "    info['torchvision'] = m.version('torchvision') if u.find_spec('torchvision') else None\n"
        "except Exception:\n"
        "    pass\n"
        "print('PROBE ' + json.dumps(info))\n"
    )
    out = subprocess.check_output([str(python), "-c", code], text=True)
    line = [l for l in out.splitlines() if l.startswith("PROBE ")][-1]
    return json.loads(line[len("PROBE "):])


def repo_head(webui):
    try:
        return subprocess.check_output(["git", "-C", str(webui), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return ""


def fingerprint(info, head):
    return {"python": info["python"], "torch": info["torch"], "cuda": info["cuda"], "repo_head": head}


def needs_sync(fp, marker=None):
    """True unless the marker holds this exact fingerprint."""
    try:
        return json.loads(Path(marker or ENV_MARKER).read_text()) != fp
    except (OSError, ValueError):
        return True


def write_constraints(webui, info, out=None):
    """colab/constraints.txt plus pins on the torch/torchvision already installed,
    so neither the sync nor an extension's install.py can replace them."""
    lines = [Path(webui, "colab", "constraints.txt").read_text(encoding="utf-8").rstrip()]
    for pkg in ("torch", "torchvision"):
        if info.get(pkg):
            lines.append(f"{pkg}=={info[pkg]}")
    out = str(out or RUNTIME_CONSTRAINTS)
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _constraint_env(constraints):
    env = os.environ.copy()
    env["PIP_CONSTRAINT"] = constraints
    env["UV_CONSTRAINT"] = constraints
    return env


def sync_packages(webui, constraints, python=sys.executable):
    """Install only what requirements_versions.txt lacks or pins differently."""
    reqs = str(Path(webui) / "requirements_versions.txt")
    env = _constraint_env(constraints)
    uv = shutil.which("uv")
    if uv:
        try:
            _run([uv, "pip", "install", "--system", "--break-system-packages", "-c", constraints, "-r", reqs],
                 "Syncing reForge requirements (uv, system)", env=env)
            return
        except RuntimeError as err:
            print(f"uv sync failed, falling back to pip: {str(err).splitlines()[0]}")
    _run([str(python), "-m", "pip", "install", "-c", constraints, "-r", reqs],
         "Syncing reForge requirements (pip, system)", env=env)


def remove_conflicts(python=sys.executable):
    present = [name for name in COLAB_CONFLICTS if importlib.util.find_spec(name)]
    if present:
        _run([str(python), "-m", "pip", "uninstall", "-y", *present],
             f"Removing packages that break reForge imports: {' '.join(present)}")


def pip_check(python=sys.executable):
    """Log dependency conflicts; never blocks launch (extensions often pin loosely)."""
    result = subprocess.run([str(python), "-m", "pip", "check"], capture_output=True, text=True)
    out = ((result.stdout or "") + (result.stderr or "")).strip()
    if result.returncode:
        print("WARNING pip check reported conflicts (launch continues):\n" + "\n".join(out.splitlines()[-20:]))
    else:
        print("pip check: OK")


def build_engine(webui=DEFAULT_WEBUI, reinstall=False):
    """One call the notebook makes: system torch check, fingerprinted sync, verify."""
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PIP_PROGRESS_BAR"] = "on"
    os.environ.setdefault("UV_HTTP_TIMEOUT", "180")
    python = sys.executable

    info = probe(python)
    gpu_present = gpu_info()[0] > 0
    note = f"system torch {info['torch']} (cuda {info['cuda']})"
    if not info["torch"] or (gpu_present and not info["cuda_available"]):
        # Only replace torch when it is missing or cannot see the GPU.
        engine = pick_engine()
        _run([python, "-m"] + engine["TORCH_COMMAND"].split(), "Installing torch engine (system torch unusable)")
        info = probe(python)
        note = engine["note"]
    elif not gpu_present:
        print("WARNING: no NVIDIA GPU detected. Pick a GPU runtime before launching.")

    constraints = write_constraints(webui, info)
    fp = fingerprint(info, repo_head(webui))
    if reinstall or needs_sync(fp):
        sync_packages(webui, constraints, python)
        remove_conflicts(python)
        pip_check(python)
        Path(ENV_MARKER).write_text(json.dumps(fp, indent=2))
    else:
        print(f"Environment unchanged ({fp}), skipping package sync. Set reinstall=True to redo.")

    info = probe(python)
    print("\n--- system engine ---")
    for key, value in info.items():
        print(f"  {key}: {value}")
    if info["gradio"] != "6.33.0":
        print(f"WARNING: gradio {info['gradio']} != reForge's pinned 6.33.0")
    return {"python": python, "note": note, "constraints": constraints, "verify": info}


def launch_env(engine):
    """Environment for the launch cell: reForge's knobs plus the constraints,
    so launch_utils and extension installers keep the synced versions."""
    env = _constraint_env(engine["constraints"])
    env["REQS_FILE"] = "requirements_versions.txt"
    env["WEBUI_LAUNCH_LIVE_OUTPUT"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def launch_args(engine, extra=DEFAULT_LAUNCH_ARGS):
    """Engine flags only (no theme/layout flags); extra is the user's EXTRA_LAUNCH_ARGS.
    No --cuda-stream: that is Forge-only."""
    args = ["--disable-console-progressbars"]
    args.append("--xformers" if engine["verify"].get("xformers") else "--opt-sdp-attention")
    if engine["verify"].get("cuda_available"):
        # build_engine's probe already ran torch on the GPU; launch.py would redo it in a new process
        args.append("--skip-torch-cuda-test")
    for arg in shlex.split(extra or ""):
        if arg not in args:
            args.append(arg)
    return args


def backup_ui_files(webui):
    """Move ui-config.json / styles.csv to _ui_backup/ once, so a newer reForge
    starts from its own default UI schema instead of a stale saved layout."""
    backup = Path(webui) / "_ui_backup"
    backup.mkdir(exist_ok=True)
    for name in ("ui-config.json", "styles.csv"):
        src, dst = Path(webui) / name, backup / name
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
            print(f"backed up {name} -> {dst}")


def apply_low_vram_profile(webui):
    """T4 profile: dynamic VRAM offload, text encoder on the GPU.
    Option names match modules/shared_options.py."""
    path = Path(webui) / "config.json"
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    cfg.update(LOW_VRAM_SETTINGS)
    path.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    print("T4 memory profile applied:", LOW_VRAM_SETTINGS)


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
    name = url.rstrip("/").split("/")[-1].removesuffix(".git")
    target = Path(extensions_dir) / name
    if target.exists():
        print(f"extension exists: {name}")
        return target
    _run(["git", "clone", "--depth", "1", url, str(target)], f"Cloning extension {name}")
    return target


def ensure_aria2():
    if not shutil.which("aria2c"):
        _run("apt-get -y install -qq aria2", "Installing aria2")


CIVITAI_DOMAINS = ("civitai.com", "civitai.red")
CIVITAI_UA = "CivitaiLink:Automatic1111"


def _hosts(url):
    return (
        next((d for d in CIVITAI_DOMAINS if d in url), None),
        "huggingface.co" in url,
    )


def _get_json(url, headers=None):
    try:
        request = urllib.request.Request(url, headers={"User-Agent": CIVITAI_UA, **(headers or {})})
        return json.loads(urllib.request.urlopen(request, timeout=20).read().decode("utf-8"))
    except Exception:
        return None


class CivitaiInfo:
    """Resolve a Civitai URL through its API: real filename, direct link, SHA256,
    preview image and trigger words (segsmaker-style metadata)."""

    def __init__(self, data, version, f):
        self.data, self.version, self.f = data, version, f

    @classmethod
    def from_url(cls, url, civitai_key=""):
        civitai, _ = _hosts(url)
        if not civitai:
            return None
        # restricted models answer "not found" to anonymous metadata requests
        auth = {"Authorization": f"Bearer {civitai_key}"} if civitai_key else None
        url = re.sub(r"([?&])token=[^&]+", "", url)
        query = parse_qs(urlparse(url).query)
        version_id = query.get("modelVersionId", [None])[0]
        m = re.search(r"/api/download/models/(\d+)", url)
        if m:
            version_id = m.group(1)
        if version_id:
            data = _get_json(f"https://{civitai}/api/v1/model-versions/{version_id}", auth)
            if not data:
                return None
            version = data
        else:
            m = re.search(r"/models/(\d+)", url)
            if not m:
                return None
            data = _get_json(f"https://{civitai}/api/v1/models/{m.group(1)}", auth)
            if not data:
                return None
            version = (data.get("modelVersions") or [{}])[0]
        files = version.get("files") or []
        wanted = query.get("fileId", [None])[0]
        f = None
        if wanted:
            f = next((x for x in files if str(x.get("id")) == wanted), None)
        if f is None:
            f = next((x for x in files if x.get("downloadUrl") and x["downloadUrl"].split("?")[0] == url.split("?")[0]), None)
        if f is None:
            f = next((x for x in files if x.get("downloadUrl")), None)
        return cls(data, version, f) if f else None

    @property
    def filename(self):
        return (self.f or {}).get("name") or self.version.get("name")

    @property
    def sha256(self):
        return ((self.f or {}).get("hashes") or {}).get("SHA256")

    @property
    def download_url(self):
        return (self.f or {}).get("downloadUrl")

    @property
    def preview_url(self):
        for img in self.version.get("images") or []:
            u = img.get("url", "")
            if u and not u.lower().endswith((".mp4", ".gif")):
                return u
        return None

    @property
    def activation_text(self):
        return ", ".join(self.version.get("trainedWords") or [])

    @property
    def early_access(self):
        return self.version.get("availability") == "EarlyAccess" or bool(self.version.get("earlyAccessEndsAt"))

    def extras(self, folder, filename):
        """Write <stem>.json (trigger words / ids / hash) and <stem>.preview.png."""
        try:
            stem = Path(filename).stem
            info = Path(folder) / f"{stem}.json"
            if not info.exists():
                info.write_text(json.dumps({
                    "activation text": self.activation_text,
                    "sd version": self.version.get("baseModel", ""),
                    "modelId": self.data.get("id") or self.version.get("modelId"),
                    "modelVersionId": self.version.get("id"),
                    "sha256": self.sha256,
                }, indent=4))
            preview = self.preview_url
            png = Path(folder) / f"{stem}.preview.png"
            if preview and not png.exists():
                request = urllib.request.Request(preview, headers={"User-Agent": CIVITAI_UA})
                blob = urllib.request.urlopen(request, timeout=30).read()
                from PIL import Image
                image = Image.open(io.BytesIO(blob))
                w, h = image.size
                size = 512
                image = image.resize((size, int(h * size / w)) if w > h else (int(w * size / h), size), Image.LANCZOS)
                image.save(png, format="PNG")
        except Exception as err:
            print(f"  (extras skipped: {err})")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _civitai_signed_url(url, civitai_key):
    """Ask Civitai for the signed CDN link without following it: urllib and
    aria2 both forward the bearer token on redirect, and S3 answers 400 to a
    presigned URL that also carries an Authorization header."""
    request = urllib.request.Request(url, headers={"User-Agent": CIVITAI_UA,
                                                   "Authorization": f"Bearer {civitai_key}"})
    try:
        urllib.request.build_opener(_NoRedirect).open(request, timeout=30).close()
    except urllib.error.HTTPError as err:
        location = err.headers.get("Location")
        if 300 <= err.code < 400 and location:
            return urljoin(url, location)
        raise
    return url


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _aria2(url, target, headers, retries=1):
    cmd = ["aria2c", "--allow-overwrite=true", "--console-log-level=error", "--stderr=true",
           "-c", "-x16", "-s16", "-k1M",
           *[f"--header={h}" for h in headers],
           "-d", str(target.parent), "-o", target.name, url]
    for attempt in range(retries):
        result = subprocess.run(cmd, capture_output=True, text=True)
        out = (result.stderr or "") + (result.stdout or "")
        if result.returncode == 0:
            return True
        # HF xet bridge transient 403s clear after a short wait
        if "xet-bridge" in out and "status=403" in out and attempt + 1 < retries:
            print(f"  retrying {target.name} [{attempt + 1}/{retries}]")
            time.sleep(1)
            continue
        print(f"  aria2 failed for {target.name}:\n{out[-800:]}")
        return False
    return False


def download(url, dest_dir, filename=None, civitai_key="", hf_token=""):
    """Download one file the segsmaker way.

    Handles Civitai model pages / version links / api links (resolved through the
    Civitai API: true filename, SHA256 check, preview + trigger-word sidecars),
    HF /blob/ links and tokens, and generic URLs. Honors ``url [name]`` and
    ``url [path] [name]`` by way of the %download magic.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # local .txt list -> download every line
    if url.endswith(".txt") and Path(url).expanduser().is_file():
        for line in Path(url).expanduser().read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                download(line, dest_dir, civitai_key=civitai_key, hf_token=hf_token)
        return

    info = CivitaiInfo.from_url(url, civitai_key)
    civitai_host, _ = _hosts(url)
    if civitai_host and not info:
        raise RuntimeError("Civitai API could not resolve this link (deleted version?)")
    if info and info.early_access:
        print(f"  {url}\n  -> the model is in early access, not downloadable yet")
        return

    headers = []
    sha = None
    if info:
        sha = info.sha256
        filename = filename or info.filename
        url = info.download_url or url
        if civitai_key:
            try:
                url = _civitai_signed_url(url, civitai_key)
            except Exception as err:
                print(f"  Civitai link resolve failed ({err}); trying without the key")
        headers.append(f"User-Agent: {CIVITAI_UA}")
    else:
        headers.append("User-Agent: Mozilla/5.0")
        if "huggingface.co" in url:
            url = url.replace("/blob/", "/resolve/")
            if hf_token:
                headers.append(f"Authorization: Bearer {hf_token}")
        filename = filename or unquote(urlparse(url).path.rsplit("/", 1)[-1])

    if not filename or not Path(filename).suffix:
        filename = filename or f"model_{hashlib.sha1(url.encode()).hexdigest()[:10]}.safetensors"
    target = dest_dir / filename
    if target.exists():
        print(f"skip (exists): {filename}")
        return target

    print(f"downloading: {filename}")
    ok = _aria2(url, target, headers, retries=20 if "huggingface.co" in url else 1)
    if not ok:
        raise RuntimeError(f"aria2 failed for {url}")

    if sha:
        actual = _sha256(target)
        if actual.lower() != sha.lower():
            raise RuntimeError(f"SHA256 mismatch for {filename}: got {actual}, expected {sha}")
        print(f"  sha256 OK: {filename}")
    if info:
        info.extras(dest_dir, filename)
    return target


def download_all(links, dest_dir, label, civitai_key="", hf_token=""):
    if not links:
        return
    print(f"\n--- {label} ({len(links)}) ---")
    group_start = time.monotonic()
    for url in links:
        start = time.monotonic()
        try:
            download(url, dest_dir, civitai_key=civitai_key, hf_token=hf_token)
        except RuntimeError as err:
            print(f"FAILED: {url} ({err})")
        print(f"  [{time.monotonic() - start:.1f}s] {url}")
    print(f"--- {label}: {time.monotonic() - group_start:.1f}s ---")


def download_groups(groups, civitai_key="", hf_token="", workers=4):
    """Download every (label, dest_dir, links) group through one pool, ``workers``
    files at a time. Returns the links that failed."""
    jobs = [(label, dest, url) for label, dest, links in groups for url in links]
    print(f"\n--- {len(jobs)} downloads, {workers} at a time ---", flush=True)

    def fetch(job):
        label, dest, url = job
        start = time.monotonic()
        failed = None
        try:
            download(url, dest, civitai_key=civitai_key, hf_token=hf_token)
        except RuntimeError as err:
            print(f"FAILED [{label}]: {url} ({err})", flush=True)
            failed = url
        print(f"  [{time.monotonic() - start:.1f}s] {label}: {url}", flush=True)
        return failed

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        failed = [url for url in pool.map(fetch, jobs) if url]
    print(f"--- all downloads: {time.monotonic() - start:.1f}s, {len(failed)} failed ---", flush=True)
    return failed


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
        line = line.split("#", 1)[0].strip()
        if not line:
            return
        parts = line.split()
        url, dest, name = parts[0], os.getcwd(), None
        is_path = lambda s: "/" in s or s.startswith("~")

        if len(parts) == 2:
            if is_path(parts[1]):
                dest = parts[1]
            else:
                name = parts[1]
        elif len(parts) >= 3:
            a, b = parts[1], parts[2]
            if is_path(b) and not is_path(a):
                dest, name = b, a
            elif is_path(a) and not is_path(b):
                dest, name = a, b
            elif not Path(b).suffix and Path(a).suffix:
                dest, name = b, a
            else:
                dest, name = a, b

        try:
            download(url, dest, filename=name, civitai_key=civitai_key, hf_token=hf_token)
        except RuntimeError as err:
            print(f"FAILED: {url} ({err})")

    ip.register_magic_function(download_magic, magic_kind="line", magic_name="download")
    print("%download registered: %cd into a model folder, then %download <url>")

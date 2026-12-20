import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("colab_setup", ROOT / "colab" / "setup.py")
setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(setup)

INFO = {"python": "3.12.12", "torch": "2.9.0+cu126", "torchvision": "0.24.0+cu126", "cuda": "12.6",
        "cuda_available": True, "gpu": "Tesla T4", "xformers": None, "gradio": "6.33.0"}


def test_constraints_agree_with_requirements():
    reqs = set((ROOT / "requirements_versions.txt").read_text(encoding="utf-8").splitlines())
    reqs = {line.split("#")[0].strip() for line in reqs}
    for line in (ROOT / "colab" / "constraints.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            assert line in reqs, line


def test_write_constraints_pins_installed_torch(tmp_path):
    out = setup.write_constraints(ROOT, INFO, out=tmp_path / "c.txt")
    text = Path(out).read_text(encoding="utf-8")
    assert "gradio==6.33.0" in text
    assert "torch==2.9.0+cu126" in text and "torchvision==0.24.0+cu126" in text


def test_needs_sync_tracks_fingerprint(tmp_path):
    marker = tmp_path / "m.json"
    fp = setup.fingerprint(INFO, "abc")
    assert setup.needs_sync(fp, marker)
    marker.write_text(json.dumps(fp))
    assert not setup.needs_sync(fp, marker)
    assert setup.needs_sync(setup.fingerprint(INFO, "def"), marker)


def test_build_engine_skips_sync_when_unchanged(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(setup, "ENV_MARKER", str(tmp_path / "m.json"))
    monkeypatch.setattr(setup, "RUNTIME_CONSTRAINTS", str(tmp_path / "c.txt"))
    monkeypatch.setattr(setup, "probe", lambda python=None: dict(INFO))
    monkeypatch.setattr(setup, "gpu_info", lambda: (7.5, 580.0))
    monkeypatch.setattr(setup, "repo_head", lambda webui: "abc")
    monkeypatch.setattr(setup, "sync_packages", lambda *a, **k: synced.append(1))
    monkeypatch.setattr(setup, "pip_check", lambda *a, **k: None)
    monkeypatch.setattr(setup, "pick_engine", lambda: pytest.fail("system torch must be kept"))

    engine = setup.build_engine(webui=ROOT)
    setup.build_engine(webui=ROOT)
    assert synced == [1]
    assert engine["note"].startswith("system torch")


def test_launch_args_and_env_have_no_theme():
    engine = {"constraints": "/tmp/c.txt", "verify": {"xformers": None}}
    args = setup.launch_args(engine, "--share --share --theme dark")
    assert args == ["--disable-console-progressbars", "--opt-sdp-attention", "--share", "--theme", "dark"]
    assert "--share" in setup.launch_args(engine)
    assert "--theme" not in setup.launch_args(engine)
    assert "--xformers" in setup.launch_args({"verify": {"xformers": "0.0.36"}}, "")
    assert "--skip-torch-cuda-test" in setup.launch_args({"verify": {"cuda_available": True}}, "")
    env = setup.launch_env(engine)
    assert env["PIP_CONSTRAINT"] == env["UV_CONSTRAINT"] == "/tmp/c.txt"


def test_backup_ui_files_once(tmp_path):
    (tmp_path / "ui-config.json").write_text("old")
    setup.backup_ui_files(tmp_path)
    assert (tmp_path / "_ui_backup" / "ui-config.json").read_text() == "old"
    (tmp_path / "ui-config.json").write_text("new")
    setup.backup_ui_files(tmp_path)
    assert (tmp_path / "_ui_backup" / "ui-config.json").read_text() == "old"
    assert (tmp_path / "ui-config.json").exists()


def test_low_vram_profile_merges(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"keep": 1, "vram_headroom": 3}))
    setup.apply_low_vram_profile(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["keep"] == 1 and cfg["vram_headroom"] == 1.0 and cfg["sd_text_encoder_device"] == "Default"


def test_remove_conflicts_uninstalls_only_present(monkeypatch):
    calls = []
    monkeypatch.setattr(setup, "COLAB_CONFLICTS", ("json", "surely_missing_pkg_xyz"))
    monkeypatch.setattr(setup, "_run", lambda cmd, step, **k: calls.append(cmd))
    setup.remove_conflicts("py")
    assert calls == [["py", "-m", "pip", "uninstall", "-y", "json"]]


def test_civitai_metadata_sends_key(monkeypatch):
    seen = []
    monkeypatch.setattr(setup, "_get_json", lambda url, headers=None: seen.append(headers))
    setup.CivitaiInfo.from_url("https://civitai.com/api/download/models/1", civitai_key="k")
    setup.CivitaiInfo.from_url("https://civitai.com/api/download/models/1")
    assert seen == [{"Authorization": "Bearer k"}, None]


def test_civitai_signed_url_stops_at_redirect():
    import http.server
    import threading

    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(307 if self.headers.get("Authorization") == "Bearer k" else 401)
            self.send_header("Location", "/signed?X-Amz-Signature=1")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        assert setup._civitai_signed_url(f"{base}/api/download/models/1", "k") == f"{base}/signed?X-Amz-Signature=1"
        with pytest.raises(setup.urllib.error.HTTPError):
            setup._civitai_signed_url(f"{base}/api/download/models/1", "bad")
    finally:
        server.shutdown()
    assert [p for p, _ in seen] == ["/api/download/models/1"] * 2


def test_download_groups_runs_files_in_parallel(monkeypatch, tmp_path):
    import threading
    import time

    active, peak, lock = [0], [0], threading.Lock()

    def fake_download(url, dest, civitai_key="", hf_token=""):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.1)
        with lock:
            active[0] -= 1
        if url == "bad":
            raise RuntimeError("aria2 failed")

    monkeypatch.setattr(setup, "download", fake_download)
    groups = [("A", tmp_path, ["a1", "bad"]), ("B", tmp_path, ["b1", "b2"])]
    assert setup.download_groups(groups, workers=4) == ["bad"]
    assert peak[0] == 4

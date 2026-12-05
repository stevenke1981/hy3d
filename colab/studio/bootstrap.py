"""Provision and manage a loopback-only Studio process in Google Colab."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from comfy_runtime import install_comfy, run_command
from studio.preflight import require_drive_mount

ROOT = Path(__file__).resolve().parents[1]
BLENDER_NAME = "blender-5.2.1-linux-x64"
BLENDER_URL = f"https://download.blender.org/release/Blender5.2/{BLENDER_NAME}.tar.xz"
BLENDER_SHA = "a31f524fa99a527d3d52b7f5aaa68c34e1a19d5a1c9473f79c5cc610fd5b10e9"
MASK_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
MASK_SHA = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, path: Path, sha256: str) -> Path:
    if path.is_file() and digest(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".partial")
    try:
        with urllib.request.urlopen(url, timeout=90) as source, part.open("wb") as output:
            shutil.copyfileobj(source, output)
        if digest(part) != sha256:
            raise OSError(f"{path.name} 的 SHA-256 不符。")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def prepare_blender(work: Path) -> Path:
    tools = work / "tools"
    blender = tools / BLENDER_NAME / "blender"
    ready = tools / f"{BLENDER_NAME}.ready"
    if not blender.is_file() or not ready.exists():
        print("下載並校驗 Blender 5.2.1", flush=True)
        archive = download(BLENDER_URL, tools / f"{BLENDER_NAME}.tar.xz", BLENDER_SHA)
        with tarfile.open(archive, "r:xz") as package:
            package.extractall(tools, filter="data")
        version = subprocess.check_output([str(blender), "--version"], text=True, timeout=20)
        if "Blender 5.2.1" not in version.splitlines()[0]:
            raise RuntimeError("Blender 版本與專案指定版本不符。")
        ready.write_text(BLENDER_SHA + "\n", encoding="utf-8")
        archive.unlink()
    return blender


def openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    try:
        from google.colab import userdata
    except ImportError:
        return ""
    try:
        return (userdata.get("OPENAI_API_KEY") or "").strip()
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError, userdata.TimeoutException):
        return ""


def start_studio(
    work: Path, weights: Path, output: Path, port: int = 8237, *, drive_free_bytes: int | None = None,
) -> subprocess.Popen:
    require_drive_mount(output)
    weights.mkdir(parents=True, exist_ok=True)
    print("準備 ComfyUI 與圖片去背環境", flush=True)
    _, python = install_comfy(work)
    mask = download(MASK_URL, weights / "preprocess" / "u2netp.onnx", MASK_SHA)
    marker = work / "comfy-env" / ".studio-deps-1"
    if not marker.exists():
        run_command([
            str(python), "-m", "pip", "install", "--disable-pip-version-check",
            "onnxruntime==1.23.2",
        ], cwd=work)
        subprocess.run(
            [str(python), "-c", "import onnxruntime, aiohttp, PIL"], check=True, timeout=20,
        )
        marker.touch()
    blender = prepare_blender(work)
    print("啟動本次 Colab 工作臺", flush=True)
    logfile = work / "studio.log"
    env = dict(os.environ, MAX_JOBS="2", PYTHONUNBUFFERED="1")
    key = openai_key()
    if key:
        env["OPENAI_API_KEY"] = key
    with logfile.open("ab") as log:
        args = [
            str(python), "-m", "studio.server", "--work", str(work),
            "--weights", str(weights), "--output", str(output),
            "--blender", str(blender), "--mask", str(mask), "--port", str(port),
        ]
        if drive_free_bytes is not None:
            args.extend(("--drive-free-bytes", str(drive_free_bytes)))
        process = subprocess.Popen(args, cwd=ROOT, env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    endpoint = f"http://127.0.0.1:{port}/api/health"
    deadline = time.monotonic() + 65
    while process.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(endpoint, timeout=3) as response:
                info = json.load(response)
            if info.get("status") == "ready":
                print(f"工作臺已就緒（{info['gpu']}）", flush=True)
                return process
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(0.75)
    stop_studio(process)
    raise RuntimeError(logfile.read_text(encoding="utf-8", errors="replace")[-4500:])


def stop_studio(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)

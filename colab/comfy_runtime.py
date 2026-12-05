"""Manage the pinned, loopback-only ComfyUI Hunyuan3D runtime."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from weights import ModelFile, copy_model, file_sha256, model_matches

COMFY_TAG = "v0.47.0"
COMFY_REVISION = "4ff9e8438fef74e5953a852e9ce22b738f0c837a"
COMFY_REPO = "https://github.com/Comfy-Org/ComfyUI.git"
CHECKPOINT = "hunyuan_3d_v2.1.safetensors"
SAMPLE = "3d_hunyuan3d-v2.1_input_image.png"
SAMPLE_SHA256 = "b688ea0423206d3f208b1cd192d41b0d11bf540920b2eea0522f32d835da0c3e"
SAMPLE_URL = (
    "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/"
    "332f91f2ffd7a22f69fe3fd253d3c9244e905d83/input/" + SAMPLE
)


class PromptNode(TypedDict):
    class_type: str
    inputs: dict[str, object]


def run_command(args: list[str], *, cwd: Path, timeout: int = 1200) -> None:
    result = subprocess.run(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        detail = result.stdout[-4500:]
        raise RuntimeError(
            f"{Path(args[0]).name} 執行失敗（{result.returncode}）。\n{detail}"
        )


def install_comfy(workdir: Path) -> tuple[Path, Path]:
    workdir.mkdir(parents=True, exist_ok=True)
    repo = workdir / "ComfyUI"
    env = workdir / "comfy-env"
    python = env / "bin" / "python"
    if not repo.exists():
        run_command(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                COMFY_TAG,
                COMFY_REPO,
                str(repo),
            ],
            cwd=workdir,
            timeout=240,
        )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=15
    ).strip()
    if revision != COMFY_REVISION:
        raise RuntimeError(f"ComfyUI 版本不符：{revision}。請使用新的暫存工作目錄。")
    marker = env / ".hy3d-comfy-ready"
    if not marker.exists() or marker.read_text(encoding="utf-8") != COMFY_REVISION:
        run_command(
            [
                sys.executable,
                "-m",
                "venv",
                "--without-pip",
                "--system-site-packages",
                str(env),
            ],
            cwd=workdir,
        )
        run_command(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                str(repo / "requirements.txt"),
            ],
            cwd=repo,
        )
        marker.write_text(COMFY_REVISION, encoding="utf-8")
    return repo, python


def stage_checkpoint(cache: Path, base: Path, model: ModelFile) -> Path:
    source = cache / model["path"]
    local = base / "models" / "checkpoints" / CHECKPOINT
    if not model_matches(local, model, verify=False):
        copy_model(source, local, model)
    return local


def load_demo(base: Path) -> Path:
    demo = base / "input" / SAMPLE
    if not demo.exists() or file_sha256(demo) != SAMPLE_SHA256:
        demo.parent.mkdir(parents=True, exist_ok=True)
        temporary = demo.with_suffix(".partial")
        with (
            urllib.request.urlopen(SAMPLE_URL, timeout=30) as response,
            temporary.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
        if file_sha256(temporary) != SAMPLE_SHA256:
            temporary.unlink()
            raise ValueError("範例圖片 SHA-256 不符。")
        temporary.replace(demo)
    return demo


@dataclass(slots=True)
class ComfyServer:
    process: subprocess.Popen[bytes]
    base: Path
    port: int
    log: Path

    def request(self, path: str, payload: object = None) -> object:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                result: object = json.load(response)
                return result
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI HTTP {error.code}：{detail}") from error

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)


def prepare_colab_workflow_route(repo: Path) -> None:
    """Accept the specific read-only workflow path after Colab normalizes an encoded slash."""
    path = repo / "app" / "user_manager.py"
    original = path.read_text(encoding="utf-8")
    standard = '        @routes.get("/userdata/{file}")'
    route = '        @routes.get("/userdata/{file:workflows/hunyuan3d-2[.]1[.]json}")'
    if route in original:
        return
    if original.count(standard) != 1:
        raise RuntimeError("ComfyUI 工作流的上游讀取路由與鎖定版本不符。")
    path.write_text(
        original.replace(standard, route + chr(10) + standard), encoding="utf-8"
    )


def preserve_comfy_origin_guard(repo: Path) -> None:
    """Keep upstream's origin checks for requests outside the verified Colab paths."""
    path = repo / "server.py"
    original = path.read_text(encoding="utf-8")
    standard = "    async def cors_middleware(request: web.Request, handler):"
    guard = """
        # HY3D_COLAB_ORIGIN_GUARD
        origin = request.headers.get("Origin")
        proxy_origin_file = os.environ.get("HY3D_COLAB_PROXY_ORIGIN_FILE")
        proxy_origin = ""
        if proxy_origin_file:
            try:
                with open(proxy_origin_file, encoding="utf-8") as origin_file:
                    proxy_origin = origin_file.read().strip()
            except FileNotFoundError:
                pass
        read_request = request.method in ("GET", "HEAD", "OPTIONS")
        trusted_output = origin == allowed_origin and read_request
        trusted_proxy = bool(proxy_origin) and origin == proxy_origin
        trusted_navigation = (
            origin in (None, "null") and request.method in ("GET", "HEAD")
            and request.rel_url.path == "/"
            and request.headers.get("Sec-Fetch-Mode") in (None, "navigate")
        )
        if not (trusted_output or trusted_proxy or trusted_navigation):
            return await create_origin_only_middleware()(request, handler)
"""
    if "# HY3D_COLAB_ORIGIN_GUARD" in original:
        return
    if original.count(standard) != 1:
        raise RuntimeError("ComfyUI 的上游來源檢查與鎖定版本不符。")
    response_anchor = (
        "        response.headers['Access-Control-Allow-Origin'] = allowed_origin"
    )
    frame_policy = """
        if request.rel_url.path == "/":
            response.headers.add(
                "Content-Security-Policy",
                "frame-ancestors https://colab.research.google.com " + allowed_origin,
            )
"""
    if original.count(response_anchor) != 1:
        raise RuntimeError("ComfyUI 的上游回應標頭與鎖定版本不符。")
    patched = original.replace(standard, standard + guard)
    path.write_text(
        patched.replace(response_anchor, frame_policy + response_anchor),
        encoding="utf-8",
    )


def register_colab_proxy(base: Path, origin: str) -> None:
    if (
        re.fullmatch(
            r"https://(?:[a-z0-9-]+\.)+(?:prod\.r\.colab\.dev|googleusercontent\.com)",
            origin,
        )
        is None
    ):
        raise ValueError("無法辨識 Google Colab 回傳的 HTTPS 代理來源。")
    temporary = base / ".colab-proxy-origin.partial"
    temporary.write_text(origin, encoding="utf-8")
    temporary.replace(base / ".colab-proxy-origin")


def start_comfy(
    repo: Path,
    python: Path,
    base: Path,
    port: int,
    *,
    cpu: bool,
    colab_origin: str | None = None,
) -> ComfyServer:
    base = base.resolve()
    for name in ("input", "output", "user/default/workflows"):
        (base / name).mkdir(parents=True, exist_ok=True)
    log = base / "comfy.log"
    args = [
        str(python),
        "-u",
        str(repo / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--base-directory",
        str(base),
        "--disable-auto-launch",
        "--disable-all-custom-nodes",
        "--disable-partner-nodes",
    ]
    if cpu:
        args.append("--cpu")
    environment = None
    if colab_origin is not None:
        if (
            re.fullmatch(
                r"https://(?:[a-z0-9-]+\.)+googleusercontent\.com", colab_origin
            )
            is None
        ):
            raise ValueError("無法辨識 Colab 輸出框的 HTTPS 來源。")
        prepare_colab_workflow_route(repo)
        preserve_comfy_origin_guard(repo)
        origin_file = base / ".colab-proxy-origin"
        origin_file.unlink(missing_ok=True)
        environment = dict(os.environ, HY3D_COLAB_PROXY_ORIGIN_FILE=str(origin_file))
        args.extend(["--enable-cors-header", colab_origin])
    with log.open("wb") as stream:
        process = subprocess.Popen(
            args, cwd=repo, stdout=stream, stderr=subprocess.STDOUT, env=environment
        )
    server = ComfyServer(process, base, port, log)
    try:
        deadline = time.monotonic() + 180
        while process.poll() is None and time.monotonic() < deadline:
            try:
                server.request("/system_stats")
                if process.poll() is None:
                    return server
            except (OSError, RuntimeError):
                time.sleep(2)
        detail = log.read_text(encoding="utf-8", errors="replace")[-4500:]
        raise RuntimeError(
            f"ComfyUI 啟動未完成。請確認 GPU、執行環境和連接埠。\n{detail}"
        )
    except BaseException:
        server.stop()
        raise


def shape_prompt(
    image: str, output_prefix: str, seed: int, steps: int, octree: int
) -> dict[str, PromptNode]:
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image}},
        "2": {
            "class_type": "ImageOnlyCheckpointLoader",
            "inputs": {"ckpt_name": CHECKPOINT},
        },
        "3": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["2", 0], "shift": 1.0, "sampling": "flow"},
        },
        "4": {
            "class_type": "CLIPVisionEncode",
            "inputs": {"clip_vision": ["2", 1], "image": ["1", 0], "crop": "center"},
        },
        "5": {
            "class_type": "Hunyuan3Dv2Conditioning",
            "inputs": {"clip_vision_output": ["4", 0]},
        },
        "6": {
            "class_type": "EmptyLatentHunyuan3Dv2",
            "inputs": {"resolution": 4096, "batch_size": 1},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "positive": ["5", 0],
                "negative": ["5", 1],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 5.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "8": {
            "class_type": "VAEDecodeHunyuan3D",
            "inputs": {
                "samples": ["7", 0],
                "vae": ["2", 2],
                "num_chunks": 8000,
                "octree_resolution": octree,
            },
        },
        "9": {
            "class_type": "VoxelToMesh",
            "inputs": {"voxel": ["8", 0], "algorithm": "surface net", "threshold": 0.6},
        },
        "10": {
            "class_type": "SaveGLB",
            "inputs": {"mesh": ["9", 0], "filename_prefix": output_prefix},
        },
    }


def validate_glb(path: Path, *, textured: bool = False) -> None:
    with path.open("rb") as stream:
        magic, version, total = struct.unpack("<4sII", stream.read(12))
        json_size, chunk = struct.unpack("<I4s", stream.read(8))
        if (
            magic != b"glTF"
            or version != 2
            or total != path.stat().st_size
            or chunk != b"JSON"
            or not 0 < json_size <= total - 20
        ):
            raise ValueError(f"GLB 檔案結構不完整：{path.name}")
        data = json.loads(stream.read(json_size))
    if not data.get("meshes") or not any(
        primitive.get("attributes", {}).get("POSITION") is not None
        for mesh in data["meshes"]
        for primitive in mesh.get("primitives", [])
    ):
        raise ValueError(f"GLB 找不到網格頂點：{path.name}")
    if textured and not any(
        all(
            key in material.get("pbrMetallicRoughness", {})
            for key in ("baseColorTexture", "metallicRoughnessTexture")
        )
        for material in data.get("materials", [])
    ):
        raise ValueError(f"GLB 缺少 PBR 色彩或金屬度／粗糙度貼圖：{path.name}")


def generate_shape(
    server: ComfyServer, image: Path, seed: int, steps: int, octree: int
) -> Path:
    run_id = uuid4().hex[:12]
    prompt = shape_prompt(image.name, f"{run_id}/shape", seed, steps, octree)
    response = server.request("/prompt", {"prompt": prompt})
    if not isinstance(response, dict) or "prompt_id" not in response:
        raise RuntimeError(f"ComfyUI 未接受工作：{response}")
    prompt_id = response["prompt_id"]
    print(f"已排入推論 {prompt_id}", flush=True)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        history = server.request(f"/history/{prompt_id}")
        if isinstance(history, dict) and prompt_id in history:
            status = history[prompt_id]["status"]
            if status.get("status_str") != "success":
                raise RuntimeError(f"幾何推論未完成：{status}")
            result = list((server.base / "output" / run_id).glob("shape_*.glb"))
            if len(result) != 1:
                raise RuntimeError("SaveGLB 沒有匯出可用的網格。請試用主體清楚的圖片。")
            validate_glb(result[0])
            return result[0]
        if server.process.poll() is not None:
            raise RuntimeError(f"ComfyUI 在推論時終止。請查看 {server.log}")
        time.sleep(2)
    raise TimeoutError("幾何推論超過 30 分鐘。請查看執行記錄，或降低取樣步數與解析度。")

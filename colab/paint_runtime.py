"""Run Tencent's optional Hunyuan3D-Paint 2.1 stage in a separate environment."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

from comfy_runtime import run_command, validate_glb
from weights import ModelFile, copy_model, model_matches

PAINT_REVISION = "82920d643c0dc2f7bfd7255f45f62d386edfe60c"
PAINT_REPO = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"
TORCH_WHEEL_BASE = "https://download.pytorch.org/whl"
PAINT_PACKAGES = (
    # Lightning 1.9.5 imports pkg_resources when it loads.
    "setuptools==80.9.0",
    "numpy==1.26.4",
    "scipy==1.14.1",
    "einops==0.8.0",
    "Pillow==11.3.0",
    "opencv-python-headless==4.10.0.84",
    "scikit-image==0.24.0",
    "imageio==2.36.0",
    "transformers==4.46.0",
    "diffusers==0.30.3",
    "pytorch-lightning==1.9.5",
    "huggingface-hub==0.30.2",
    "accelerate==1.1.1",
    "safetensors==0.4.5",
    "omegaconf==2.3.0",
    "bpy==4.5.6",
    "trimesh==4.4.7",
    "pymeshlab==2023.12.post3",
    "open3d==0.18.0",
    "xatlas==0.0.9",
    "pybind11==2.13.6",
    "ninja==1.11.1.3",
    "addict==2.4.0",
    "future==1.0.0",
    "lmdb==1.6.2",
    "PyYAML==6.0.2",
    "yapf==0.40.2",
    "tensorboard==2.19.0",
)


class CudaWheels(NamedTuple):
    build: str
    torch: str
    torchvision: str
    cupy: str


def select_cuda_wheels(nvcc_output: str) -> CudaWheels:
    """Choose pinned wheels for the toolkit that builds the native rasterizer."""
    match = re.search(r"\brelease\s+(\d+)\.(\d+)\b", nvcc_output)
    if not match:
        raise RuntimeError("無法辨識 nvcc --version 回報的 CUDA Toolkit 版本。")
    major, minor = map(int, match.groups())
    if major == 13:
        return CudaWheels("cu130", "2.9.1+cu130", "0.24.1+cu130", "cupy-cuda13x==13.6.0")
    if major != 12:
        raise RuntimeError(f"CUDA Toolkit {major}.{minor} 需要另外指定相容的 PyTorch wheel。")
    if minor >= 9:
        build = "cu129"
    elif minor == 8:
        build = "cu128"
    else:
        build = "cu126"
    return CudaWheels(
        build, f"2.8.0+{build}", f"0.23.0+{build}", "cupy-cuda12x==13.4.1"
    )


def require_paint_gpu() -> None:
    check = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    first_gpu, *_ = check.stdout.strip().splitlines()
    gpu, free = first_gpu.rsplit(",", 1)
    if int(free) < 21 * 1024:
        raise RuntimeError(
            f"{gpu} 剩餘 {free.strip()} MiB。貼圖階段需要至少 21 GiB 可用顯存。"
        )
    for tool in ("c++", "git"):
        if not shutil.which(tool):
            raise FileNotFoundError(
                f"找不到 {tool}。貼圖環境需要 CUDA Toolkit 和 C++ 編譯工具。"
            )


def use_local_paint_snapshot(repo: Path) -> None:
    """Route the pinned upstream loader to the verified, local snapshot directory."""
    module = repo / "hy3dpaint" / "utils" / "multiview_utils.py"
    source = module.read_text(encoding="utf-8")
    before = (
        "model_path = huggingface_hub.snapshot_download(\n"
        "            repo_id=config.multiview_pretrained_path,\n"
        '            allow_patterns=["hunyuan3d-paintpbr-v2-1/*"],\n'
        "        )"
    )
    after = (
        "# HY3D Colab changes this loader to use the verified local model snapshot.\n"
        "        model_path = config.multiview_pretrained_path"
    )
    if after in source:
        return
    if source.count(before) != 1:
        raise RuntimeError("上游貼圖載入程式與鎖定的版本不符。")
    module.write_text(source.replace(before, after), encoding="utf-8")


def install_paint(workdir: Path) -> tuple[Path, Path]:
    require_paint_gpu()
    # Match torch.utils.cpp_extension's CUDA_HOME/CUDA_PATH precedence.
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = str(Path(cuda_home) / "bin" / "nvcc") if cuda_home else "nvcc"
    if not shutil.which(nvcc):
        raise FileNotFoundError(f"找不到 {nvcc}。請確認 CUDA Toolkit 安裝位置。")
    nvcc_output = subprocess.check_output([nvcc, "--version"], text=True, timeout=15)
    wheels = select_cuda_wheels(nvcc_output)
    print(f"Hunyuan3D-Paint 使用 PyTorch {wheels.torch}", flush=True)
    workdir.mkdir(parents=True, exist_ok=True)
    repo = workdir / "Hunyuan3D-2.1"
    if not repo.exists():
        run_command(["git", "init", str(repo)], cwd=workdir, timeout=30)
    revision = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    ).stdout.strip()
    if not revision:
        run_command(
            ["git", "fetch", "--depth", "1", PAINT_REPO, PAINT_REVISION],
            cwd=repo,
            timeout=240,
        )
        run_command(
            ["git", "checkout", "--detach", PAINT_REVISION], cwd=repo, timeout=60
        )
    elif revision != PAINT_REVISION:
        raise RuntimeError(f"Hunyuan3D-Paint 版本不符：{revision}。")
    use_local_paint_snapshot(repo)

    env = workdir / f"paint-env-{wheels.build}"
    python = env / "bin" / "python"
    marker = env / ".hy3d-paint-ready"
    if marker.exists():
        return repo, python
    tools = workdir / "tools"
    run_command(
        [sys.executable, "-m", "pip", "install", "--target", str(tools), "uv==0.8.23"],
        cwd=workdir,
    )
    uv = tools / "bin" / "uv"
    run_command([str(uv), "venv", "--python", "3.11", "--seed", str(env)], cwd=workdir)
    pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    run_command(
        pip
        + [
            "--index-url",
            f"{TORCH_WHEEL_BASE}/{wheels.build}",
            f"torch=={wheels.torch}",
            f"torchvision=={wheels.torchvision}",
        ],
        cwd=repo,
    )
    run_command(pip + [*PAINT_PACKAGES, wheels.cupy], cwd=repo)
    run_command(pip + ["--no-deps", "basicsr==1.4.2", "realesrgan==0.3.0"], cwd=repo)
    run_command(
        pip
        + [
            "--no-build-isolation",
            "--no-deps",
            str(repo / "hy3dpaint" / "custom_rasterizer"),
        ],
        cwd=repo,
    )
    renderer = repo / "hy3dpaint" / "DifferentiableRenderer"
    includes = subprocess.check_output(
        [str(python), "-m", "pybind11", "--includes"],
        cwd=renderer,
        text=True,
        timeout=15,
    ).split()
    extension = subprocess.check_output(
        [
            str(python),
            "-c",
            "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))",
        ],
        cwd=renderer,
        text=True,
        timeout=15,
    ).strip()
    run_command(
        [
            "c++",
            "-O3",
            "-shared",
            "-std=c++17",
            "-fPIC",
            *includes,
            "mesh_inpaint_processor.cpp",
            "-o",
            f"mesh_inpaint_processor{extension}",
        ],
        cwd=renderer,
        timeout=300,
    )
    # Check both native extensions and the Real-ESRGAN compatibility shim.
    run_command(
        [
            str(python),
            "-c",
            (
                "import sys; sys.path.insert(0, 'hy3dpaint'); "
                "from utils.torchvision_fix import apply_fix; apply_fix(); "
                "import realesrgan, bpy, custom_rasterizer, open3d; "
                "from DifferentiableRenderer import mesh_inpaint_processor; "
                "from hunyuanpaintpbr.unet.modules import Dino_v2; "
                "from textureGenPipeline import Hunyuan3DPaintPipeline"
            ),
        ],
        cwd=repo,
        timeout=90,
    )
    marker.write_text(PAINT_REVISION, encoding="utf-8")
    return repo, python


def stage_paint(models: list[ModelFile], cache: Path, local: Path) -> None:
    for model in models:
        if model["group"] != "paint":
            continue
        target = local / model["path"]
        if not model_matches(target, model, verify=False):
            copy_model(cache / model["path"], target, model)


def run_paint(
    image: Path, mesh: Path, model_dir: Path, dest: Path, workdir: Path,
    *, partitioned_uv: bool = False, target_faces: int = 40000,
) -> None:
    repo, python = install_paint(workdir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(python),
        str(Path(__file__).resolve()),
        "--worker",
        "--image",
        str(image.resolve()),
        "--mesh",
        str(mesh.resolve()),
        "--models",
        str(model_dir.resolve()),
        "--output",
        str(dest.resolve()),
        "--target-faces",
        str(target_faces),
    ]
    if partitioned_uv:
        command.append("--partitioned-uv")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run(command, cwd=repo, env=env, check=True, timeout=1800)
    validate_glb(dest, textured=True)


def paint_worker(
    image: Path, mesh: Path, models: Path, dest: Path,
    *, partitioned_uv: bool = False, target_faces: int = 40000,
) -> None:
    import trimesh
    from PIL import Image

    sys.path.insert(0, str(Path.cwd() / "hy3dpaint"))
    from utils.torchvision_fix import apply_fix

    apply_fix()
    import textureGenPipeline

    if partitioned_uv:
        from character_pipeline.xatlas_split_uv import unwrap

        textureGenPipeline.mesh_uv_wrap = unwrap
    if target_faces not in (0, 40000):
        from functools import partial
        from utils.simplify_mesh_utils import mesh_simplify_trimesh

        textureGenPipeline.remesh_mesh = partial(mesh_simplify_trimesh, target_count=target_faces)

    # Keep all of Tencent's intermediate OBJ and texture maps under this run.
    mesh_obj = dest.with_name("input-mesh.obj")
    trimesh.load(mesh, force="mesh").export(mesh_obj)
    config = textureGenPipeline.Hunyuan3DPaintConfig(6, 512)
    config.multiview_pretrained_path = str(models / "tencent")
    config.dino_ckpt_path = str(models / "dinov2-giant")
    config.realesrgan_ckpt_path = str(models / "realesrgan" / "RealESRGAN_x4plus.pth")
    pipeline = textureGenPipeline.Hunyuan3DPaintPipeline(config)
    with Image.open(image) as source:
        pipeline(
            mesh_path=str(mesh_obj),
            image_path=source.convert("RGBA"),
            output_mesh_path=str(dest.with_suffix(".obj")),
            use_remesh=target_faces != 0,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partitioned-uv", action="store_true")
    parser.add_argument("--target-faces", type=int, choices=(0, 40000, 100000), default=40000)
    args = parser.parse_args()
    paint_worker(
        args.image, args.mesh, args.models, args.output,
        partitioned_uv=args.partitioned_uv, target_faces=args.target_faces,
    )
    validate_glb(args.output, textured=True)
    print(f"PBR GLB verified: {args.output.name}", flush=True)
    # bpy and CUDA finalizers can hold the isolated worker after the GLB is closed.
    # The caller reopens the exported GLB and the OS reclaims the worker's GPU state.
    os._exit(0)


if __name__ == "__main__":
    main()

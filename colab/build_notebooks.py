"""Generate the HY3D Colab notebooks from the project sources."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import Any

ROOT = Path(__file__).resolve().parent
FOLDER_NAME = "HY3D-Colab"
STUDIO_SOURCES = (
    "comfy_runtime.py", "weights.py", "paint_runtime.py", "models.json",
    "studio/bootstrap.py", "studio/server.py", "studio/glb_repair.py",
    "studio/checkpoints.py", "studio/export_check.py", "studio/preflight.py",
    "studio/matte.py", "studio/openai_repair.py",
    "studio/static/index.html", "studio/static/app.css", "studio/static/app.js",
    "studio/static/model-viewer.min.js", "studio/static/model-viewer-LICENSE.txt",
    "character_pipeline/prepare_reference.py", "character_pipeline/inspect_pbr_glb.py",
    "character_pipeline/process_character.py", "character_pipeline/humanoid_motion.py",
    "character_pipeline/quadruped.py", "character_pipeline/xatlas_split_uv.py",
    "character_pipeline/render_export_check.py",
)


def cell(kind: str, source: str) -> dict[str, Any]:
    body = dedent(source).strip() + "\n"
    metadata: dict[str, str] = {}
    if kind == "code" and body.startswith("# @title "):
        title, _, rest = body.partition("\n")
        body = title + ' { display-mode: "form" }\n' + rest
        metadata["cellView"] = "form"

    result: dict[str, Any] = {
        "cell_type": kind,
        "id": hashlib.sha256(body.encode()).hexdigest()[:12],
        "metadata": metadata,
        "source": body.splitlines(keepends=True),
    }
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def text(source: str) -> dict[str, Any]:
    return cell("markdown", source)


def code(source: str) -> dict[str, Any]:
    return cell("code", source)


def bootstrap(*, paint: bool) -> dict[str, Any]:
    files = [
        "weights.py",
        "comfy_runtime.py",
        "models.json",
        "workflows/hunyuan3d-2.1.json",
    ]
    if paint:
        files.extend(["paint_runtime.py", "character_pipeline/xatlas_split_uv.py"])
    file_literals = "\n".join(
        f"    {file!r}: {(ROOT / file).read_text(encoding='utf-8')!r},"
        for file in files
    )
    return code(f"""
# @title 1. 掛載 Google Drive 和準備專案
import json
import shutil
import sys
from pathlib import Path
from uuid import uuid4
from google.colab import drive

DRIVE_FOLDER = {FOLDER_NAME!r}
drive.mount("/content/drive")
project = Path("/content/drive/MyDrive") / DRIVE_FOLDER
project.mkdir(parents=True, exist_ok=True)
weights_dir = project / "weights"
workspace = Path("/content/hy3d-{"deploy" if paint else "comfyui"}")
bundle = workspace / "project"
bundle.mkdir(parents=True, exist_ok=True)
scripts = {{
{file_literals}
}}
for name, content in scripts.items():
    path = bundle / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

sys.path.insert(0, str(bundle))
from weights import prepare_models
from comfy_runtime import (
    install_comfy, load_demo, stage_checkpoint, start_comfy, validate_glb,
)
if "server" in globals() and server is not None:
    server.stop()
server = None
base = workspace / "instance"
manifest = json.loads((bundle / "models.json").read_text(encoding="utf-8"))
shape_weight = next(item for item in manifest if item["group"] == "shape")
print("專案資料夾", project)
""")


def deploy_cells() -> list[dict[str, Any]]:
    return [
        text("""
        # Hunyuan3D 2.1 部署與生成

        在 Colab 裡以一張圖片生成 3D 灰模 GLB。需要材質時，接著執行 Tencent Hunyuan3D-Paint 2.1，輸出帶 PBR 材質的 GLB。

        在「執行階段 → 變更執行階段類型」選 GPU，先執行第 1 到第 3 格。預設使用官方範例圖。使用自己的圖片時，關閉「use_demo_image」，上傳一張 PNG、JPEG 或 WebP。適合輪廓清楚、背景簡單的圖。

        幾何與 ComfyUI 筆記本共用約 7.37 GB 的 Drive 權重。選用的貼圖權重約 11.50 GB。貼圖格會檢查 CUDA Toolkit 與至少 21 GiB 可用顯存，首次執行會建立 Python 3.11 環境並編譯兩個擴充套件。

        [Tencent Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) · [模型授權](https://huggingface.co/tencent/Hunyuan3D-2.1/blob/main/LICENSE)
        """),
        bootstrap(paint=True),
        code("""
        # @title 2. 準備幾何引擎與權重
        from google.colab import files
        from PIL import Image, ImageOps
        from IPython.display import display
        from comfy_runtime import generate_shape

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("請在 Colab 的執行階段設定選擇 NVIDIA GPU。")
        print(f"GPU：{torch.cuda.get_device_name(0)}")
        prepare_models(manifest, weights_dir, workspace / "downloads", ("shape",))
        repo, python = install_comfy(workspace)
        stage_checkpoint(weights_dir, base, shape_weight)
        print("幾何引擎就緒。")
        """),
        code("""
        # @title 3. 由圖片產生幾何 GLB
        use_demo_image = True # @param {type:"boolean"}
        seed = 42 # @param {type:"integer"}
        sampling_steps = 30 # @param {type:"slider",min:8,max:50,step:1}
        mesh_resolution = 256 # @param [128, 192, 256] {type:"raw"}

        from io import BytesIO

        input_dir = base / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        run_dir = project / "outputs" / f"deploy-{uuid4().hex[:12]}"
        shape_on_drive = None
        paint_on_drive = None
        if use_demo_image:
            input_image = load_demo(base)
        else:
            uploaded = files.upload()
            if len(uploaded) != 1:
                raise ValueError("請選擇一張 PNG、JPEG 或 WebP 圖片。")
            with Image.open(BytesIO(next(iter(uploaded.values())))) as raw:
                if raw.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("請使用 PNG、JPEG 或 WebP。")
                source = ImageOps.exif_transpose(raw).convert("RGBA")
                source.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                white = Image.new("RGBA", source.size, "white")
                input_image = input_dir / f"reference-{uuid4().hex[:12]}.png"
                Image.alpha_composite(white, source).convert("RGB").save(input_image)
        with Image.open(input_image) as reference:
            reference.thumbnail((280, 280), Image.Resampling.LANCZOS)
            display(reference)
        try:
            server = start_comfy(repo, python, base, 8188, cpu=False)
            shape_local = generate_shape(server, input_image, seed, sampling_steps, mesh_resolution)
        finally:
            if server is not None:
                server.stop()
                server = None
        run_dir.mkdir(parents=True, exist_ok=True)
        saved_shape = run_dir / "shape.glb"
        temporary = saved_shape.with_suffix(".partial")
        shutil.copyfile(shape_local, temporary)
        validate_glb(temporary)
        temporary.replace(saved_shape)
        shape_on_drive = saved_shape
        print(f"幾何已儲存：{shape_on_drive}")
        """),
        code("""
        # @title 4. 選用 Hunyuan3D-Paint 2.1 PBR 貼圖
        enable_pbr = False # @param {type:"boolean"}
        if enable_pbr:
            from paint_runtime import require_paint_gpu, run_paint, stage_paint

            if shape_on_drive is None:
                raise RuntimeError("請先執行第 3 格並確認幾何已儲存。")
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            require_paint_gpu()
            prepare_models(manifest, weights_dir, workspace / "downloads", ("paint",))
            model_dir = workspace / "paint-models"
            stage_paint(manifest, weights_dir, model_dir)
            textured = workspace / "paint-results" / run_dir.name / "textured.glb"
            run_paint(
                input_image, shape_local, model_dir, textured, workspace / "paint",
                partitioned_uv=True,
            )
            saved_paint = run_dir / "textured.glb"
            temporary = saved_paint.with_suffix(".partial")
            shutil.copyfile(textured, temporary)
            validate_glb(temporary, textured=True)
            temporary.replace(saved_paint)
            paint_on_drive = saved_paint
            print(f"PBR 已儲存：{paint_on_drive}")
        """),
        code("""
        # @title 5. 下載這次的 GLB
        asset = paint_on_drive if paint_on_drive is not None else shape_on_drive
        if asset is None:
            raise RuntimeError("請先執行第 3 格。")
        files.download(str(asset))
        """),
    ]


def comfy_cells() -> list[dict[str, Any]]:
    return [
        text("""
        # ComfyUI · Hunyuan3D 2.1

        在 Colab 的輸出區開啟 ComfyUI。工作流用一張圖片生成灰模，並在 **Save 3D Model** 節點預覽和儲存 GLB。

        1. 依序執行第 1 到第 3 格。預設可用 CPU 預覽介面。要生成時，請選 NVIDIA GPU 並取消勾選第 2 格的 `preview_only`。
        2. 若顯示範本選擇視窗，先關閉。在「Workflows」面板開啟 **hunyuan3d-2.1.json**。在 **Load Image** 換圖，或直接保留範例。
        3. 按 **Run** 排入工作。GLB 出現後，執行第 4 格存入 Drive。使用完執行第 5 格停止服務。

        介面由 Colab 內嵌顯示。透過受管理的 Colab 持續使用 Web UI 時，請依方案規則確認運算單元餘額。在免費環境可使用部署筆記本直接執行推論。

        [ComfyUI 原生 Hunyuan3D 工作流](https://docs.comfy.org/tutorials/3d/hunyuan3D-2#hunyuan3d-21-single-view-workflow) · [Colab 使用限制](https://research.google.com/colaboratory/faq.html#resource-limits)
        """),
        bootstrap(paint=False),
        code("""
        # @title 2. 安裝 ComfyUI 和準備工作流
        preview_only = True # @param {type:"boolean"}
        if not preview_only:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("請選 NVIDIA GPU，或勾選「preview_only」。")
            prepare_models(manifest, weights_dir, workspace / "downloads", ("shape",))
            stage_checkpoint(weights_dir, base, shape_weight)

        repo, python = install_comfy(workspace)
        load_demo(base)
        workflow_folder = base / "user/default/workflows"
        workflow_folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle / "workflows/hunyuan3d-2.1.json", workflow_folder / "hunyuan3d-2.1.json")
        print("已準備 Hunyuan3D 2.1 原生工作流。")
        """),
        code("""
        # @title 3. 在 Colab 顯示 ComfyUI
        from google.colab import output

        from comfy_runtime import register_colab_proxy

        if server is not None:
            server.stop()
            server = None
        colab_origin = output.eval_js("window.location.origin", timeout_sec=15)
        server = start_comfy(repo, python, base, 8188, cpu=preview_only, colab_origin=colab_origin)
        proxy_origin = output.eval_js(
            f"google.colab.kernel.proxyPort({server.port}).then(url => new URL(url).origin)",
            timeout_sec=30,
        )
        register_colab_proxy(server.base, proxy_origin)
        print("在 Workflows 開啟 hunyuan3d-2.1.json。")
        if preview_only:
            print("CPU 預覽可查看節點與範例圖。若工作流顯示缺少權重，切換 GPU 並關閉 preview_only 後重新執行第 1 至 3 格。")
        output.serve_kernel_port_as_iframe(server.port, height=820, cache_in_notebook=False)
        """),
        code("""
        # @title 4. 把 ComfyUI 匯出的 GLB 存到 Drive
        if "session_dir" not in globals():
            session_dir = project / "outputs" / f"comfyui-{uuid4().hex[:12]}"
        output_dir = base / "output"
        exported = []
        for source in sorted(output_dir.rglob("*.glb")):
            validate_glb(source)
            target = session_dir / source.relative_to(output_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".partial")
            shutil.copyfile(source, temporary)
            validate_glb(temporary)
            temporary.replace(target)
            exported.append(target)
        if exported:
            for path in exported:
                print(path)
        else:
            print("尚未找到 GLB。請等 ComfyUI 的 Save 3D Model 完成，再執行本格。")
        """),
        code("""
        # @title 5. 停止 ComfyUI
        if server is not None:
            server.stop()
            server = None
        print("ComfyUI 已停止。請在 Colab 選「中斷連線並刪除執行階段」。")
        """),
    ]


def studio_cells(revision: str | None = None) -> list[dict[str, Any]]:
    if revision is None:
        revision = (ROOT / "studio-source-revision.txt").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("請指定完整的 Studio 原始碼 Git commit。")
    members = []
    for name in STUDIO_SOURCES:
        payload = subprocess.check_output(
            ["git", "show", f"{revision}:colab/{name}"], cwd=ROOT, timeout=10,
        )
        members.append(f"            {name!r}: ({len(payload)}, {hashlib.sha256(payload).hexdigest()!r}),")
    startup = """
        # @title 啟動 HY3D 角色工作臺
        drive_folder = "HY3D-Colab" # @param {type:"string"}
        # 選填 Drive 帳號的實際剩餘容量（GB）。-1 代表未知。
        drive_account_free_gb = -1 # @param {type:"number"}

        from hashlib import sha256
        from io import BytesIO
        from math import isfinite
        from pathlib import Path
        from urllib.request import urlopen
        from zipfile import ZipFile
        import sys
        from google.colab import drive, output

        drive_folder = drive_folder.strip()
        if drive_folder in {"", ".", ".."} or "/" in drive_folder or chr(92) in drive_folder:
            raise ValueError("請輸入 MyDrive 下的一個資料夾名稱。")
        if not isfinite(drive_account_free_gb) or (drive_account_free_gb < 0 and drive_account_free_gb != -1):
            raise ValueError("剩餘容量請填入非負數，或使用 -1 代表未知。")
        account_free = None if drive_account_free_gb == -1 else round(drive_account_free_gb * 10**9)
        drive.mount("/content/drive", timeout_ms=240000)
        project = Path("/content/drive/MyDrive") / drive_folder
        workspace = Path("/content/hy3d-studio")
        bundle = workspace / "project"

        source_revision = "__STUDIO_SOURCE_REVISION__"
        source_files = {
__STUDIO_SOURCE_FILES__
        }
        url = f"https://codeload.github.com/stevenke1981/hy3d/zip/{source_revision}"
        archive_limit = 32 * 1024**2
        with urlopen(url, timeout=90) as response:
            archive = response.read(archive_limit + 1)
        if len(archive) > archive_limit:
            raise ValueError("工作臺來源 ZIP 超過 32 MB。")

        verified = {}
        with ZipFile(BytesIO(archive)) as package:
            prefix = f"hy3d-{source_revision}/colab/"
            for name, (size, checksum) in source_files.items():
                member = package.getinfo(prefix + name)
                if member.file_size != size:
                    raise ValueError(f"工作臺來源檔案大小不符：{name}")
                data = package.read(member)
                if sha256(data).hexdigest() != checksum:
                    raise ValueError(f"工作臺來源校驗不符：{name}")
                verified[name] = data

        if "studio_process" in globals():
            stop_studio(studio_process)
        for name, data in verified.items():
            target = bundle / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if str(bundle) not in sys.path:
            sys.path.insert(0, str(bundle))
        from studio.bootstrap import start_studio, stop_studio
        studio_process = start_studio(
            workspace, project / "weights", project / "studio-outputs", drive_free_bytes=account_free,
        )
        output.serve_kernel_port_as_iframe(8237, height=860, cache_in_notebook=False)
        """
    startup = startup.replace("__STUDIO_SOURCE_REVISION__", revision)
    startup = startup.replace("__STUDIO_SOURCE_FILES__", "\n".join(members))
    return [
        text("""
        # HY3D 角色工作臺

        在 Colab 選 NVIDIA GPU，執行下方的啟動格。工作臺會顯示在輸出區。選一張 PNG、JPEG 或 WebP，調整參數，再選動畫 GLB、列印 GLB 或同時匯出。輸出會自動存到本專案的 `studio-outputs/`。

        首次啟動會下載及驗證公開專案中固定版本的工作臺程式，準備 ComfyUI、去背模型及 Blender 5.2.1。第一次生成才下載所選模型的權重，之後使用自己的 Drive 快取。啟用 PBR 需要至少 21 GiB 可用顯存。列印輸出附上可給切片軟體匯入的 STL。

        「一鍵修復」接受 64 MB 內的 GLB，也可以修復工作臺剛生成的模型。若要使用 GPT‑6.2 Sol，在 Colab 左側「密鑰」設定 `OPENAI_API_KEY`，授權此筆記本存取後再執行啟動格。

        送出前可查看顯存與 Drive 空間。若從相同 Drive 資料夾重新啟動，前端會列出可續跑的工作。動漫角色預設提供細緻網格及霧面造型，輸出附正面、側面與頭部近照及網格檢查結果。
        """),
        code(startup),
        code("""
        # @title 查看狀態或停止工作臺
        stop_workbench = False # @param {type:"boolean"}
        if stop_workbench:
            if "studio_process" in globals():
                stop_studio(studio_process)
                studio_process = None
            print("工作臺已停止。")
        else:
            from pathlib import Path
            log = Path("/content/hy3d-studio/studio.log")
            if log.is_file():
                print(log.read_text(encoding="utf-8", errors="replace")[-4200:])
            else:
                print("請先執行啟動格。")
        """),
    ]


def write_notebook(name: str, cells: list[dict[str, Any]], *, gpu: bool = False) -> None:
    notebook = {
        "cells": cells,
        "metadata": {
            "colab": {"name": name, "provenance": [], "include_colab_link": False},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    if gpu:
        notebook["metadata"]["accelerator"] = "GPU"
    (ROOT / name).write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write_notebook("01-HY3D-Deploy.ipynb", deploy_cells())
    write_notebook("02-HY3D-ComfyUI.ipynb", comfy_cells())
    write_notebook("03-HY3D-Studio.ipynb", studio_cells(), gpu=True)

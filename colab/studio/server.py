"""Colab-backed HY3D upload, generation, repair, and export workbench."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4

import onnxruntime as ort
from aiohttp import web
from multidict import MultiDictProxy
from PIL import Image, ImageOps, UnidentifiedImageError

from character_pipeline.prepare_reference import remove_background, square_reference
from comfy_runtime import generate_shape, install_comfy, stage_checkpoint, start_comfy
from comfy_runtime import validate_glb
from paint_runtime import require_paint_gpu, run_paint, stage_paint
from studio import glb_repair
from studio.checkpoints import Checkpoints
from studio.export_check import inspect_exports
from studio.matte import make_matte
from studio.openai_repair import MODEL as OPENAI_MODEL, OpenAIRepairError, request_plan
from studio.preflight import DISCONNECTED, RECONNECT_DRIVE, read_gpu, require_drive_mount, resources
from weights import prepare_models

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
LIMIT = 16 * 1024**2
MODEL_LIMIT = 32 * 1024**2
REPAIR_LIMIT = glb_repair.MAX_GLB_BYTES
MAX_PIXELS = 16_000_000
ASSETS = {"app.css", "app.js", "model-viewer.min.js"}
MIMES = {".glb": "model/gltf-binary", ".stl": "model/stl", ".json": "application/json", ".png": "image/png"}


@dataclass(frozen=True)
class Settings:
    purpose: str
    steps: int
    octree: int
    seed: int
    print_height_mm: int
    motion: str
    hair: str
    rig_type: str
    pbr: bool
    paint_faces: int
    matte: bool
    preset: str = "custom"


def read_settings(fields: MultiDictProxy) -> Settings:
    def choose(name, options, default):
        value = fields.get(name, default)
        if value not in options:
            raise ValueError(f"請檢查 {name} 的選項。")
        return value

    def number(name, low, high, default):
        value = fields.get(name, str(default))
        if not isinstance(value, str) or re.fullmatch(r"[0-9]{1,10}", value) is None:
            raise ValueError(f"{name} 需要填入 {low} 至 {high} 的整數。")
        amount = int(value)
        if not low <= amount <= high:
            raise ValueError(f"{name} 需要填入 {low} 至 {high} 的整數。")
        return amount

    purpose = choose("purpose", ("animation", "print", "both"), "both")
    preset = choose("preset", ("custom", "anime"), "custom")
    pbr = choose("pbr", ("false", "true"), "false") == "true"
    seed = number("seed", 0, 2**32-1, 0) if fields.get("seed") else secrets.randbits(32)
    rig_type = choose("rig_type", ("humanoid", "quadruped"), "humanoid")
    motions = ("idle", "chase", "run", "jump", "crouch", "lie-down")
    if rig_type == "humanoid":
        motions += ("greeting",)
    return Settings(
        purpose, number("steps", 20, 50, 30),
        int(choose("octree", ("128", "256", "384"), "384" if preset == "anime" else "256")), seed,
        number("print_height_mm", 50, 200, 100),
        choose("motion", motions, "idle"),
        choose("hair", ("standard", "twin-tails"), "standard"),
        rig_type,
        pbr and purpose != "print",
        int(choose("paint_faces", ("0", "40000", "100000"), "100000")),
        choose("matte", ("false", "true"), "true" if preset == "anime" else "false") == "true",
        preset,
    )


def restore_settings(metadata: dict) -> Settings:
    if metadata.keys() != Settings.__dataclass_fields__.keys():
        raise ValueError("工作設定與此版本不相容，請重新上傳原始檔。")
    fields = {key: str(value).lower() if type(value) is bool else str(value) for key, value in metadata.items()}
    return read_settings(fields)


def read_image(payload: bytes) -> Image.Image:
    if not payload or len(payload) > LIMIT:
        raise ValueError("圖片大小須介於 1 位元組與 16 MB。")
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format not in ("PNG", "JPEG", "WEBP"):
                raise ValueError("請上傳 PNG、JPEG 或 WebP 圖片。")
            if image.width * image.height > MAX_PIXELS or min(image.size) < 64:
                raise ValueError("圖片須大於或等於 64 × 64，且總畫素須低於 1,600 萬。")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("請使用單張靜態圖。")
            return ImageOps.exif_transpose(image).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("無法開啟圖片。請改用完整的 PNG、JPEG 或 WebP。") from error


def read_model(payload: bytes) -> bytes:
    if not 20 <= len(payload) <= MODEL_LIMIT:
        raise ValueError("請上傳一個 32 MB 內的 GLB。")
    magic, version, length, json_length, chunk = struct.unpack_from("<4sIIII", payload)
    if (magic, version, length, chunk) != (b"glTF", 2, len(payload), 0x4E4F534A):
        raise ValueError("上傳檔案需要是完整的 GLB 2.0。")
    if not 4 <= json_length <= min(len(payload) - 20, 4 * 1024**2):
        raise ValueError("GLB 的場景資訊無法讀取。")
    try:
        scene = json.loads(payload[20:20 + json_length])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("GLB 的場景資訊無法讀取。") from error
    if not isinstance(scene, dict) or not scene.get("meshes"):
        raise ValueError("GLB 需要有可綁骨的網格。")
    if scene.get("skins") or scene.get("animations"):
        raise ValueError("請選擇未綁骨且還沒有動畫的 GLB。")
    for item in [*scene.get("images", []), *scene.get("buffers", [])]:
        if not isinstance(item, dict) or "uri" in item:
            raise ValueError("請先把模型和貼圖內嵌為單一 GLB。")
    return payload


def file_digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def verified_copy(source: Path, dest: Path) -> None:
    shutil.copyfile(source, dest)
    if file_digest(source) != file_digest(dest):
        raise OSError(f"儲存後的檔案校驗不符。{source.name}")


class Studio:
    def __init__(
        self, work: Path, weights: Path, output: Path, blender: Path, mask: Path,
        *, openai_key: str = "", drive_free_bytes: int | None = None,
    ):
        self.work = work
        self.weights = weights
        self.output = output
        self.blender = blender
        self.mask = mask
        self.openai_key = openai_key
        self.drive_free_bytes = drive_free_bytes
        self.jobs: dict[str, dict[str, Any]] = {}
        self.worker = asyncio.Semaphore(1)
        self.inference: ort.InferenceSession | None = None
        require_drive_mount(self.output)
        self.jobs_dir = self.work / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoints = Checkpoints(self.output / ".in-progress")
        self.token = secrets.token_urlsafe(32)
        self.gpu = read_gpu()["name"] or "CPU"
        self.manifest = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
        self.tasks: set[asyncio.Task] = set()

    def prepare(self, image: Image.Image, image_path: Path) -> None:
        alpha = image.getchannel("A")
        if alpha.getextrema() == (255, 255):
            if self.inference is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                self.inference = ort.InferenceSession(
                    str(self.mask), sess_options=options, providers=["CPUExecutionProvider"]
                )
            image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            image = remove_background(image.convert("RGB"), self.inference)
        if not image.getchannel("A").getbbox():
            raise ValueError("圖中沒有可生成的前景。請換一張背景乾淨的單體圖。")
        square_reference(image).save(image_path)

    def has_token(self, request: web.Request) -> bool:
        token = request.headers.get("X-HY3D-Token", "")
        return secrets.compare_digest(token.encode("utf-8"), self.token.encode("ascii"))

    def check_submission(self, request: web.Request, limit: int) -> web.Response | None:
        if not self.has_token(request):
            return web.json_response({"error": "工作臺連線已更新，請重新整理頁面。"}, status=403)
        if request.content_type != "multipart/form-data":
            return web.json_response({"error": "請使用工作臺的上傳表單。"}, status=415)
        if request.content_length is not None and request.content_length > limit + 65536:
            return web.json_response({"error": f"上傳超出 {limit // 1024**2} MB 上限。"}, status=413)
        if not self.queue_has_space():
            return web.json_response({"error": "已有 4 件工作在執行或排隊，請稍候。"}, status=429)
        return None

    def queue_has_space(self) -> bool:
        return sum(job["status"] in ("queued", "running") for job in self.jobs.values()) < 4

    def enqueue(self, mode, stage, worker, *args, identifier=None) -> web.Response:
        if not self.queue_has_space():
            return web.json_response({"error": "已有 4 件工作在執行或排隊，請稍候。"}, status=429)
        identifier = identifier or uuid4().hex
        if self.jobs.get(identifier, {}).get("status") in ("queued", "running"):
            return web.json_response({"error": "這件工作已在本次執行階段排隊。"}, status=409)
        job = {
            "id": identifier, "mode": mode, "status": "queued", "stage": stage,
            "progress": 0, "error": None, "files": [], "preview_url": None,
        }
        self.jobs[identifier] = job
        task = asyncio.create_task(self.process(job, worker, *args))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return web.json_response(job.copy(), status=202)

    @staticmethod
    def slug(filename: str) -> str:
        stem = Path(filename).stem.lower()
        return re.sub(r"[^a-z0-9-]+", "-", stem).strip("-")[:48] or "hy3d-model"

    async def submit(self, request: web.Request) -> web.Response:
        if (rejection := self.check_submission(request, MODEL_LIMIT)) is not None:
            return rejection
        try:
            fields = await request.post()
            opts = read_settings(fields)
            images = fields.getall("image", [])
            models = fields.getall("model", [])
            files = images + models
            if len(files) != 1 or not isinstance(files[0], web.FileField):
                raise ValueError("請上傳一張圖片或一個未綁骨 GLB。")
            uploaded = files[0]
            if models:
                payload = await asyncio.to_thread(uploaded.file.read, MODEL_LIMIT + 1)
                await asyncio.to_thread(read_model, payload)
                opts = replace(opts, purpose="animation", pbr=False, matte=False)
            else:
                payload = await asyncio.to_thread(uploaded.file.read, LIMIT + 1)
                await asyncio.to_thread(read_image, payload)
        except web.HTTPRequestEntityTooLarge:
            return web.json_response({"error": "單張圖片上限 16 MB，GLB 上限 32 MB。"}, status=413)
        except (ValueError, TypeError) as error:
            return web.json_response({"error": str(error)}, status=400)

        mode, stage = ("rig", "等待綁骨") if models else ("generate", "等待 GPU")
        input_name = "input.glb" if models else "input-image"
        return self.enqueue(
            mode, stage, self.generate, self.slug(uploaded.filename or ""), payload, opts, input_name,
        )

    def available_resources(self, *, need_shape: bool, need_paint: bool) -> dict:
        return resources(
            self.manifest, self.weights, self.output, need_shape=need_shape, need_paint=need_paint,
            account_free_bytes=self.drive_free_bytes,
        )

    def require_resources(self, *, need_shape: bool, need_paint: bool) -> None:
        result = self.available_resources(need_shape=need_shape, need_paint=need_paint)
        if not result["allowed"]:
            raise ValueError(" ".join(result["blocking"]))

    async def preflight(self, request: web.Request) -> web.Response:
        if not self.has_token(request):
            raise web.HTTPForbidden()
        mode = request.query.get("mode", "generate")
        purpose = request.query.get("purpose", "both")
        pbr = request.query.get("pbr", "false")
        if mode not in ("generate", "rig", "repair") or purpose not in ("animation", "print", "both") or pbr not in (
            "true", "false",
        ):
            return web.json_response({"error": "預檢選項無法辨識。"}, status=400)
        result = await asyncio.to_thread(
            self.available_resources, need_shape=mode == "generate",
            need_paint=mode == "generate" and purpose != "print" and pbr == "true",
        )
        return web.json_response(result)

    async def resumable(self, request: web.Request) -> web.Response:
        if not self.has_token(request):
            raise web.HTTPForbidden()
        require_drive_mount(self.output)
        jobs = []
        for record in await asyncio.to_thread(self.checkpoints.pending, limit=None):
            identifier = record["id"]
            status = self.jobs.get(identifier, {}).get("status")
            if status in ("queued", "running", "complete") or (self.output / identifier).is_dir():
                continue
            try:
                settings = restore_settings(record["settings"])
            except (ValueError, AttributeError):
                continue
            jobs.append({
                "id": identifier, "name": record["name"], "stage": record["stage"],
                "updated_at": record["updated_at"], "purpose": settings.purpose, "preset": settings.preset,
                "kind": "generate" if record["input_name"] == "input-image" else "rig",
            })
            if len(jobs) == 20:
                break
        return web.json_response({"jobs": jobs})

    async def resume(self, request: web.Request) -> web.Response:
        if not self.has_token(request):
            raise web.HTTPForbidden()
        identifier = request.match_info["job_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", identifier):
            raise web.HTTPNotFound()
        require_drive_mount(self.output)
        if (self.output / identifier).is_dir():
            return web.json_response({"error": "這件工作已完成，可在 Drive 取得匯出檔。"}, status=409)
        try:
            record = await asyncio.to_thread(self.checkpoints.describe, identifier)
            options = restore_settings(record["settings"])
        except FileNotFoundError:
            raise web.HTTPNotFound() from None
        except (ValueError, TypeError, AttributeError) as error:
            return web.json_response({"error": str(error)}, status=400)
        mode = "generate" if record["input_name"] == "input-image" else "rig"
        return self.enqueue(
            mode, "等待從 Drive 續跑", self.generate, record["name"], None, options, record["input_name"],
            identifier=identifier,
        )

    async def submit_repair(self, request: web.Request) -> web.Response:
        if (rejection := self.check_submission(request, REPAIR_LIMIT)) is not None:
            return rejection
        try:
            fields = await request.post()
            provider = fields.get("provider", "local")
            if provider not in ("local", "openai"):
                raise ValueError("請選擇本機修復或 GPT‑6.2 Sol。")
            models = fields.getall("model", [])
            source_id = fields.get("source_job_id")
            name = fields.get("source_file")
            if len(models) == 1 and isinstance(models[0], web.FileField) and not (source_id or name):
                upload = models[0]
                filename = upload.filename or ""
                data = await asyncio.to_thread(upload.file.read, REPAIR_LIMIT + 1)
                if not 20 <= len(data) <= REPAIR_LIMIT:
                    raise ValueError("請上傳一個 64 MB 內的 GLB。")
                if struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
                    raise ValueError("修復需要完整的 GLB 2.0。")
            elif not models and isinstance(source_id, str) and isinstance(name, str):
                source = self.jobs.get(source_id)
                if source is None or source["status"] != "complete" or not any(
                    file["name"] == name and file["kind"] in ("animation", "print", "original", "repaired")
                    for file in source["files"]
                ):
                    raise ValueError("找不到可修復的 GLB。請重新上傳模型。")
                data = self.published_file(source_id, name)
                if data is None or data.stat().st_size > REPAIR_LIMIT:
                    raise ValueError("先前的 GLB 已移除或超過 64 MB。")
                filename = name
            else:
                raise ValueError("請上傳一個 GLB，或選取目前工作階段中的模型。")
        except web.HTTPRequestEntityTooLarge:
            return web.json_response({"error": "修復用 GLB 上限為 64 MB。"}, status=413)
        except (ValueError, TypeError) as error:
            return web.json_response({"error": str(error)}, status=400)
        return self.enqueue("repair", "等待修復", self.repair_model, self.slug(filename), data, provider)

    async def process(self, job, worker, *args):
        async with self.worker:
            try:
                await asyncio.to_thread(worker, job, *args)
            except Exception as error:
                if isinstance(error, ValueError):
                    LOG.info("Job %s could not continue: %s", job["id"], error)
                else:
                    LOG.exception("Failed job %s", job["id"])
                if isinstance(error, OSError) and error.errno in DISCONNECTED:
                    stage = "暫時無法連線至 Drive"
                    message = RECONNECT_DRIVE
                elif job["mode"] == "repair":
                    stage = "修復失敗"
                    message = "修復未完成。請查看筆記本中的錯誤紀錄。"
                else:
                    stage = "生成失敗"
                    message = "生成未完成。請確認 Colab 有可用的 GPU，或查看筆記本中的錯誤紀錄。"
                job.update(
                    status="error", stage=stage,
                    error=str(error)[:180] if isinstance(error, ValueError) else message,
                )

    def repair_model(self, job, slug: str, source: bytes | Path, provider: str):
        job.update(status="running", stage="檢查 GLB 網格", progress=15)
        self.require_resources(need_shape=False, need_paint=False)
        original = source.read_bytes() if isinstance(source, Path) else source
        analysis = glb_repair.analyze(original)
        operations = tuple(analysis.available_operations)
        advice = None
        fallback = None
        if provider == "openai":
            if not self.openai_key:
                fallback = "Colab Secrets 尚未提供 OPENAI_API_KEY。"
            elif not operations:
                fallback = "本機沒有找到可自動修復的項目。"
            else:
                job.update(stage="向 GPT‑6.2 Sol 取得修復建議", progress=35)
                try:
                    advice = request_plan(self.openai_key, analysis.report, operations)
                except OpenAIRepairError as error:
                    fallback = str(error)
        if advice is not None:
            operations = advice.operations
        job.update(stage="修補並複查網格", progress=60)
        repaired, report = glb_repair.repair(analysis, operations)
        changed = report["changed"]
        report.update(
            requested_provider=provider,
            provider="openai" if advice is not None else "local",
            model=advice.model if advice is not None else None,
            fallback_reason=fallback,
            summary=advice.summary if advice is not None else (
                "已修補並複查網格。" if changed else "沒有可安全自動修補的網格變更。"
            ),
            openai_usage=advice.usage if advice is not None else None,
            source_sha256=hashlib.sha256(original).hexdigest(),
            output_sha256=hashlib.sha256(repaired).hexdigest(),
        )

        generated = self.jobs_dir / job["id"] / "generated"
        generated.mkdir(parents=True)
        original_name = f"{slug}-original.glb"
        repaired_name = f"{slug}-repaired.glb"
        report_name = f"{slug}-repair.json"
        (generated / original_name).write_bytes(original)
        targets = [("original", original_name, "原始 GLB")]
        if changed:
            (generated / repaired_name).write_bytes(repaired)
            targets.append(("repaired", repaired_name, "修復後 GLB"))
        (generated / report_name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        targets.append(("report", report_name, "修復報告 JSON"))
        files = self.publish(job, generated, targets)
        preview = files[1 if changed else 0]["url"]
        job.update(
            status="complete",
            stage="已修復並存入 Drive" if changed else "已完成診斷，無安全修補項目",
            repair=report, progress=100, files=files, preview_url=preview,
        )

    def generate_shape(self, job, folder, image: Image.Image, settings: Settings):
        reference = folder / "reference.png"
        job.update(status="running", stage="整理圖片", progress=8)
        self.prepare(image, reference)

        job.update(stage="準備 Hunyuan3D 權重", progress=18)
        prepare_models(self.manifest, self.weights, self.work / "downloads", ("shape",))
        base = self.work / "comfy-data"
        repo, python = install_comfy(self.work)
        checkpoint = next(item for item in self.manifest if item["group"] == "shape")
        stage_checkpoint(self.weights, base, checkpoint)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            comfy_port = listener.getsockname()[1]
        server = start_comfy(repo, python, base, comfy_port, cpu=False)
        try:
            job.update(stage="GPU 生成 3D 網格", progress=34)
            staged = base / "input" / f"{job['id']}.png"
            shutil.copyfile(reference, staged)
            raw = generate_shape(server, staged, settings.seed, settings.steps, settings.octree)
            geometry = folder / "geometry.glb"
            shutil.copyfile(raw, geometry)
        finally:
            server.stop()
        validate_glb(geometry)
        return geometry, reference

    def keep_stage(self, identifier, stage, attempt, directory, names):
        require_drive_mount(self.output)
        if self.checkpoints.save(identifier, stage, {name: directory / name for name in names}):
            return directory
        saved = attempt / f"verified-{stage}"
        if not self.checkpoints.restore(identifier, stage, tuple(names), saved):
            raise ValueError("儲存的階段資料無法通過校驗。")
        return saved

    def paint_model(self, job, folder: Path, source: Path, reference: Path, settings: Settings) -> None:
        require_paint_gpu()
        job.update(stage="準備 PBR 權重", progress=50)
        prepare_models(self.manifest, self.weights, self.work / "downloads", ("paint",))
        models = self.work / "pbr-work" / "paint-models"
        stage_paint(self.manifest, self.weights, models)
        job.update(stage="合成與烘焙 PBR 貼圖", progress=55)
        output = folder / "paint.glb"
        textured = folder / "paint-native.glb" if settings.matte else output
        run_paint(reference, source, models, textured, self.work / "pbr-work" / "paint",
                  partitioned_uv=True, target_faces=settings.paint_faces)
        from character_pipeline.inspect_pbr_glb import inspect
        inspect(textured)
        if settings.matte:
            make_matte(textured, output)
        validate_glb(output)

    def export_character(self, job, slug, attempt, source, settings, facing, targets) -> Path:
        job.update(stage="製作與驗證 GLB", progress=80)
        generated = attempt / "generated"
        args = [
            str(self.blender), "--background", "--factory-startup", "--disable-autoexec", "--threads", "4",
            "--python-exit-code", "1", "--python", str(ROOT / "character_pipeline/process_character.py"),
            "--", "--input", str(source), "--output-dir", str(generated),
            "--name", slug, f"--facing={facing}", "--motion", settings.motion,
            "--rig-type", settings.rig_type, "--purpose", settings.purpose,
            "--print-height-mm", str(settings.print_height_mm),
        ]
        if settings.hair == "twin-tails" and settings.purpose != "print" and settings.rig_type == "humanoid":
            args.extend(["--twin-tails", "--motion-scale", "0.75"])
        if settings.pbr and not settings.matte:
            args.append("--require-pbr")
        with (attempt.parent / "blender.log").open("w", encoding="utf-8") as log:
            subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=480, check=True)
        report = json.loads((generated / f"{slug}-validation.json").read_text(encoding="utf-8"))
        if report.get("mechanical_validation") != "PASS":
            raise RuntimeError("Blender GLB 回讀未通過")
        job.update(stage="檢查網格並產生正面、側面與頭部預覽", progress=87)
        inspect_exports(self.blender, generated, slug, settings.purpose, settings.rig_type)
        _, supplemental = self.export_quality(generated, slug)
        names = [name for _, name, _ in targets + supplemental]
        return self.keep_stage(job["id"], "export", attempt, generated, names)

    @staticmethod
    def export_targets(slug, settings):
        targets = []
        if settings.purpose in ("animation", "both"):
            targets.append(("animation", f"{slug}-animated.glb", "動畫 GLB"))
        if settings.purpose in ("print", "both"):
            targets.extend([
                ("print", f"{slug}-print.glb", "列印 GLB"),
                ("stl", f"{slug}-print.stl", "列印 STL"),
            ])
        targets.append(("report", f"{slug}-validation.json", "驗證結果 JSON"))
        return targets

    @staticmethod
    def export_quality(generated, slug):
        name = f"{slug}-export-check.json"
        quality = json.loads((generated / name).read_text(encoding="utf-8"))
        targets = [("quality-report", name, "匯出檢查 JSON")]
        expected = {"front": "正面", "side": "側面", "face": "頭部近照"}
        views = []
        for view in quality["views"]:
            kind = view["kind"]
            if kind in expected and view["name"] == f"{slug}-{kind}.png":
                views.append({"kind": kind, "label": expected[kind], "name": view["name"]})
                targets.append(("quality-preview", view["name"], expected[kind]))
        quality.update(views=views, report_name=name)
        return quality, targets

    def prepare_source(self, job, attempt, settings, input_name, *, prechecked):
        identifier = job["id"]
        shaped = attempt / "shape"
        painted = attempt / "paint"
        pbr_ready = settings.pbr and self.checkpoints.restore(identifier, "paint", ("paint.glb",), painted)
        if pbr_ready:
            self.require_resources(need_shape=False, need_paint=False)
            job.update(stage="沿用已完成的 PBR 貼圖", progress=65)
            return painted / "paint.glb"

        image = input_name == "input-image"
        shape_names = ("geometry.glb", "reference.png")
        shape_ready = image and self.checkpoints.restore(identifier, "shape", shape_names, shaped)
        if not prechecked:
            self.require_resources(need_shape=image and not shape_ready, need_paint=settings.pbr)
        if not shape_ready:
            original = attempt / "original"
            if not self.checkpoints.restore(identifier, "input", (input_name,), original):
                raise ValueError("儲存的原始檔無法通過校驗，請重新上傳。")
            source = original / input_name
            if not image:
                validate_glb(source)
                return source
            shaped.mkdir(exist_ok=True)
            self.generate_shape(job, shaped, read_image(source.read_bytes()), settings)
            shaped = self.keep_stage(identifier, "shape", attempt, shaped, shape_names)
        else:
            job.update(stage="沿用已完成的幾何網格", progress=40)

        source = shaped / "geometry.glb"
        if settings.pbr:
            painted.mkdir(exist_ok=True)
            self.paint_model(job, painted, source, shaped / "reference.png", settings)
            painted = self.keep_stage(identifier, "paint", attempt, painted, ("paint.glb",))
            source = painted / "paint.glb"
        return source

    def generate(self, job, slug: str, payload: bytes | None, settings: Settings, input_name: str):
        identifier = job["id"]
        image = input_name == "input-image"
        facing = "-y" if image and settings.rig_type == "humanoid" else "auto"
        job.update(status="running", stage="預檢資源與階段檔", progress=5)
        if payload is not None:
            self.require_resources(need_shape=image, need_paint=settings.pbr)
            self.checkpoints.create(identifier, slug, settings.__dict__, input_name, payload)
        folder = self.jobs_dir / identifier
        folder.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="attempt-", dir=folder, ignore_cleanup_errors=True) as scratch:
            attempt = Path(scratch)
            targets = self.export_targets(slug, settings)
            generated = attempt / "restored-export"
            required = tuple(name for _, name, _ in targets) + (f"{slug}-export-check.json",)
            if self.checkpoints.restore(identifier, "export", required, generated):
                job.update(stage="沿用已完成的匯出與檢查", progress=90)
                self.require_resources(need_shape=False, need_paint=False)
            else:
                source = self.prepare_source(job, attempt, settings, input_name, prechecked=payload is not None)
                generated = self.export_character(job, slug, attempt, source, settings, facing, targets)
            report = json.loads((generated / f"{slug}-validation.json").read_text(encoding="utf-8"))
            quality, supplemental = self.export_quality(generated, slug)
            files = self.publish(job, generated, targets + supplemental, {
                **settings.__dict__, "id": identifier, "gpu": self.gpu,
            })
        preview_urls = {item["name"]: item["url"] for item in files}
        for view in quality["views"]:
            view["url"] = preview_urls[view["name"]]
        job.update(
            status="complete", stage="生成完成，已存入 Drive",
            progress=100, files=files, preview_url=files[0]["url"],
            looping=(report.get("animation") or {}).get("looping", True),
            quality=quality,
        )

    def publish(self, job, generated, targets, settings=None):
        identifier = job["id"]
        job.update(stage="存入 Google Drive", progress=95)
        require_drive_mount(self.output)
        staging = self.output / (identifier + ".partial-" + uuid4().hex)
        staging.mkdir()
        destination = self.output / identifier
        try:
            for _, name, _ in targets:
                verified_copy(generated / name, staging / name)
            if settings is not None:
                (staging / "request.json").write_text(
                    json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                )
            try:
                staging.rename(destination)
            except OSError:
                if not destination.is_dir() or any(
                    not (destination / name).is_file()
                    or (destination / name).stat().st_size != (staging / name).stat().st_size
                    or file_digest(destination / name) != file_digest(staging / name)
                    for _, name, _ in targets
                ):
                    raise
        finally:
            if staging.exists() and staging.resolve().parent == self.output.resolve():
                shutil.rmtree(staging, ignore_errors=True)

        return [
            {"kind": kind, "label": label, "url": f"./api/jobs/{identifier}/files/{name}",
             "bytes": (generated / name).stat().st_size, "name": name}
            for kind, name, label in targets
        ]

    async def job_status(self, request: web.Request) -> web.Response:
        job = self.jobs.get(request.match_info["job_id"])
        if job is None:
            return web.json_response({"error": "此執行階段找不到該工作。"}, status=404)
        return web.json_response(job.copy())

    def published_file(self, identifier: str, name: str) -> Path | None:
        folder = self.output / identifier
        path = folder / name
        try:
            directory = folder.resolve(strict=True)
            actual = path.resolve(strict=True)
            if (directory != self.output.resolve() / identifier or actual != directory / name
                    or folder.is_symlink() or path.is_symlink() or not actual.is_file()):
                return None
        except (OSError, RuntimeError):
            return None
        return actual

    async def job_file(self, request: web.Request) -> web.StreamResponse:
        id_ = request.match_info["job_id"]
        job = self.jobs.get(id_)
        name = request.match_info["name"]
        if not job or not any(file["name"] == name for file in job["files"]):
            raise web.HTTPNotFound()
        path = self.published_file(id_, name)
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Content-Type": MIMES[path.suffix]})


def create_app(studio: Studio) -> web.Application:
    @web.middleware
    async def protect_headers(request, handler):
        try:
            response = await handler(request)
        except OSError as error:
            if error.errno not in DISCONNECTED or not request.path.startswith("/api/"):
                raise
            LOG.warning("Drive unavailable for %s: %s", request.path, error)
            response = web.json_response({"error": RECONNECT_DRIVE}, status=503)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    async def index(_request):
        template = (STATIC / "index.html").read_text(encoding="utf-8")
        return web.Response(text=template.replace("__HY3D_SESSION_TOKEN__", studio.token), content_type="text/html")

    async def static(request):
        name = request.match_info["asset"]
        if name not in ASSETS:
            raise web.HTTPNotFound()
        return web.FileResponse(STATIC / name)

    async def health(_request):
        return web.json_response({
            "status": "ready", "gpu": studio.gpu, "max_upload_mb": 16, "max_model_mb": 32,
            "repair": {"openai_configured": bool(studio.openai_key), "model": OPENAI_MODEL,
                       "max_upload_mb": REPAIR_LIMIT // 1024**2},
        })

    app = web.Application(client_max_size=REPAIR_LIMIT + 65536, middlewares=[protect_headers])
    app.add_routes([
        web.get("/", index),
        web.get("/static/{asset}", static),
        web.get("/api/health", health),
        web.get("/api/preflight", studio.preflight),
        web.get("/api/resumable", studio.resumable),
        web.post("/api/jobs", studio.submit),
        web.post("/api/jobs/{job_id}/resume", studio.resume),
        web.post("/api/repairs", studio.submit_repair),
        web.get("/api/jobs/{job_id}", studio.job_status),
        web.get("/api/jobs/{job_id}/files/{name}", studio.job_file),
    ])
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("work", "weights", "output", "blender", "mask"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8237)
    parser.add_argument("--drive-free-bytes", type=int)
    args = parser.parse_args()
    if args.drive_free_bytes is not None and args.drive_free_bytes < 0:
        parser.error("--drive-free-bytes must be non-negative")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    studio = Studio(
        args.work.resolve(), args.weights.resolve(), args.output.resolve(),
        args.blender.resolve(strict=True), args.mask.resolve(strict=True),
        openai_key=os.environ.pop("OPENAI_API_KEY", "").strip(),
        drive_free_bytes=args.drive_free_bytes,
    )
    web.run_app(create_app(studio), host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()

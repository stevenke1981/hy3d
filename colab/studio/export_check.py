"""Inspect the GLBs published by Studio and render repeatable review views."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from studio import glb_repair

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
VIEWS = (("front", "正面"), ("side", "側面"), ("face", "頭部近照"))
METRIC_LABELS = {
    "boundary_edges": "開放邊",
    "nonmanifold_edges": "非流形邊",
    "degenerate_triangles": "退化三角面",
    "duplicate_triangles": "重複三角面",
    "repairable_holes": "可修小孔",
}
METRICS = (*METRIC_LABELS, "triangles", "embedded_images", "skipped_primitives")
ARTIFACTS = {
    "animation": ("animated", "動畫 GLB"),
    "print": ("print", "列印 GLB"),
}


def inspect_glb(path: Path, label: str) -> dict:
    metrics = dict.fromkeys(METRICS)
    try:
        with path.open("rb") as stream:
            payload = stream.read(glb_repair.MAX_GLB_BYTES + 1)
        if len(payload) > glb_repair.MAX_GLB_BYTES:
            raise glb_repair.RepairError("超過目前的網格檢查大小上限。")
        scanned = glb_repair.analyze(payload).report
    except OSError:
        return {"status": "incomplete", "metrics": metrics, "warnings": [f"{label} 無法讀取。"]}
    except ValueError as error:
        LOG.info("Cannot inspect %s: %s", path.name, error)
        return {
            "status": "incomplete",
            "metrics": metrics,
            "warnings": [f"{label} 無法完整掃描。{error}"],
        }

    warnings = [f"{label} {warning}" for warning in scanned["warnings"]]
    if scanned["supported_primitives"]:
        metrics.update((name, scanned[name]) for name in METRICS)
        defects = [f"{scanned[name]} {description}" for name, description in METRIC_LABELS.items()
                   if scanned[name]]
        if defects:
            warnings.insert(0, f"{label} 偵測到{'、'.join(defects)}。")
    status = "incomplete" if scanned["skipped_primitives"] else "warning" if warnings else "pass"
    return {"status": status, "metrics": metrics, "warnings": warnings}


def render_views(blender: Path, path: Path, scratch: Path, rig_type: str) -> bool:
    script = ROOT / "character_pipeline" / "render_export_check.py"
    try:
        subprocess.run(
            [str(blender), "--background", "--factory-startup", "--disable-autoexec",
             "--threads", "4", "--python-exit-code", "1", "--python", str(script),
             "--", "--input", str(path), "--output", str(scratch), "--rig-type", rig_type],
            cwd=ROOT, capture_output=True, check=True, timeout=120,
        )
        return True
    except subprocess.CalledProcessError as error:
        LOG.warning("Blender inspection render failed for %s: %s", path.name, error.stderr[-1500:])
    except (OSError, subprocess.TimeoutExpired) as error:
        LOG.warning("Blender inspection render failed for %s: %s", path.name, error)
    return False


def valid_preview(path: Path) -> bool:
    try:
        with Image.open(path) as preview:
            if preview.format != "PNG" or preview.size != (512, 512):
                return False
            preview.verify()
    except (OSError, SyntaxError):
        return False
    return True


def inspect_exports(blender: Path, generated: Path, slug: str, purpose: str, rig_type: str) -> dict:
    """Write a report and previews for the exact files available for download."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", slug):
        raise ValueError("匯出檢查的模型名稱不正確。")
    kinds = tuple(ARTIFACTS) if purpose == "both" else (purpose,)
    artifacts, paths = {}, {}
    for kind in kinds:
        suffix, label = ARTIFACTS[kind]
        path = generated / f"{slug}-{suffix}.glb"
        paths[kind] = path
        artifacts[kind] = {"name": path.name, **inspect_glb(path, label)}

    primary = kinds[0]
    warnings = [warning for artifact in artifacts.values() for warning in artifact["warnings"]]
    views = []
    statuses = {artifact["status"] for artifact in artifacts.values()}
    with tempfile.TemporaryDirectory(prefix=".export-check-", dir=generated) as directory:
        scratch = Path(directory)
        rendered = paths[primary].is_file() and render_views(blender, paths[primary], scratch, rig_type)
        for kind, label in VIEWS:
            image = scratch / f"{kind}.png"
            if valid_preview(image):
                name = f"{slug}-{kind}.png"
                image.replace(generated / name)
                views.append({"kind": kind, "label": label, "name": name})
        if not rendered or len(views) != len(VIEWS):
            warnings.append("部分視角未能產生，仍可用 GLB 在 3D 預覽中檢查。")
            statuses.add("incomplete")

        status = "incomplete" if "incomplete" in statuses else "warning" if warnings else "pass"
        summaries = {
            "pass": "網格掃描及三個視角已完成。",
            "warning": "網格掃描已完成，請查看下方的缺陷計數。",
            "incomplete": "部分檢查未能完成，可查看現有結果。",
        }
        name = f"{slug}-export-check.json"
        report = {
            "status": status,
            "summary": summaries[status],
            "primary_artifact": primary,
            "metrics": artifacts[primary]["metrics"],
            "artifacts": artifacts,
            "views": views,
            "warnings": warnings,
            "report_name": name,
        }
        staged = scratch / name
        staged.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(generated / name)
    return report

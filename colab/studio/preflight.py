"""Measure the resources for the stages this job still needs."""

from __future__ import annotations

import errno
import shutil
import subprocess
from pathlib import Path

from weights import ModelFile, model_matches

MIB = 1024**2
PAINT_MIN_MIB = 21 * 1024
OUTPUT_ESTIMATE = 384 * MIB
COLAB_DRIVE = Path("/content/drive")
DISCONNECTED = {errno.ENOTCONN, errno.ESTALE, errno.EIO}
RECONNECT_DRIVE = "暫時無法讀寫 Drive。請重新掛載 Google Drive，再檢查資源或從已儲存的階段續跑。"


def read_gpu() -> dict:
    unknown = {"name": None, "free_mib": None, "total_mib": None, "available": None}
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=6,
        ).splitlines()
        if not rows:
            return {**unknown, "available": False}
        name, total, free = rows[0].rsplit(",", 2)
        total_mib, free_mib = int(total), int(free)
        if not 0 <= free_mib <= total_mib or total_mib <= 0:
            return unknown
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {**unknown, "available": False}
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return unknown
    return {"name": name.strip(), "free_mib": free_mib, "total_mib": total_mib, "available": True}


def drive_free(output: Path) -> int | None:
    try:
        usage = shutil.disk_usage(output)
    except OSError:
        return None
    return usage.free if 0 <= usage.free <= usage.total and usage.total else None


def require_drive_mount(output: Path) -> None:
    if output.is_absolute() and output.is_relative_to(COLAB_DRIVE) and not COLAB_DRIVE.is_mount():
        raise OSError(errno.ENOTCONN, RECONNECT_DRIVE)


def resources(
    models: list[ModelFile], weights: Path, output: Path, *, need_shape: bool, need_paint: bool,
    account_free_bytes: int | None = None,
) -> dict:
    gpu = read_gpu()
    gpu["paint_min_mib"] = PAINT_MIN_MIB
    groups = set()
    if need_shape:
        groups.add("shape")
    if need_paint:
        groups.add("paint")
    is_colab_drive = output.is_absolute() and output.is_relative_to(COLAB_DRIVE)
    mount_free, missing = None, None
    try:
        require_drive_mount(output)
        mount_free = drive_free(output)
        if is_colab_drive and mount_free is None:
            raise OSError(errno.ENOTCONN, RECONNECT_DRIVE)
        missing = sum(
            model["bytes"] for model in models
            if model["group"] in groups and not model_matches(weights / model["path"], model, verify=False)
        )
    except OSError as error:
        if error.errno not in DISCONNECTED:
            raise
        mount_free = None

    free = account_free_bytes if is_colab_drive else mount_free
    if free is not None and mount_free is not None:
        free = min(free, mount_free)
    required = missing + OUTPUT_ESTIMATE if missing is not None else None
    checks, blocking, warnings = [], [], []

    if groups:
        if gpu["available"] is False:
            gpu_gate = ("blocked", "請在 Colab 選用 NVIDIA GPU，重新啟動工作臺。")
        elif need_paint and gpu["free_mib"] is not None and gpu["free_mib"] < PAINT_MIN_MIB:
            gpu_gate = ("blocked", "PBR 需要至少 21 GiB 可用顯存。請關閉 PBR 或改用顯存較大的 GPU。")
        elif gpu["available"] is None:
            gpu_gate = ("unknown", "暫時無法讀取 GPU 狀態，實際執行時會再檢查。")
        else:
            gpu_gate = ("pass", f"{gpu['name']} 目前有 {gpu['free_mib'] / 1024:.1f} GiB 可用顯存。")
    else:
        gpu_gate = ("pass", "這些處理階段可在 CPU 上執行。")

    if missing is None:
        drive_gate = ("blocked", RECONNECT_DRIVE)
    elif mount_free == 0:
        drive_gate = ("blocked", "Drive 掛載沒有可用的寫入空間。")
    elif is_colab_drive and account_free_bytes is None and mount_free is not None:
        drive_gate = (
            "unknown", f"掛載回報 {mount_free / 10**9:.2f} GB，但帳號配額未知。"
            "可在 Colab 啟動格填入 Drive 實際剩餘容量。",
        )
    elif free is None:
        drive_gate = ("unknown", "無法讀取掛載空間，請在 Drive 確認剩餘容量。")
    elif free < missing or free == 0:
        drive_gate = (
            "blocked",
            f"Drive 剩餘 {free / 10**9:.2f} GB，需要下載 {missing / 10**9:.2f} GB 權重，另需輸出空間。",
        )
    elif free < required:
        drive_gate = ("unknown", "預估剩餘空間偏低，暫存與輸出可能用盡 Drive 空間。")
    else:
        basis = "依設定與掛載估算" if is_colab_drive else "掛載回報"
        drive_gate = ("pass", f"{basis}剩餘 {free / 10**9:.2f} GB。")

    for label, (status, detail) in (("GPU 顯存", gpu_gate), ("Drive 空間", drive_gate)):
        checks.append({"label": label, "status": status, "detail": detail})
        if status == "blocked":
            blocking.append(detail)
        elif status == "unknown":
            warnings.append(detail)
    return {
        "gpu": gpu,
        "drive": {
            "free_bytes": free, "required_bytes": required, "missing_weights_bytes": missing,
            "output_estimate_bytes": OUTPUT_ESTIMATE, "mount_free_bytes": mount_free,
            "account_free_bytes": account_free_bytes,
        },
        "allowed": not blocking, "checks": checks, "blocking": blocking, "warnings": warnings,
    }

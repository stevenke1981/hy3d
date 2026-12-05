"""Fetch and verify the pinned Hunyuan3D model files."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict
from uuid import uuid4


class ModelFile(TypedDict):
    group: str
    path: str
    url: str
    bytes: int
    sha256: str


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_matches(path: Path, model: ModelFile, *, verify: bool) -> bool:
    try:
        if path.stat().st_size != model["bytes"]:
            return False
        return not verify or file_sha256(path) == model["sha256"]
    except FileNotFoundError:
        return False


def copy_model(source: Path, target: Path, model: ModelFile) -> None:
    """Publish a model only after verifying the bytes copied to its destination."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f".{target.name}.{uuid4().hex}.partial")
    try:
        shutil.copyfile(source, part)
        if not model_matches(part, model, verify=True):
            raise OSError(f"SHA-256 或長度不符：{target.name}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def fetch_model(model: ModelFile, target: Path, scratch: Path, verify: bool) -> Path:
    if model_matches(target, model, verify=verify):
        print(f"已存在 {model['path']}", flush=True)
        return target
    scratch.mkdir(parents=True, exist_ok=True)
    staged = scratch / f"{model['sha256']}.download"
    # A complete stale download may have failed its hash check on the previous run.
    if (
        staged.exists()
        and staged.stat().st_size >= model["bytes"]
        and not model_matches(staged, model, verify=True)
    ):
        staged.unlink()
    if not model_matches(staged, model, verify=False):
        print(f"下載 {model['path']} ({model['bytes']:,} bytes)", flush=True)
        command = [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "2",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "65536",
            "--speed-time",
            "90",
            "--max-time",
            "2400",
            "--continue-at",
            "-",
            "--output",
            str(staged),
            model["url"],
        ]
        try:
            subprocess.run(command, check=True, timeout=7200)
        except subprocess.CalledProcessError as failure:
            if failure.returncode not in {33, 36} or not staged.exists():
                raise
            # A changed endpoint may no longer honor the previous partial range.
            staged.unlink()
            subprocess.run(command, check=True, timeout=7200)
    if not model_matches(staged, model, verify=True):
        staged.unlink(missing_ok=True)
        raise OSError(f"來源檔案校驗失敗：{model['path']}")
    copy_model(staged, target, model)
    staged.unlink()
    print(f"SHA-256 已驗證 {model['path']}", flush=True)
    return target


def prepare_models(
    models: list[ModelFile],
    cache: Path,
    scratch: Path,
    groups: tuple[str, ...],
    *,
    verify: bool = False,
    workers: int = 3,
) -> list[Path]:
    chosen = [model for model in models if model["group"] in groups]
    if not chosen or set(groups) - {model["group"] for model in chosen}:
        raise ValueError(f"沒有這些權重群組：{groups}")
    cache.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [
            executor.submit(fetch_model, model, cache / model["path"], scratch, verify)
            for model in chosen
        ]
        return [job.result() for job in jobs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=("shape", "paint"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument(
        "--verify", action="store_true", help="重新校驗現有權重的 SHA-256"
    )
    args = parser.parse_args()
    manifest = Path(__file__).with_name("models.json")
    models: list[ModelFile] = json.loads(manifest.read_text(encoding="utf-8"))
    paths = prepare_models(
        models, args.cache, args.scratch, tuple(args.groups), verify=args.verify
    )
    print(f"完成 {len(paths)} 個權重與設定檔")


if __name__ == "__main__":
    main()

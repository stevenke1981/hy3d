"""Persist and restore verified, immutable workbench stages on Drive."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path

STAGES = ("input", "shape", "paint", "export")
INPUT_NAMES = ("input-image", "input.glb")
FORMAT = 1
MAX_MANIFEST_BYTES = 64 * 1024
MAX_STAGE_FILES = 64
MAX_EDITIONS = 64
JOB_ID = re.compile(r"[0-9a-f]{32}")
BASENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}")
RESERVED = re.compile(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", re.IGNORECASE)
SHA256 = re.compile(r"[0-9a-f]{64}")


def _time() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _timestamp(value) -> bool:
    try:
        return isinstance(value, str) and datetime.fromisoformat(value).utcoffset() == timezone.utc.utcoffset(None)
    except ValueError:
        return False


def _exists(path: Path) -> bool:
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def _stat(path: Path, check) -> os.stat_result:
    info = path.lstat()
    reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if reparse or not check(info.st_mode):
        raise ValueError("續跑資料含非預期的檔案或連結。")
    return info


def _file_name(name: str) -> bool:
    return (
        isinstance(name, str) and BASENAME.fullmatch(name) is not None and not name.endswith(".")
        and RESERVED.fullmatch(name.partition(".")[0]) is None
        and name.casefold() != "manifest.json"
    )


def _file_names(names) -> bool:
    return (
        0 < len(names) <= MAX_STAGE_FILES and all(_file_name(name) for name in names)
        and len({name.casefold() for name in names}) == len(names)
    )


def _read_json(path: Path) -> dict:
    if _stat(path, stat.S_ISREG).st_size > MAX_MANIFEST_BYTES:
        raise ValueError("續跑資料索引超過可讀大小。")
    with path.open("rb") as stream:
        payload = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ValueError("續跑資料索引超過可讀大小。")
    content = json.loads(payload)
    if not isinstance(content, dict):
        raise ValueError("續跑資料索引格式不符。")
    return content


def _write_json(path: Path, content: dict) -> None:
    payload = (json.dumps(content, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ValueError("續跑資料索引超過可存大小。")
    _write_bytes(path, payload)


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        _flush(stream)


def _flush(stream) -> None:
    stream.flush()
    try:
        os.fsync(stream.fileno())
    except OSError as error:
        # Drive implementations may not expose fsync. Every committed file is still read back.
        if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
            raise


def _metadata_hash(metadata: dict) -> str:
    canonical = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _record(path: Path, size: int | None = None) -> dict:
    info = _stat(path, stat.S_ISREG)
    if size is not None and info.st_size != size:
        raise ValueError("續跑檔案大小校驗不符。")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        actual_size = os.fstat(stream.fileno()).st_size
    return {"bytes": actual_size, "sha256": digest}


def _copy(source: Path, destination: Path, expected: dict | None = None) -> dict:
    if expected is None:
        expected = _record(source)
    elif _stat(source, stat.S_ISREG).st_size != expected["bytes"]:
        raise ValueError("續跑檔案大小校驗不符。")
    with source.open("rb") as reader, destination.open("xb") as writer:
        shutil.copyfileobj(reader, writer, length=1024 * 1024)
        _flush(writer)
    if _record(destination, expected["bytes"]) != expected:
        raise ValueError("續跑檔案 SHA-256 校驗不符。")
    return expected


def _manifest(folder: Path, required: tuple[str, ...]) -> dict:
    _stat(folder, stat.S_ISDIR)
    metadata = _read_json(folder / "manifest.json")
    files = metadata.get("files")
    if (
        metadata.get("format") != FORMAT or not _timestamp(metadata.get("updated_at"))
        or not isinstance(files, dict) or not _file_names(files) or not set(required).issubset(files)
    ):
        raise ValueError("續跑階段索引格式不符。")
    for name, record in files.items():
        if (
            not isinstance(record, dict) or set(record) != {"bytes", "sha256"}
            or type(record["bytes"]) is not int or record["bytes"] <= 0
            or not isinstance(record["sha256"], str) or not SHA256.fullmatch(record["sha256"])
            or _stat(folder / name, stat.S_ISREG).st_size != record["bytes"]
        ):
            raise ValueError("續跑階段檔案不完整。")
    return metadata


def _seal(folder: Path, files: dict) -> None:
    _write_json(folder / "manifest.json", {"format": FORMAT, "files": files, "updated_at": _time()})


def _install(source: Path, destination: Path, names) -> bool:
    if not _exists(destination):
        source.rename(destination)
        return True
    _stat(destination, stat.S_ISDIR)
    target_paths = [destination / name for name in names]
    if any(_exists(path) for path in target_paths):
        return False
    installed = []
    try:
        for target in target_paths:
            # Hard-link publication provides exclusive creation without replacing a concurrent file.
            os.link(source / target.name, target)
            installed.append(target)
    except OSError:
        for target in installed:
            if _exists(target) and target.samefile(source / target.name):
                target.unlink()
        raise
    return True


class Checkpoints:
    """Store complete stages and keep interrupted writes outside the visible data."""

    def __init__(self, root: Path):
        self.root = root.absolute()
        self.root.mkdir(parents=True, exist_ok=True)
        _stat(self.root, stat.S_ISDIR)

    def _job(self, job_id: str, *, exists: bool = True) -> Path:
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("續跑工作 ID 格式不正確。")
        _stat(self.root, stat.S_ISDIR)
        path = self.root / job_id
        if exists:
            _stat(path, stat.S_ISDIR)
        return path

    def create(self, job_id: str, slug: str, settings: dict, upload_name: str, payload: bytes) -> None:
        target = self._job(job_id, exists=False)
        if (
            not isinstance(slug, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", slug)
            or upload_name not in INPUT_NAMES or not isinstance(payload, bytes) or not payload
            or not isinstance(settings, dict)
        ):
            raise ValueError("續跑工作的原始資料不完整。")
        if _exists(target):
            raise FileExistsError("此續跑工作已存在。")
        with tempfile.TemporaryDirectory(prefix=".job-", dir=self.root) as temp:
            candidate = Path(temp) / "job"
            initial = candidate / "input"
            initial.mkdir(parents=True)
            source = initial / upload_name
            _write_bytes(source, payload)
            record = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            if _record(source, len(payload)) != record:
                raise ValueError("原始上傳檔案 SHA-256 校驗不符。")
            _seal(initial, {upload_name: record})
            metadata = {
                "format": FORMAT, "id": job_id, "name": slug, "settings": settings,
                "input_name": upload_name, "created_at": _time(),
            }
            _write_json(candidate / "metadata.json", {**metadata, "sha256": _metadata_hash(metadata)})
            candidate.rename(target)

    def describe(self, job_id: str) -> dict:
        metadata = _read_json(self._job(job_id) / "metadata.json")
        checksum = metadata.pop("sha256", None)
        name = metadata.get("name")
        settings = metadata.get("settings")
        input_name = metadata.get("input_name")
        created_at = metadata.get("created_at")
        if (
            metadata.get("format") != FORMAT or metadata.get("id") != job_id
            or not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", name)
            or not isinstance(settings, dict) or input_name not in INPUT_NAMES or not _timestamp(created_at)
            or checksum != _metadata_hash(metadata)
        ):
            raise ValueError("續跑工作的資料格式不符。")
        return {key: metadata[key] for key in ("id", "name", "settings", "input_name", "created_at")}

    @staticmethod
    def _editions(job: Path, stage: str) -> list[tuple[int, Path]]:
        if stage == "input":
            return [(1, job / "input")]
        editions = []
        for path in job.iterdir():
            if path.name == stage:
                editions.append((1, path))
                continue
            match = re.fullmatch(fr"{stage}\.([2-9]|[1-9][0-9])", path.name)
            if match and int(match[1]) <= MAX_EDITIONS:
                editions.append((int(match[1]), path))
        return sorted(editions, reverse=True)

    @staticmethod
    def _usable(folder: Path, names: tuple[str, ...]) -> bool:
        try:
            files = _manifest(folder, names)["files"]
            return all(_record(folder / name, record["bytes"]) == record for name, record in files.items())
        except (FileNotFoundError, ValueError):
            return False

    def save(self, job_id: str, stage: str, files: dict[str, Path]) -> bool:
        """Commit an edition unless another writer already saved a verified group."""
        if stage not in STAGES[1:] or not isinstance(files, dict) or not _file_names(files):
            raise ValueError("續跑階段或檔案名稱不正確。")
        self.describe(job_id)
        job = self._job(job_id)
        names = tuple(files)
        with tempfile.TemporaryDirectory(prefix=f".{stage}-", dir=job) as temp:
            candidate = Path(temp) / "stage"
            while True:
                editions = self._editions(job, stage)
                if any(self._usable(path, names) for _, path in editions):
                    return False
                next_edition = editions[0][0] + 1 if editions else 1
                if next_edition > MAX_EDITIONS:
                    raise ValueError("續跑階段已累積過多失效版本。")
                if not candidate.exists():
                    candidate.mkdir()
                    records = {name: _copy(source, candidate / name) for name, source in files.items()}
                    _seal(candidate, records)
                target = job / (stage if next_edition == 1 else f"{stage}.{next_edition}")
                try:
                    candidate.rename(target)
                except OSError:
                    if not _exists(target):
                        raise
                else:
                    return True

    def restore(self, job_id: str, stage: str, required: tuple[str, ...], destination: Path) -> bool:
        """Copy all files from the newest verified edition with the requested members."""
        if stage not in STAGES or not _file_names(required):
            raise ValueError("續跑階段或檔案名稱不正確。")
        job = self._job(job_id, exists=False)
        try:
            self.describe(job_id)
            _stat(job, stat.S_ISDIR)
        except (FileNotFoundError, ValueError):
            return False
        destination = destination.absolute()
        destination.parent.mkdir(parents=True, exist_ok=True)
        _stat(destination.parent, stat.S_ISDIR)
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=destination.parent) as temp:
            for edition, (_, folder) in enumerate(self._editions(job, stage)):
                try:
                    files = _manifest(folder, required)["files"]
                    candidate = Path(temp) / str(edition)
                    candidate.mkdir()
                    for name, record in files.items():
                        _copy(folder / name, candidate / name, record)
                except (FileNotFoundError, ValueError):
                    continue
                return _install(candidate, destination, files)
        return False

    def pending(self, limit: int | None = 20) -> list[dict]:
        """List committed stage metadata without reading large checkpoint contents."""
        _stat(self.root, stat.S_ISDIR)
        results = []
        for path in self.root.iterdir():
            if JOB_ID.fullmatch(path.name) is None:
                continue
            try:
                metadata = self.describe(path.name)
            except (FileNotFoundError, ValueError):
                continue
            for stage in reversed(STAGES):
                required = (metadata["input_name"],) if stage == "input" else ()
                snapshot = None
                for _, folder in self._editions(path, stage):
                    try:
                        snapshot = _manifest(folder, required)
                    except (FileNotFoundError, ValueError):
                        continue
                    break
                if snapshot is not None:
                    results.append({**metadata, "stage": stage, "updated_at": snapshot["updated_at"]})
                    break
        results.sort(key=lambda item: item["updated_at"], reverse=True)
        return results if limit is None else results[:max(0, limit)]

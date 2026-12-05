"""Exercise the repair HTTP boundary with a small, explicitly damaged GLB."""

from __future__ import annotations

import asyncio
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from studio.openai_repair import OpenAIRepairError, RepairAdvice
from studio.server import Studio, create_app


def damaged_glb() -> bytes:
    positions = (0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0)
    indices = (0, 1, 2, 0, 2, 3, 0, 1, 2, 0, 0, 2)
    binary = struct.pack("<12f12H", *positions, *indices)
    scene = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 24},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        ],
    }
    header = json.dumps(scene).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(binary), len(header), 0x4E4F534A)
        + header + struct.pack("<II", len(binary), 0x004E4942) + binary
    )


class RepairJobs(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        with patch("studio.server.subprocess.check_output", return_value="Fixture GPU\n"):
            self.studio = Studio(base / "work", base / "weights", base / "output",
                                 base / "blender", base / "mask")
        self.headers = {"X-HY3D-Token": self.studio.token}
        self.client = TestClient(TestServer(create_app(self.studio)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def upload(self, provider="local", payload=None, headers=None):
        form = FormData()
        form.add_field("provider", provider)
        form.add_field("model", damaged_glb() if payload is None else payload,
                       filename="fixture.glb", content_type="model/gltf-binary")
        return await self.client.post("/api/repairs", data=form,
                                      headers=self.headers if headers is None else headers)

    async def completed(self, response):
        self.assertEqual(response.status, 202, await response.text())
        job = await response.json()
        async with asyncio.timeout(20):
            while job["status"] in ("queued", "running"):
                await asyncio.sleep(0.03)
                job = await (await self.client.get(f"/api/jobs/{job['id']}")).json()
        self.assertEqual(job["status"], "complete", job)
        return job

    async def file(self, file):
        response = await self.client.get(file["url"].removeprefix("."))
        self.assertEqual(response.status, 200)
        return await response.read()

    async def test_local_cleanup_and_reuse_are_non_destructive(self):
        job = await self.completed(await self.upload())
        result = job["repair"]
        self.assertTrue(result["changed"])
        self.assertEqual(result["before"]["degenerate_triangles"], 1)
        self.assertEqual(result["before"]["duplicate_triangles"], 1)
        self.assertEqual(result["after"]["degenerate_triangles"], 0)
        self.assertEqual(result["after"]["duplicate_triangles"], 0)
        self.assertEqual(result["after"]["boundary_edges"], result["before"]["boundary_edges"])
        original, repaired, report = job["files"]
        self.assertEqual(await self.file(original), damaged_glb())
        self.assertEqual(json.loads(await self.file(report)), result)
        self.assertEqual((self.studio.output / job["id"] / repaired["name"]).read_bytes(),
                         await self.file(repaired))

        form = FormData(default_to_multipart=True)
        form.add_field("provider", "local")
        form.add_field("source_job_id", job["id"])
        form.add_field("source_file", repaired["name"])
        reuse = await self.completed(await self.client.post("/api/repairs", data=form, headers=self.headers))
        self.assertFalse(reuse["repair"]["changed"])
        self.assertEqual([file["kind"] for file in reuse["files"]], ["original", "report"])
        self.assertEqual(await self.file(reuse["files"][0]), await self.file(repaired))
        self.assertEqual(await self.file(original), damaged_glb())

    async def test_openai_choice_or_failure_is_recorded(self):
        self.studio.openai_key = "mock-not-a-real-key"
        plan = RepairAdvice(("clean_triangles",), "已診斷測試瑕疵。", "gpt-6.2-sol", {})
        with patch("studio.server.request_plan", return_value=plan) as call:
            job = await self.completed(await self.upload(provider="openai"))
        self.assertEqual(job["repair"]["provider"], "openai")
        self.assertEqual(job["repair"]["model"], "gpt-6.2-sol")
        self.assertTrue(job["repair"]["changed"])
        _, report, allowed = call.call_args.args
        self.assertEqual(report["degenerate_triangles"], 1)
        self.assertIn("clean_triangles", allowed)

        with patch("studio.server.request_plan", side_effect=OpenAIRepairError("測試用連線失敗")):
            job = await self.completed(await self.upload(provider="openai"))
        self.assertTrue(job["repair"]["changed"])
        self.assertEqual(job["repair"]["provider"], "local")
        self.assertEqual(job["repair"]["fallback_reason"], "測試用連線失敗")
        self.assertEqual(job["repair"]["requested_provider"], "openai")

    async def test_input_validation(self):
        self.assertEqual((await self.upload(headers={})).status, 403)
        self.assertEqual((await self.upload(provider="unsupported")).status, 400)
        self.assertEqual((await self.upload(payload=b"Broken GLB")).status, 400)

"""Check the HTTP resume path across two independent working directories."""

from __future__ import annotations

import asyncio
import errno
from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from studio.server import Studio, create_app, read_settings
from studio.tests.test_repair_jobs import damaged_glb


def test_image():
    handle = BytesIO()
    Image.new("RGBA", (64, 64), (170, 190, 230, 255)).save(handle, format="PNG")
    return handle.getvalue()


class ResumeJobs(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def studio(self, name):
        root = self.root
        return Studio(root / name, root / "weights", root / "drive", root / "blender", root / "mask")

    @staticmethod
    async def final_state(client, identifier):
        async with asyncio.timeout(15):
            while True:
                status = await (await client.get(f"/api/jobs/{identifier}")).json()
                if status["status"] in ("error", "complete"):
                    return status
                await asyncio.sleep(0.025)

    async def test_partial_geometry_survives_new_working_directory(self):
        first = self.studio("first")
        payload = test_image()

        def stage_shape(_job, directory, _image, settings):
            self.assertEqual((settings.preset, settings.octree, settings.matte), ("anime", 384, True))
            (directory / "geometry.glb").write_bytes(damaged_glb())
            (directory / "reference.png").write_bytes(payload)

        with patch.object(first, "require_resources"), patch.object(first, "generate_shape", side_effect=stage_shape):
            with patch.object(first, "export_character", side_effect=OSError(errno.ENOTCONN, "disconnected")):
                async with TestClient(TestServer(create_app(first))) as client:
                    form = FormData()
                    form.add_field("preset", "anime")
                    form.add_field("purpose", "animation")
                    form.add_field("image", payload, filename="reference.png", content_type="image/png")
                    response = await client.post("/api/jobs", data=form, headers={"X-HY3D-Token": first.token})
                    self.assertEqual(response.status, 202)
                    identifier = (await response.json())["id"]
                    interrupted = await self.final_state(client, identifier)
                    self.assertEqual(interrupted["status"], "error")
                    self.assertIn("重新掛載", interrupted["error"])

        second = self.studio("fresh")

        def stage_export(job, slug, attempt, source, settings, _facing, targets):
            self.assertEqual(settings.preset, "anime")
            self.assertEqual(source.read_bytes(), damaged_glb())
            self.assertEqual(job["id"], identifier)
            folder = attempt / "generated"
            folder.mkdir()
            (folder / f"{slug}-animated.glb").write_bytes(source.read_bytes())
            (folder / f"{slug}-validation.json").write_text('{"mechanical_validation":"PASS"}', encoding="utf-8")
            report = f"{slug}-export-check.json"
            (folder / report).write_text('{"status":"pass","views":[],"warnings":[]}', encoding="utf-8")
            names = [name for _, name, _ in targets] + [report]
            return second.keep_stage(identifier, "export", attempt, folder, names)

        with patch.object(second, "generate_shape", side_effect=AssertionError("repeated geometry")) as shape:
            with patch.object(second, "export_character", side_effect=stage_export):
                async with TestClient(TestServer(create_app(second))) as client:
                    headers = {"X-HY3D-Token": second.token}
                    self.assertEqual((await client.get("/api/resumable")).status, 403)
                    with patch.object(second.checkpoints, "describe", side_effect=OSError(errno.ENOTCONN, "disconnected")):
                        offline = await client.get("/api/resumable", headers=headers)
                        self.assertEqual(offline.status, 503)
                        self.assertIn("重新掛載", (await offline.json())["error"])
                    jobs = await (await client.get("/api/resumable", headers=headers)).json()
                    self.assertEqual([(j["id"], j["stage"], j["preset"]) for j in jobs["jobs"]],
                                     [(identifier, "shape", "anime")])
                    response = await client.post(f"/api/jobs/{identifier}/resume", headers=headers)
                    self.assertEqual(response.status, 202)
                    state = await self.final_state(client, identifier)
                    self.assertEqual(state["status"], "complete", state)
                    preview = await client.get(state["preview_url"].removeprefix("."))
                    self.assertEqual(await preview.read(), damaged_glb())
                    jobs = await (await client.get("/api/resumable", headers=headers)).json()
                    self.assertEqual(jobs["jobs"], [])
                    repeated = await client.post(f"/api/jobs/{identifier}/resume", headers=headers)
                    self.assertEqual(repeated.status, 409)
            shape.assert_not_called()

    async def test_low_vram_blocks_before_shape_or_weights(self):
        studio = self.studio("limited")
        payload = test_image()
        with patch("studio.preflight.read_gpu", return_value={
            "name": "T4", "free_mib": 11000, "total_mib": 15360, "available": True,
        }), patch.object(studio, "generate_shape") as shape:
            async with TestClient(TestServer(create_app(studio))) as client:
                headers = {"X-HY3D-Token": studio.token}
                result = await (await client.get("/api/preflight?pbr=true&purpose=both", headers=headers)).json()
                self.assertFalse(result["allowed"])
                form = FormData()
                form.add_field("pbr", "true")
                form.add_field("image", payload, filename="reference.png", content_type="image/png")
                request = await client.post("/api/jobs", data=form, headers=headers)
                self.assertEqual(request.status, 202)
                state = await self.final_state(client, (await request.json())["id"])
                self.assertEqual(state["status"], "error")
                self.assertIn("21 GiB", state["error"])
            shape.assert_not_called()

    def test_anime_preset_allows_manual_overrides(self):
        settings = read_settings({"preset": "anime", "octree": "256", "matte": "false", "paint_faces": "0"})
        self.assertEqual((settings.preset, settings.octree, settings.paint_faces, settings.matte),
                         ("anime", 256, 0, False))

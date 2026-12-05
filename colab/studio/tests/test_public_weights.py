"""Check that a fresh Studio can obtain the selected weight group before staging."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from studio.server import Settings, Studio


class PublicWeightsTests(unittest.TestCase):
    def test_first_shape_job_prepares_only_shape_before_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "drive" / "weights"
            raw = root / "generated.glb"
            raw.write_bytes(b"fixture")
            order = []
            gpu = Mock(stop=Mock())
            with patch("studio.server.subprocess.check_output", return_value="Fixture GPU\n"):
                studio = Studio(root / "work", weights, root / "drive" / "results", root / "blender", root / "mask")

            def prepare_weights(manifest, cache, scratch, groups):
                self.assertIs(manifest, studio.manifest)
                self.assertEqual((cache, scratch, groups), (weights, studio.work / "downloads", ("shape",)))
                cache.mkdir(parents=True)
                order.append("download")

            def stage_checkpoint(cache, _destination, checkpoint):
                self.assertEqual(cache, weights)
                self.assertTrue(cache.is_dir())
                self.assertEqual(checkpoint["group"], "shape")
                order.append("stage")

            def write_reference(_image, path):
                path.write_bytes(b"reference")

            base = studio.work / "comfy-data"
            (base / "input").mkdir(parents=True)
            options = Settings("animation", 30, 256, 7, 100, "idle", "standard", "humanoid", False, 100000, False)
            with patch.object(studio, "prepare", side_effect=write_reference), patch.multiple(
                "studio.server",
                create=True,
                prepare_models=prepare_weights,
                stage_checkpoint=stage_checkpoint,
                install_comfy=lambda _work: (root, root / "python"),
                start_comfy=lambda *_args, **_kw: gpu,
                generate_shape=lambda *_args, **_kw: raw,
                validate_glb=lambda _path: None,
            ):
                shape, _reference = studio.generate_shape({"id": "fixture"}, root, SimpleNamespace(), options)

            self.assertEqual(order, ["download", "stage"])
            self.assertEqual(shape.read_bytes(), raw.read_bytes())
            gpu.stop.assert_called_once()

    def test_paint_checks_gpu_then_gets_only_paint_weights_before_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "weights"
            order = []
            with patch("studio.server.subprocess.check_output", return_value="Fixture GPU\n"):
                studio = Studio(root / "work", weights, root / "results", root / "blender", root / "mask")
            options = Settings("animation", 30, 256, 7, 100, "idle", "standard", "humanoid", True, 100000, False)

            def prepare_weights(_manifest, cache, scratch, groups):
                self.assertEqual((cache, scratch, groups), (weights, studio.work / "downloads", ("paint",)))
                order.append("download")

            def stage_paint(_manifest, cache, _destination):
                self.assertEqual(cache, weights)
                order.append("stage")
                raise LookupError("test reached the PBR staging boundary")

            with patch.object(studio, "generate_shape", return_value=(root / "mesh.glb", root / "reference.png")), patch.multiple(
                "studio.server",
                require_paint_gpu=lambda: order.append("gpu"),
                prepare_models=prepare_weights,
                stage_paint=stage_paint,
            ):
                with self.assertRaisesRegex(LookupError, "staging boundary"):
                    studio.paint_model({"id": "paint"}, root, root / "mesh.glb", root / "reference.png", options)
            self.assertEqual(order, ["gpu", "download", "stage"])

"""Regression tests for the inspection report and its published views."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from studio.export_check import inspect_exports
from studio.tests.test_glb_repair import fixture


class ExportCheckTests(unittest.TestCase):
    def test_split_metrics_and_primary_views(self):
        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory)
            animated = generated / "test-animated.glb"
            animated.write_bytes(fixture(defect=True))
            (generated / "test-print.glb").write_bytes(fixture())

            def render(args, **kwargs):
                self.assertEqual(Path(args[args.index("--input") + 1]), animated)
                where = Path(args[args.index("--output") + 1])
                for name in ("front", "side", "face"):
                    Image.new("RGB", (512, 512), "cyan").save(where / f"{name}.png")

            with patch("studio.export_check.subprocess.run", side_effect=render):
                report = inspect_exports(Path("blender"), generated, "test", "both", "humanoid")

            self.assertEqual(report["status"], "warning")
            self.assertEqual(report["primary_artifact"], "animation")
            self.assertEqual(report["metrics"]["repairable_holes"], 1)
            self.assertEqual(report["metrics"]["degenerate_triangles"], 1)
            self.assertEqual(report["artifacts"]["print"]["metrics"]["boundary_edges"], 0)
            self.assertEqual([view["kind"] for view in report["views"]], ["front", "side", "face"])
            self.assertTrue(all((generated / view["name"]).is_file() for view in report["views"]))
            self.assertEqual(json.loads((generated / report["report_name"]).read_bytes()), report)

    def test_invalid_model_does_not_report_zero_defects(self):
        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory)
            (generated / "test-print.glb").write_bytes(b"bad")
            report = inspect_exports(Path(generated / "missing-blender"), generated, "test", "print", "humanoid")
            self.assertEqual(report["status"], "incomplete")
            self.assertIsNone(report["metrics"]["boundary_edges"])
            self.assertEqual(report["views"], [])

    def test_missing_new_view_does_not_use_an_old_file(self):
        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory)
            (generated / "test-print.glb").write_bytes(fixture())
            Image.new("RGB", (512, 512), "cyan").save(generated / "test-face.png")

            def render(args, **kwargs):
                where = Path(args[args.index("--output") + 1])
                for name in ("front", "side"):
                    Image.new("RGB", (512, 512), "cyan").save(where / f"{name}.png")

            with patch("studio.export_check.subprocess.run", side_effect=render):
                report = inspect_exports(Path("blender"), generated, "test", "print", "humanoid")

            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["metrics"]["boundary_edges"], 0)
            self.assertEqual([view["kind"] for view in report["views"]], ["front", "side"])

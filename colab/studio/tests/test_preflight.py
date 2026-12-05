"""Exercise resource decisions without downloading weights or allocating a GPU."""

from pathlib import Path
import errno
import tempfile
import unittest
from unittest.mock import patch

from studio.preflight import MIB, PAINT_MIN_MIB, resources


class PreflightTests(unittest.TestCase):
    def test_low_vram_and_missing_space_block_paint_without_blocking_print(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models = [
                {"group": "shape", "path": "shape", "bytes": 4},
                {"group": "paint", "path": "paint", "bytes": 20},
            ]
            (root / "shape").write_bytes(b"1234")
            with patch("studio.preflight.read_gpu", return_value={
                "name": "T4", "total_mib": 15360, "free_mib": 12500, "available": True,
            }), patch("studio.preflight.drive_free", return_value=10):
                paint = resources(models, root, root, need_shape=True, need_paint=True)
                shape_only = resources(models, root, root, need_shape=True, need_paint=False)
            self.assertFalse(paint["allowed"])
            self.assertEqual(len(paint["blocking"]), 2)
            self.assertEqual(paint["drive"]["missing_weights_bytes"], 20)
            self.assertEqual(paint["gpu"]["paint_min_mib"], PAINT_MIN_MIB)
            self.assertTrue(shape_only["allowed"])
            self.assertEqual(shape_only["drive"]["missing_weights_bytes"], 0)
            self.assertEqual(len(shape_only["warnings"]), 1)

    def test_checkpoint_reuse_does_not_require_a_gpu_or_model_downloads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models = [{"group": "shape", "path": "absent", "bytes": 768 * MIB}]
            with patch("studio.preflight.read_gpu", return_value={
                "name": None, "total_mib": None, "free_mib": None, "available": False,
            }), patch("studio.preflight.drive_free", return_value=None):
                case = resources(models, root, root, need_shape=False, need_paint=False)
                cold = resources(models, root, root, need_shape=True, need_paint=False)
            self.assertTrue(case["allowed"])
            self.assertIsNone(case["drive"]["free_bytes"])
            self.assertFalse(cold["allowed"])

    def test_colab_mount_free_does_not_masquerade_as_the_account_quota(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = {"group": "paint", "path": "missing", "bytes": 18 * 10**9}
            with patch("studio.preflight.COLAB_DRIVE", root), patch(
                "studio.preflight.read_gpu", return_value={
                    "name": "L4", "total_mib": 23034, "free_mib": 22000, "available": True,
                },
            ), patch.object(Path, "is_mount", return_value=True), patch(
                "studio.preflight.drive_free", return_value=240 * 10**9,
            ):
                unknown = resources([model], root, root, need_shape=False, need_paint=True)
                low = resources([model], root, root, need_shape=False, need_paint=True,
                                account_free_bytes=15 * 10**9)
            self.assertIsNone(unknown["drive"]["free_bytes"])
            self.assertEqual(unknown["drive"]["mount_free_bytes"], 240 * 10**9)
            self.assertTrue(unknown["warnings"])
            self.assertFalse(low["allowed"])
            self.assertEqual(low["drive"]["free_bytes"], 15 * 10**9)

    def test_disconnected_colab_drive_blocks_even_with_an_account_estimate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("studio.preflight.COLAB_DRIVE", root), patch.object(
                Path, "is_mount", side_effect=OSError(errno.ENOTCONN, "disconnected"),
            ), patch("studio.preflight.drive_free") as usage:
                report = resources([], root, root, need_shape=False, need_paint=False, account_free_bytes=10**10)
            self.assertFalse(report["allowed"])
            self.assertIn("重新掛載", report["blocking"][0])
            self.assertIsNone(report["drive"]["required_bytes"])
            usage.assert_not_called()

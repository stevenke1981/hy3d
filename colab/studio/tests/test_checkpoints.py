"""Resume from verified checkpoint data using a fresh store instance."""

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from studio.checkpoints import Checkpoints


JOB = "0123456789abcdef" * 2


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.root = self.work / "drive-checkpoints"
        self.store = Checkpoints(self.root)
        self.settings = {"purpose": "animation", "seed": 123, "pbr": True, "preset": "anime"}
        self.store.create(JOB, "character", self.settings, "input-image", b"image from original upload")

    def artifact(self, name, data):
        path = self.work / name
        path.write_bytes(data)
        return path

    def test_restart_restores_source_and_completed_shape(self):
        files = {
            "geometry.glb": self.artifact("mesh", b"geometry bytes"),
            "reference.png": self.artifact("reference", b"reference bytes"),
        }
        self.assertTrue(self.store.save(JOB, "shape", files))
        reopened = Checkpoints(self.root)
        summary, = reopened.pending()
        self.assertEqual(summary["stage"], "shape")
        self.assertEqual(summary["name"], "character")
        self.assertEqual(summary["settings"], self.settings)
        destination = self.work / "new-runtime"
        self.assertTrue(reopened.restore(JOB, "input", ("input-image",), destination))
        self.assertTrue(reopened.restore(JOB, "shape", tuple(files), destination))
        self.assertEqual((destination / "input-image").read_bytes(), b"image from original upload")
        self.assertEqual((destination / "geometry.glb").read_bytes(), b"geometry bytes")
        self.assertEqual((destination / "reference.png").read_bytes(), b"reference bytes")

    def test_same_size_corruption_rejects_entire_group_and_recompute_retains_evidence(self):
        files = {
            "geometry.glb": self.artifact("mesh", b"geometry bytes"),
            "reference.png": self.artifact("reference", b"reference bytes"),
        }
        self.assertTrue(self.store.save(JOB, "shape", files))
        recorded, = (self.root / JOB).glob("shape*/reference.png")
        recorded.write_bytes(b"REFERENCE BYTES")
        destination = self.work / "restored"
        destination.mkdir()
        marker = destination / "unrelated"
        marker.write_bytes(b"preserve")
        self.assertFalse(self.store.restore(JOB, "shape", tuple(files), destination))
        self.assertEqual(list(destination.iterdir()), [marker])
        self.assertTrue(self.store.save(JOB, "shape", files))
        self.assertEqual(recorded.read_bytes(), b"REFERENCE BYTES")
        self.assertTrue(self.store.restore(JOB, "shape", tuple(files), destination))
        self.assertEqual((destination / "reference.png").read_bytes(), b"reference bytes")

    def test_two_writers_use_first_verified_stage(self):
        first = self.artifact("first", b"first texture")
        second = self.artifact("second", b"other texture")
        barrier = threading.Barrier(2, timeout=5)

        def save(path):
            barrier.wait()
            return Checkpoints(self.root).save(JOB, "paint", {"textured.glb": path})

        with ThreadPoolExecutor(max_workers=2) as workers:
            actual = list(workers.map(save, (first, second)))
        self.assertEqual(actual.count(True), 1)
        self.assertEqual(actual.count(False), 1)
        winner = first if actual[0] else second
        destination = self.work / "winner"
        self.assertTrue(self.store.restore(JOB, "paint", ("textured.glb",), destination))
        self.assertEqual((destination / "textured.glb").read_bytes(), winner.read_bytes())

    def test_rejects_untrusted_names_and_preserves_existing_destination(self):
        source = self.artifact("mesh", b"geometry")
        with self.assertRaises(ValueError):
            self.store.restore("../other", "input", ("input-image",), self.work / "bad")
        with self.assertRaises(ValueError):
            self.store.save(JOB, "shape", {"../geometry.glb": source})
        with self.assertRaises(ValueError):
            self.store.save(JOB, "../shape", {"geometry.glb": source})
        self.assertTrue(self.store.save(JOB, "shape", {"geometry.glb": source}))
        destination = self.work / "collision"
        destination.mkdir()
        current = destination / "geometry.glb"
        current.write_bytes(b"existing")
        self.assertFalse(self.store.restore(JOB, "shape", ("geometry.glb",), destination))
        self.assertEqual(current.read_bytes(), b"existing")

    def test_pending_ignores_uncommitted_and_unreadable_jobs(self):
        partial = self.root / ".job-interrupted"
        partial.mkdir()
        (partial / "metadata.json").write_text("{}", encoding="utf-8")
        malformed = self.root / ("a" * 32)
        malformed.mkdir()
        (malformed / "metadata.json").write_text(json.dumps({"settings": []}), encoding="utf-8")
        summary, = Checkpoints(self.root).pending()
        self.assertEqual(summary["id"], JOB)
        self.assertEqual(summary["stage"], "input")

    def test_restores_optional_views_and_detects_metadata_corruption(self):
        files = {
            "result.glb": self.artifact("export", b"result"),
            "front.png": self.artifact("preview", b"view"),
        }
        self.assertTrue(self.store.save(JOB, "export", files))
        destination = self.work / "restored-export"
        self.assertTrue(self.store.restore(JOB, "export", ("result.glb",), destination))
        self.assertEqual((destination / "front.png").read_bytes(), b"view")
        metadata_path = self.root / JOB / "metadata.json"
        payload = metadata_path.read_bytes()
        self.assertIn(b'"seed": 123', payload)
        metadata_path.write_bytes(payload.replace(b'"seed": 123', b'"seed": 124'))
        with self.assertRaises(ValueError):
            self.store.describe(JOB)
        self.assertEqual(self.store.pending(limit=None), [])


if __name__ == "__main__":
    unittest.main()

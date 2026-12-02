import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from utils.huggingface_cache import cached_model_snapshot


class HuggingFaceCacheTests(unittest.TestCase):
    def test_returns_snapshot_only_when_all_required_files_are_present(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "hub"
            snapshot = (
                cache / "models--example--speech" / "snapshots" / "revision"
            )
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            assets = snapshot / "assets"
            assets.mkdir()
            (assets / "weights.safetensors").write_text("", encoding="utf-8")
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(cache)}):
                self.assertEqual(
                    cached_model_snapshot(
                        "example/speech", ("config.json", "assets/weights.safetensors")
                    ),
                    snapshot,
                )
                self.assertIsNone(
                    cached_model_snapshot(
                        "example/speech", ("config.json", "assets/missing.bin")
                    )
                )

    def test_supports_a_complete_local_model_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(model_dir / "hub")}):
                self.assertEqual(
                    cached_model_snapshot(model_dir, ("config.json",)), model_dir
                )
                self.assertIsNone(
                    cached_model_snapshot(model_dir, ("config.json", "weights.bin"))
                )


if __name__ == "__main__":
    unittest.main()

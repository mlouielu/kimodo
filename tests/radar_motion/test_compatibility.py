from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import kimodo_pipeline

from .fixtures import save_motion_bank


class CompatibilityTest(unittest.TestCase):
    def test_legacy_screen_import_routes_to_the_new_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_motion_bank(root, with_amass=True)
            rows = kimodo_pipeline.screen(root, kimodo_pipeline.FPS_DEFAULT)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["activity"], "PH")
            self.assertTrue(rows[0]["PASS"])


if __name__ == "__main__":
    unittest.main()

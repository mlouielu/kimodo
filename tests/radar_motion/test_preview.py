from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import av

from kimodo.radar_motion.preview import render_audit_video
from kimodo.radar_motion.validation import audit_motion_bank

from .fixtures import save_motion_bank


class PreviewTest(unittest.TestCase):
    def test_audit_preview_writes_playable_video_and_poster(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_motion_bank(root, with_amass=False)
            report = audit_motion_bank(root, require_amass=False, select_per_class=1)
            video = root / "audit" / "qa.mp4"
            metadata = render_audit_video(
                report,
                video,
                mode="all",
                columns=1,
                rows=1,
                width=320,
                height=240,
                fps=15,
            )
            self.assertTrue(video.is_file())
            self.assertGreater(video.stat().st_size, 1_000)
            self.assertEqual(metadata["pages"], 1)
            self.assertTrue(all(Path(path).is_file() for path in metadata["posters"]))
            with av.open(str(video)) as container:
                decoded = sum(1 for _ in container.decode(video=0))
            self.assertEqual(decoded, metadata["total_frames"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from kimodo.radar_motion.corpus import rank_corpus, write_ranking


class CorpusRankingTest(unittest.TestCase):
    def test_stationary_observable_motion_outranks_locomotion_and_subtle_motion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            timeline = root / "timeline.jsonl"
            rows = [
                {
                    "filename": "stationary.npz",
                    "events": [
                        {
                            "start_time": 0.0,
                            "end_time": 4.0,
                            "description": (
                                "A person stands facing forward and repeatedly punches with both arms in place"
                            ),
                        }
                    ],
                    "propagated_from_filename": None,
                },
                {
                    "filename": "walking.npz",
                    "events": [
                        {
                            "start_time": 0.0,
                            "end_time": 9.0,
                            "description": "A person walks forward while carrying a box",
                        }
                    ],
                    "propagated_from_filename": "source.npz",
                },
                {
                    "filename": "blink.npz",
                    "events": [
                        {
                            "start_time": 0.0,
                            "end_time": 3.0,
                            "description": "A standing person blinks and looks around",
                        }
                    ],
                    "propagated_from_filename": None,
                },
            ]
            timeline.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            metadata = root / "metadata.csv"
            with metadata.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "filename",
                        "content_horizontal_move",
                        "content_repeated_action",
                        "content_props",
                        "content_body_position",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {
                            "filename": "stationary.npz",
                            "content_horizontal_move": "false",
                            "content_repeated_action": "true",
                            "content_props": "none",
                            "content_body_position": "standing",
                        },
                        {
                            "filename": "walking.npz",
                            "content_horizontal_move": "true",
                            "content_repeated_action": "false",
                            "content_props": "box",
                            "content_body_position": "standing",
                        },
                    )
                )

            ranked = rank_corpus(timeline, metadata_path=metadata)
            self.assertEqual(ranked[0].example_filenames, ["stationary.npz"])
            score_by_file = {item.example_filenames[0]: item.score for item in ranked}
            self.assertGreater(score_by_file["stationary.npz"], score_by_file["walking.npz"])
            self.assertGreater(score_by_file["stationary.npz"], score_by_file["blink.npz"])
            self.assertIn("locomotion_language", ranked[-1].flags)

            output = root / "ranked.json"
            write_ranking(
                ranked,
                output,
                timeline_path=timeline,
                metadata_path=metadata,
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["candidate_count_before_limit"], 3)
            self.assertTrue(payload["source"]["timeline_sha256"])
            self.assertTrue(output.with_suffix(".csv").is_file())


if __name__ == "__main__":
    unittest.main()

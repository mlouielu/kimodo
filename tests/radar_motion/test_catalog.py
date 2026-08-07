from __future__ import annotations

import unittest

from kimodo.radar_motion.catalog import DI_GESTURES, POSE_CATALOG, resolve_motion_specs


class CatalogTest(unittest.TestCase):
    def test_di_gesture_protocol_is_complete_and_explicit(self) -> None:
        self.assertEqual(tuple(DI_GESTURES), ("PH", "PL", "LS", "RS", "CT", "AT"))
        for code, spec in DI_GESTURES.items():
            self.assertEqual(spec.key, code)
            self.assertEqual(spec.kind, "di_gesture")
            self.assertGreaterEqual(len(spec.prompts), 3)
            self.assertIsNotNone(spec.convention)
            for prompt in spec.prompts:
                normalized = prompt.lower()
                self.assertTrue("arm" in normalized or "elbow" in normalized)
                self.assertTrue(
                    "without stepping" in normalized
                    or "one spot" in normalized
                    or "centered" in normalized
                    or "feet planted" in normalized
                    or "feet and torso mostly still" in normalized
                    or "torso and feet mostly still" in normalized
                )

    def test_segmented_poses_declare_a_transition_free_hold(self) -> None:
        for key, spec in POSE_CATALOG.items():
            if key == "stand_still":
                self.assertEqual(spec.segment_durations, ())
                continue
            with self.subTest(key=key):
                self.assertEqual(len(spec.segment_durations), 3)
                self.assertEqual(spec.hold_segment, 1)
                self.assertAlmostEqual(sum(spec.segment_durations), spec.duration_seconds)
                # The hold must dominate the clip so the export keeps enough
                # frames for a radar integration window.
                self.assertGreaterEqual(spec.segment_durations[1], 3.0)
                for prompt in spec.prompts:
                    sentences = [part for part in (s.strip() for s in prompt.split(".")) if part]
                    self.assertEqual(len(sentences), 3, prompt)
                    self.assertIn("hold", sentences[1].lower())

    def test_alias_resolution_preserves_catalog_order_without_duplicates(self) -> None:
        specs = resolve_motion_specs(["push", "PH", "jumping jack", "squatting"])
        self.assertEqual([spec.key for spec in specs], ["PH", "jack", "squat"])


if __name__ == "__main__":
    unittest.main()

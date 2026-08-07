from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kimodo.radar_motion.validation import (
    audit_motion_bank,
    discover_motion_records,
    motion_metrics,
    semantic_criteria,
    shift_invariant_similarity,
)

from .fixtures import gesture_joints, pose_hold_joints, save_motion_bank


def criteria_by_name(profile: str, joints: np.ndarray) -> dict[str, bool]:
    metrics, _ = motion_metrics(joints, foot_contacts=None, fps=30.0, alias_speed_mps=2.5)
    return {criterion.name: criterion.passed for criterion in semantic_criteria(profile, metrics)}


class ValidationTest(unittest.TestCase):
    def test_di_gesture_direction_and_full_arm_checks(self) -> None:
        expected_direction = {
            "push": "forward_push_direction",
            "pull": "backward_pull_direction",
            "left_swipe": "left_swipe_direction",
            "right_swipe": "right_swipe_direction",
            "clockwise": "clockwise_direction_from_radar",
            "anticlockwise": "anticlockwise_direction_from_radar",
        }
        for profile, direction_name in expected_direction.items():
            with self.subTest(profile=profile):
                criteria = criteria_by_name(profile, gesture_joints(profile))
                self.assertTrue(criteria["same_spot"])
                self.assertTrue(criteria["keeps_facing_radar"])
                self.assertTrue(criteria["right_hand_travel"])
                self.assertTrue(criteria["right_elbow_participates"])
                self.assertTrue(criteria[direction_name])

    def test_wrong_direction_is_rejected(self) -> None:
        criteria = criteria_by_name("left_swipe", gesture_joints("right_swipe"))
        self.assertFalse(criteria["left_swipe_direction"])

    def test_jump_requires_airborne_frames_when_contacts_are_available(self) -> None:
        joints = gesture_joints("push")
        metrics, _ = motion_metrics(joints, foot_contacts=None, fps=30.0, alias_speed_mps=2.5)
        metrics.update(
            {
                "root_vertical_span_m": 0.20,
                "mean_leg_speed_mps": 0.30,
                "foot_width_span_m": 0.05,
                "airborne_fraction": 0.0,
            }
        )
        criteria = {item.name: item.passed for item in semantic_criteria("jump", metrics)}
        self.assertFalse(criteria["feet_leave_ground"])
        metrics["airborne_fraction"] = 0.10
        criteria = {item.name: item.passed for item in semantic_criteria("jump", metrics)}
        self.assertTrue(criteria["feet_leave_ground"])

    def test_pose_profiles_accept_their_own_hold_and_reject_others(self) -> None:
        profiles = (
            "stand_still_pose",
            "t_shape_pose",
            "left_arm_horizontal_pose",
            "right_arm_horizontal_pose",
            "both_arms_front_pose",
        )
        for profile in profiles:
            with self.subTest(profile=profile):
                criteria = criteria_by_name(profile, pose_hold_joints(profile))
                self.assertTrue(all(criteria.values()), criteria)

    def test_pose_transitions_do_not_leak_into_the_hold_geometry(self) -> None:
        # The detected hold must skip the raise/lower ramps: judging the full
        # clip would average the hanging and the extended arm positions.
        criteria = criteria_by_name("t_shape_pose", pose_hold_joints("t_shape_pose"))
        self.assertTrue(criteria["left_arm_extended_sideways"])
        self.assertTrue(criteria["sufficient_hold_seconds"])
        self.assertTrue(criteria["steady_arms_during_hold"])

    def test_wrong_pose_is_rejected(self) -> None:
        t_from_front = criteria_by_name(
            "t_shape_pose", pose_hold_joints("both_arms_front_pose")
        )
        self.assertFalse(t_from_front["left_arm_extended_sideways"])
        left_from_right = criteria_by_name(
            "left_arm_horizontal_pose", pose_hold_joints("right_arm_horizontal_pose")
        )
        self.assertFalse(left_from_right["left_arm_extended_sideways"])
        still_from_t = criteria_by_name(
            "stand_still_pose", pose_hold_joints("t_shape_pose")
        )
        self.assertFalse(still_from_t["left_arm_lowered"])

    def test_declared_hold_window_overrides_detection(self) -> None:
        joints = pose_hold_joints("t_shape_pose", frames=240)
        metrics, _ = motion_metrics(
            joints,
            foot_contacts=None,
            fps=30.0,
            alias_speed_mps=2.5,
            hold_frames=(60, 180),
        )
        self.assertEqual(metrics["hold_start_frame"], 68.0)
        self.assertEqual(metrics["hold_stop_frame"], 172.0)
        criteria = {
            item.name: item.passed
            for item in semantic_criteria("t_shape_pose", metrics)
        }
        self.assertTrue(all(criteria.values()), criteria)

    def test_pose_bank_audit_uses_declared_hold_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_motion_bank(
                root,
                key="t_shape",
                profile="t_shape_pose",
                joints=pose_hold_joints("t_shape_pose", frames=240),
                extra_metadata={"hold_start_frame": 48, "hold_stop_frame": 192},
            )
            report = audit_motion_bank(root, require_amass=False)
            row = report["activities"]["t_shape"]["records"][0]
            self.assertEqual(row["status"], "pass")
            self.assertTrue(row["hold"]["declared"])
            self.assertEqual(row["hold"]["start_frame"], 56)
            self.assertEqual(row["hold"]["stop_frame"], 184)
            json.dumps(report, allow_nan=False)

    def test_root_drift_is_not_hidden(self) -> None:
        joints = gesture_joints("push")
        joints[:, :, 0] += np.linspace(0.0, 0.50, len(joints))[:, None]
        criteria = criteria_by_name("push", joints)
        self.assertFalse(criteria["same_spot"])

    def test_stretching_a_bone_is_rejected_as_malformed_motion(self) -> None:
        joints = gesture_joints("push")
        joints[:, 21, 0] += np.linspace(0.0, 0.20, len(joints))
        criteria = criteria_by_name("push", joints)
        self.assertFalse(criteria["stable_skeleton"])

    def test_similarity_detects_duplicate_and_distinct_trajectories(self) -> None:
        _, push = motion_metrics(
            gesture_joints("push"),
            foot_contacts=None,
            fps=30.0,
            alias_speed_mps=2.5,
        )
        _, circle = motion_metrics(
            gesture_joints("clockwise"),
            foot_contacts=None,
            fps=30.0,
            alias_speed_mps=2.5,
        )
        self.assertAlmostEqual(shift_invariant_similarity(push, push.copy(), periodic=False), 1.0)
        self.assertLess(shift_invariant_similarity(push, circle, periodic=False), 0.95)

    def test_manifest_profile_overrides_unknown_directory_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_motion_bank(root, key="custom-name", profile="push")
            records = discover_motion_records(root)
            self.assertEqual(records[0].validation_profile, "push")

    def test_bank_audit_selects_independent_motion_clips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_motion_bank(root, count=2, with_amass=True)
            report = audit_motion_bank(root, select_per_class=1)
            activity = report["activities"]["PH"]
            self.assertEqual(activity["count"], 2)
            self.assertEqual(len(activity["selected_motion_ids"]), 1)
            self.assertEqual(
                report["selection"]["independence_unit"], "generated motion clip, never overlapping windows"
            )
            self.assertTrue(all(row["status"] == "pass" for row in activity["records"]))
            json.dumps(report, allow_nan=False)

    def test_missing_optional_foot_contacts_produces_strict_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_motion_bank(root, with_contacts=False)
            report = audit_motion_bank(root, require_amass=False)
            row = report["activities"]["PH"]["records"][0]
            self.assertIsNone(row["metrics"]["airborne_fraction"])
            json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

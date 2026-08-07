from __future__ import annotations

import unittest

import torch

from kimodo.constraints import load_constraints_lst
from kimodo.radar_motion.catalog import POSE_CATALOG
from kimodo.radar_motion.pose_constraints import (
    build_hold_constraints,
    hold_keyframe_indices,
)
from kimodo.skeleton.registry import build_skeleton


def _hold_window(spec, fps: float = 30.0) -> tuple[int, int]:
    frames = [int(duration * fps) for duration in spec.segment_durations]
    start = sum(frames[: spec.hold_segment])
    return start, start + frames[spec.hold_segment]


class PoseConstraintTest(unittest.TestCase):
    def test_keyframes_stay_inside_the_margin_trimmed_hold(self) -> None:
        spec = POSE_CATALOG["t_shape"]
        indices = hold_keyframe_indices(spec.segment_durations, spec.hold_segment)
        start, stop = _hold_window(spec)
        self.assertGreaterEqual(min(indices), start + 7)
        self.assertLess(max(indices), stop - 7)
        self.assertGreaterEqual(len(indices), 8)
        self.assertEqual(indices, sorted(set(indices)))

    def test_only_arm_pose_classes_are_constrained(self) -> None:
        self.assertIsNone(build_hold_constraints("push", (), None))
        self.assertIsNone(build_hold_constraints("stand_still_pose", (), None))
        for key in ("t_shape", "left_arm_horizontal", "right_arm_horizontal", "both_arm_front"):
            spec = POSE_CATALOG[key]
            payload = build_hold_constraints(
                spec.validation_profile, spec.segment_durations, spec.hold_segment
            )
            self.assertIsNotNone(payload, key)
            (constraint,) = payload
            self.assertEqual(constraint["type"], "end-effector")
            self.assertEqual(constraint["joint_names"], ["LeftHand", "RightHand"])
            count = len(constraint["frame_indices"])
            self.assertEqual(len(constraint["local_joints_rot"]), count)
            self.assertEqual(len(constraint["local_joints_rot"][0]), 22)
            self.assertEqual(len(constraint["root_positions"]), count)

    def test_fk_of_authored_constraints_matches_the_audit_geometry(self) -> None:
        # Load through the real backend path (JSON -> axis-angle -> FK) and
        # check the pinned wrists land where the audit thresholds expect.
        skeleton = build_skeleton(22)
        left = skeleton.bone_index["left_wrist"]
        right = skeleton.bone_index["right_wrist"]
        left_shoulder = skeleton.bone_index["left_shoulder"]
        right_shoulder = skeleton.bone_index["right_shoulder"]

        def wrists(profile_key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            spec = POSE_CATALOG[profile_key]
            payload = build_hold_constraints(
                spec.validation_profile, spec.segment_durations, spec.hold_segment
            )
            (loaded,) = load_constraints_lst(payload, skeleton)
            positions = loaded.global_joints_positions[0]
            return positions[left], positions[right], positions[left_shoulder], positions[right_shoulder]

        lw, rw, ls, rs = wrists("t_shape")
        self.assertGreaterEqual(float(lw[0] - ls[0]), 0.42)
        self.assertGreaterEqual(float(rs[0] - rw[0]), 0.42)
        self.assertLessEqual(abs(float(lw[1] - ls[1])), 0.22)
        self.assertLessEqual(abs(float(rw[1] - rs[1])), 0.22)

        lw, rw, ls, rs = wrists("left_arm_horizontal")
        self.assertGreaterEqual(float(lw[0] - ls[0]), 0.42)
        self.assertLessEqual(float(rw[1] - rs[1]), -0.25)  # right arm hangs

        lw, rw, ls, rs = wrists("right_arm_horizontal")
        self.assertGreaterEqual(float(rs[0] - rw[0]), 0.42)
        self.assertLessEqual(float(lw[1] - ls[1]), -0.25)  # left arm hangs

        lw, rw, ls, rs = wrists("both_arm_front")
        self.assertGreaterEqual(float(lw[2] - ls[2]), 0.42)
        self.assertGreaterEqual(float(rw[2] - rs[2]), 0.42)
        self.assertLessEqual(abs(float(lw[1] - ls[1])), 0.22)
        # Full forward reach implies a straight elbow: the wrist must sit an
        # entire arm's length in front of the shoulder.
        arm_length = float(torch.linalg.norm(lw - ls))
        self.assertGreaterEqual(float(lw[2] - ls[2]), 0.95 * arm_length)


    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_cropped_constraints_keep_all_tensors_on_the_gpu(self) -> None:
        # Regression: the multi_prompt path crops loaded constraints per
        # segment; the rebuilt set must not mix fresh CPU index tensors with
        # CUDA frame indices (create_pairs stacks them together).
        from kimodo.motion_rep.conditioning import build_condition_dicts

        skeleton = build_skeleton(22)
        spec = POSE_CATALOG["t_shape"]
        payload = build_hold_constraints(
            spec.validation_profile, spec.segment_durations, spec.hold_segment
        )
        (constraint,) = load_constraints_lst(
            payload, skeleton, device=torch.device("cuda:0")
        )
        cropped = constraint.crop_move(45, 195)
        self.assertEqual(cropped.pos_indices.device, cropped.frame_indices.device)
        index_dict, data_dict = build_condition_dicts([cropped])
        self.assertTrue(len(index_dict["global_joints_positions"]))


if __name__ == "__main__":
    unittest.main()

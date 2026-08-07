# SPDX-License-Identifier: Apache-2.0
"""Hold keyframe constraints for the DRAI pose classes.

Text guidance alone drifts: single-arm holds creep above shoulder height (a V
rather than a T) and forward holds bend at the elbow. These builders author
explicit ``end-effector`` keyframes over the transition-free hold segment so
the diffusion model inpaints the raise and lower naturally but the hold lands
on the exact wrist targets.

The smplx22 rest pose (identity local rotations) is a T-pose, so every target
is a small axis-angle edit at one or both shoulders. Constraints are stored in
the documented JSON schema (axis-angle ``local_joints_rot`` + hip
``root_positions``); forward kinematics happens in the backend at load time,
so authoring needs no torch.
"""

from __future__ import annotations

import math
from typing import Sequence

from kimodo.skeleton.definitions import SMPLXSkeleton22

_BONE_ORDER = [name for name, _ in SMPLXSkeleton22.bone_order_names_with_parents]
_BONE_INDEX = {name: index for index, name in enumerate(_BONE_ORDER)}

# Canonical standing hip height (meters); the constraint machinery treats it
# as one more inpainted observation, so a small mismatch with the generated
# body is absorbed by the diffusion model.
_STANDING_HIP_HEIGHT_M = 0.95

_DOWN = math.radians(75.0)  # relaxed hanging arm, slightly off the torso
_FRONT = math.radians(90.0)

# validation_profile -> {joint: axis-angle}. Rotating a shoulder moves its
# whole chain; identity keeps the rest-pose T arm with a straight elbow.
_ARM_TARGETS: dict[str, dict[str, tuple[float, float, float]]] = {
    "t_shape_pose": {},
    "left_arm_horizontal_pose": {"right_shoulder": (0.0, 0.0, _DOWN)},
    "right_arm_horizontal_pose": {"left_shoulder": (0.0, 0.0, -_DOWN)},
    "both_arms_front_pose": {
        "left_shoulder": (0.0, -_FRONT, 0.0),
        "right_shoulder": (0.0, _FRONT, 0.0),
    },
}


def hold_keyframe_indices(
    segment_durations: Sequence[float],
    hold_segment: int,
    *,
    fps: float = 30.0,
    margin_seconds: float = 0.25,
    stride_seconds: float = 0.5,
) -> list[int]:
    """Timeline frames to pin, inside the margin-trimmed hold segment.

    Frame arithmetic mirrors ``gen.py`` ``segments_from_spec`` (truncating
    ``int(duration * fps)`` per segment); the model crops the global timeline
    indices per segment in ``--multi_prompt`` mode.
    """

    segment_frames = [int(duration * fps) for duration in segment_durations]
    start = sum(segment_frames[:hold_segment])
    stop = start + segment_frames[hold_segment]
    margin = int(round(margin_seconds * fps))
    stride = max(1, int(round(stride_seconds * fps)))
    first, last = start + margin, stop - margin - 1
    if last < first:
        raise ValueError("hold segment is too short for keyframe constraints")
    indices = list(range(first, last + 1, stride))
    if indices[-1] != last:
        indices.append(last)
    return indices


def build_hold_constraints(
    validation_profile: str,
    segment_durations: Sequence[float],
    hold_segment: int | None,
    *,
    fps: float = 30.0,
) -> list[dict] | None:
    """Return JSON-ready constraint dicts for a segmented pose class.

    Returns None for profiles without an arm target or clips without a
    declared hold (activities, gestures, ``stand_still``).
    """

    targets = _ARM_TARGETS.get(validation_profile)
    if targets is None or not segment_durations or hold_segment is None:
        return None
    frame_indices = hold_keyframe_indices(segment_durations, hold_segment, fps=fps)
    rotations = [[0.0, 0.0, 0.0] for _ in _BONE_ORDER]
    for joint, axis_angle in targets.items():
        rotations[_BONE_INDEX[joint]] = list(axis_angle)
    count = len(frame_indices)
    return [
        {
            "type": "end-effector",
            "joint_names": ["LeftHand", "RightHand"],
            "frame_indices": frame_indices,
            "local_joints_rot": [rotations] * count,
            "root_positions": [[0.0, _STANDING_HIP_HEIGHT_M, 0.0]] * count,
            "smooth_root_2d": [[0.0, 0.0]] * count,
        }
    ]

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def neutral_smpl22(frames: int = 90) -> np.ndarray:
    """Return a simple Y-up, +Z-facing SMPL-22 stick figure."""

    pose = np.zeros((22, 3), dtype=np.float64)
    pose[0] = (0.00, 1.00, 0.00)
    pose[1] = (0.10, 0.95, 0.00)
    pose[2] = (-0.10, 0.95, 0.00)
    pose[3] = (0.00, 1.12, 0.00)
    pose[4] = (0.10, 0.55, 0.00)
    pose[5] = (-0.10, 0.55, 0.00)
    pose[6] = (0.00, 1.30, 0.00)
    pose[7] = (0.10, 0.10, 0.00)
    pose[8] = (-0.10, 0.10, 0.00)
    pose[9] = (0.00, 1.45, 0.00)
    pose[10] = (0.10, 0.00, 0.12)
    pose[11] = (-0.10, 0.00, 0.12)
    pose[12] = (0.00, 1.58, 0.00)
    pose[13] = (0.10, 1.50, 0.00)
    pose[14] = (-0.10, 1.50, 0.00)
    pose[15] = (0.00, 1.78, 0.00)
    pose[16] = (0.22, 1.48, 0.00)
    pose[17] = (-0.22, 1.48, 0.00)
    pose[18] = (0.45, 1.30, 0.02)
    pose[19] = (-0.45, 1.30, 0.02)
    pose[20] = (0.62, 1.18, 0.05)
    pose[21] = (-0.62, 1.18, 0.05)
    return np.repeat(pose[None], frames, axis=0)


def gesture_joints(profile: str, frames: int = 90) -> np.ndarray:
    """Create an idealized right, full-arm DI-Gesture trajectory."""

    joints = neutral_smpl22(frames)
    phase = np.linspace(0.0, 1.0, frames)
    pulse = np.sin(np.pi * phase) ** 2
    shoulder = joints[:, 17].copy()
    upper_arm_m = 0.23
    full_arm_m = 0.45
    if profile == "push":
        angle = 0.5 * np.pi * pulse
        direction = np.column_stack((-np.cos(angle), np.zeros(frames), np.sin(angle)))
    elif profile == "pull":
        angle = 0.5 * np.pi * (1.0 - phase)
        direction = np.column_stack((-np.cos(angle), np.zeros(frames), np.sin(angle)))
    elif profile == "left_swipe":
        angle = np.pi * pulse
        direction = np.column_stack((-np.cos(angle), np.zeros(frames), np.sin(angle)))
    elif profile == "right_swipe":
        angle = np.pi * (1.0 - pulse)
        direction = np.column_stack((-np.cos(angle), np.zeros(frames), np.sin(angle)))
    elif profile in {"clockwise", "anticlockwise"}:
        turn = -1.0 if profile == "clockwise" else 1.0
        angle = np.pi + turn * 2.0 * np.pi * phase
        direction = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(frames)))
    else:
        raise ValueError(profile)
    joints[:, 19] = shoulder + upper_arm_m * direction
    joints[:, 21] = shoulder + full_arm_m * direction
    return joints


def pose_hold_joints(
    profile: str,
    frames: int = 240,
    *,
    transition_fraction: float = 0.2,
) -> np.ndarray:
    """Raise one or both arms, hold the pose, and lower them again.

    The arm stays on a shoulder-centered ray with constant elbow/wrist radii,
    so bone lengths never drift while the direction blends from hanging down
    to the class target.
    """

    targets = {
        "stand_still_pose": {},
        "t_shape_pose": {16: (1.0, 0.0, 0.0), 17: (-1.0, 0.0, 0.0)},
        "left_arm_horizontal_pose": {16: (1.0, 0.0, 0.0)},
        "right_arm_horizontal_pose": {17: (-1.0, 0.0, 0.0)},
        "both_arms_front_pose": {16: (0.0, 0.0, 1.0), 17: (0.0, 0.0, 1.0)},
    }[profile]
    joints = neutral_smpl22(frames)
    phase = np.linspace(0.0, 1.0, frames)
    ramp = np.clip(np.minimum(phase, 1.0 - phase) / transition_fraction, 0.0, 1.0)
    down = np.array((0.0, -1.0, 0.0))
    for shoulder_index, target in targets.items():
        elbow_index, wrist_index = shoulder_index + 2, shoulder_index + 4
        direction = (1.0 - ramp[:, None]) * down + ramp[:, None] * np.asarray(target)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        shoulder = joints[:, shoulder_index]
        joints[:, elbow_index] = shoulder + 0.26 * direction
        joints[:, wrist_index] = shoulder + 0.50 * direction
    return joints


def save_motion_bank(
    root: Path,
    *,
    key: str = "PH",
    profile: str = "push",
    count: int = 1,
    with_amass: bool = False,
    with_contacts: bool = True,
    joints: np.ndarray | None = None,
    extra_metadata: dict | None = None,
) -> None:
    manifest = {}
    for index in range(count):
        motion_id = f"{key}__p00__s{index:02d}"
        relative = Path(key) / f"{motion_id}.npz"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if joints is None:
            joints = gesture_joints(profile)
        arrays = {"posed_joints": joints.astype(np.float32)}
        if with_contacts:
            arrays["foot_contacts"] = np.ones((len(joints), 4), dtype=bool)
        np.savez_compressed(path, **arrays)
        amass_relative = None
        if with_amass:
            amass_relative = Path(key) / f"{motion_id}_amass.npz"
            np.savez_compressed(
                root / amass_relative,
                trans=np.zeros((len(joints), 3), dtype=np.float32),
                poses=np.zeros((len(joints), 165), dtype=np.float32),
                betas=np.zeros(16, dtype=np.float32),
                gender=np.array("neutral"),
                mocap_frame_rate=np.array(30.0, dtype=np.float32),
            )
        manifest[str(relative.with_suffix(""))] = {
            "motion_key": key,
            "validation_profile": profile,
            "prompt": f"synthetic {profile}",
            "kimodo_npz": str(relative),
            "amass_npz": None if amass_relative is None else str(amass_relative),
            **(extra_metadata or {}),
        }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

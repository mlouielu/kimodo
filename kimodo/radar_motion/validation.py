# SPDX-License-Identifier: Apache-2.0
"""Kinematic correctness, radar suitability, and diversity audit.

The audit intentionally operates on Kimodo's plain ``posed_joints`` output.
It therefore runs before SMPL-X skinning and before expensive RF rendering.
The semantic checks are transparent heuristics, not an action-recognition
ground truth; questionable clips are marked ``review`` and shown in the QA
video rather than silently accepted.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from .catalog import MOTION_CATALOG

DEFAULT_FPS = 30.0
DEFAULT_ALIAS_SPEED_MPS = 2.5
SMPL22 = {
    "pelvis": 0,
    "left_hip": 1,
    "right_hip": 2,
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "left_foot": 10,
    "right_foot": 11,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
}
SMPL22_BONES = (
    (0, 1),
    (1, 4),
    (4, 7),
    (7, 10),
    (0, 2),
    (2, 5),
    (5, 8),
    (8, 11),
    (0, 3),
    (3, 6),
    (6, 9),
    (9, 12),
    (12, 15),
    (9, 13),
    (13, 16),
    (16, 18),
    (18, 20),
    (9, 14),
    (14, 17),
    (17, 19),
    (19, 21),
)


@dataclass(frozen=True)
class MotionRecord:
    motion_id: str
    motion_key: str
    npz_path: Path
    amass_path: Path | None
    prompt: str | None
    validation_profile: str


@dataclass(frozen=True)
class Criterion:
    name: str
    value: float
    operator: str
    threshold: float
    passed: bool
    required: bool = True


def _sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _joint_angle(
    joints: np.ndarray, proximal: int, center: int, distal: int
) -> np.ndarray:
    first = joints[:, proximal] - joints[:, center]
    second = joints[:, distal] - joints[:, center]
    denominator = (np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)).clip(
        1e-8
    )
    cosine = np.einsum("ti,ti->t", first, second) / denominator
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _path_length(values: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(values, axis=0), axis=1).sum())


def _resample(values: np.ndarray, frames: int) -> np.ndarray:
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, frames)
    if values.ndim == 1:
        return np.interp(target, source, values)
    return np.column_stack(
        [
            np.interp(target, source, values[:, index])
            for index in range(values.shape[1])
        ]
    )


def _body_coordinates(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-frame anatomical left/up/forward axes in world coordinates."""

    left = joints[:, SMPL22["left_hip"]] - joints[:, SMPL22["right_hip"]]
    left[:, 1] = 0.0
    left /= np.linalg.norm(left, axis=1, keepdims=True).clip(1e-8)
    up = np.zeros_like(left)
    up[:, 1] = 1.0
    forward = np.cross(left, up)
    forward /= np.linalg.norm(forward, axis=1, keepdims=True).clip(1e-8)
    return left, up, forward


def body_relative_joints(joints: np.ndarray) -> np.ndarray:
    pelvis = joints[:, [SMPL22["pelvis"]]]
    relative = joints - pelvis
    left, up, forward = _body_coordinates(joints)
    return np.stack(
        [
            np.einsum("tjc,tc->tj", relative, left),
            np.einsum("tjc,tc->tj", relative, up),
            np.einsum("tjc,tc->tj", relative, forward),
        ],
        axis=2,
    )


def _moving_segment(values: np.ndarray, fps: float) -> slice:
    speed = np.linalg.norm(np.diff(values, axis=0), axis=1) * fps
    if not np.any(speed > 0.0):
        return slice(0, len(values))
    threshold = max(0.04, 0.15 * float(speed.max()))
    active = np.flatnonzero(speed >= threshold)
    if len(active) == 0:
        return slice(0, len(values))
    return slice(max(0, int(active[0]) - 1), min(len(values), int(active[-1]) + 2))


def _signed_excursion(values: np.ndarray) -> float:
    count = max(1, len(values) // 10)
    baseline = float(np.median(values[:count]))
    excursion = values - baseline
    index = int(np.argmax(np.abs(excursion)))
    return float(excursion[index])


def _signed_loop_area(horizontal: np.ndarray, vertical: np.ndarray) -> float:
    if len(horizontal) < 3:
        return 0.0
    x = np.concatenate([horizontal, horizontal[:1]])
    y = np.concatenate([vertical, vertical[:1]])
    return float(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def _dominant_frequency(signal: np.ndarray, fps: float) -> float:
    centered = np.asarray(signal, dtype=np.float64) - float(np.mean(signal))
    frequencies = np.fft.rfftfreq(len(centered), d=1.0 / fps)
    amplitude = np.abs(np.fft.rfft(centered))
    valid = (frequencies >= 0.2) & (frequencies <= 5.0)
    if not np.any(valid) or float(amplitude[valid].max()) <= 1e-10:
        return 0.0
    indices = np.flatnonzero(valid)
    return float(frequencies[indices[np.argmax(amplitude[valid])]])


def motion_metrics(
    joints: np.ndarray,
    *,
    foot_contacts: np.ndarray | None,
    fps: float,
    alias_speed_mps: float,
) -> tuple[dict[str, float], np.ndarray]:
    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[1:] != (22, 3):
        raise ValueError(f"expected posed_joints [T,22,3], received {joints.shape}")
    if len(joints) < 3 or not np.isfinite(joints).all():
        raise ValueError("posed_joints must contain at least three finite frames")

    relative = body_relative_joints(joints)
    _, _, body_forward = _body_coordinates(joints)
    body_heading = np.unwrap(np.arctan2(body_forward[:, 0], body_forward[:, 2]))
    velocity = np.linalg.norm(np.diff(joints, axis=0), axis=2) * fps
    bone_lengths = np.stack(
        [
            np.linalg.norm(joints[:, child] - joints[:, parent], axis=1)
            for parent, child in SMPL22_BONES
        ],
        axis=1,
    )
    mean_bone_lengths = bone_lengths.mean(axis=0)
    bone_length_relative_drift = np.ptp(bone_lengths, axis=0) / np.maximum(
        mean_bone_lengths, 1e-8
    )
    pelvis = joints[:, SMPL22["pelvis"]]
    horizontal_span = float(np.hypot(np.ptp(pelvis[:, 0]), np.ptp(pelvis[:, 2])))

    left_elbow = _joint_angle(
        joints,
        SMPL22["left_shoulder"],
        SMPL22["left_elbow"],
        SMPL22["left_wrist"],
    )
    right_elbow = _joint_angle(
        joints,
        SMPL22["right_shoulder"],
        SMPL22["right_elbow"],
        SMPL22["right_wrist"],
    )
    left_knee = _joint_angle(
        joints,
        SMPL22["left_hip"],
        SMPL22["left_knee"],
        SMPL22["left_ankle"],
    )
    right_knee = _joint_angle(
        joints,
        SMPL22["right_hip"],
        SMPL22["right_knee"],
        SMPL22["right_ankle"],
    )
    foot_width = np.abs(
        relative[:, SMPL22["left_foot"], 0] - relative[:, SMPL22["right_foot"], 0]
    )
    wrist_height = 0.5 * (
        relative[:, SMPL22["left_wrist"], 1] + relative[:, SMPL22["right_wrist"], 1]
    )
    left_wrist = relative[:, SMPL22["left_wrist"]]
    right_wrist = relative[:, SMPL22["right_wrist"]]
    left_elbow_pos = relative[:, SMPL22["left_elbow"]]
    right_elbow_pos = relative[:, SMPL22["right_elbow"]]
    left_shoulder = relative[:, SMPL22["left_shoulder"]]
    right_shoulder = relative[:, SMPL22["right_shoulder"]]
    right_segment = _moving_segment(right_wrist, fps)
    gesture_wrist = right_wrist[right_segment]

    airborne_fraction = float("nan")
    contact_foot_speed_p95 = float("nan")
    if foot_contacts is not None:
        contacts = np.asarray(foot_contacts)
        if contacts.shape == (len(joints), 4):
            contacts = contacts.astype(bool)
            airborne_fraction = float(np.mean(~contacts.any(axis=1)))
            left_contact = contacts[:-1, :2].any(axis=1) & contacts[1:, :2].any(axis=1)
            right_contact = contacts[:-1, 2:].any(axis=1) & contacts[1:, 2:].any(axis=1)
            planted_speeds = np.concatenate(
                [
                    velocity[left_contact, SMPL22["left_foot"]],
                    velocity[right_contact, SMPL22["right_foot"]],
                ]
            )
            if len(planted_speeds):
                contact_foot_speed_p95 = float(np.percentile(planted_speeds, 95))

    foot_arm_correlation = 0.0
    if np.std(foot_width) > 1e-8 and np.std(wrist_height) > 1e-8:
        foot_arm_correlation = float(np.corrcoef(foot_width, wrist_height)[0, 1])

    metrics = {
        "frames": float(len(joints)),
        "duration_seconds": float(len(joints) / fps),
        "root_horizontal_span_m": horizontal_span,
        "root_vertical_span_m": float(np.ptp(pelvis[:, 1])),
        "body_yaw_span_deg": float(np.degrees(np.ptp(body_heading))),
        "median_body_height_m": float(np.median(np.ptp(joints[:, :, 1], axis=1))),
        "max_bone_length_relative_drift": float(bone_length_relative_drift.max()),
        "peak_joint_speed_mps": float(velocity.max()),
        "speed_exceedance_fraction": float(
            np.mean(velocity.max(axis=1) > alias_speed_mps)
        ),
        "mean_body_speed_mps": float(velocity.mean()),
        "mean_arm_speed_mps": float(velocity[:, 16:22].mean()),
        "mean_leg_speed_mps": float(velocity[:, 1:12].mean()),
        "left_wrist_path_m": _path_length(left_wrist),
        "right_wrist_path_m": _path_length(right_wrist),
        "left_elbow_path_m": _path_length(left_elbow_pos),
        "right_elbow_path_m": _path_length(right_elbow_pos),
        "left_shoulder_path_m": _path_length(left_shoulder),
        "right_shoulder_path_m": _path_length(right_shoulder),
        "left_wrist_forward_span_m": float(np.ptp(left_wrist[:, 2])),
        "right_wrist_forward_span_m": float(np.ptp(right_wrist[:, 2])),
        "right_wrist_lateral_span_m": float(np.ptp(right_wrist[:, 0])),
        "right_wrist_vertical_span_m": float(np.ptp(right_wrist[:, 1])),
        "right_wrist_forward_excursion_m": _signed_excursion(gesture_wrist[:, 2]),
        "right_wrist_lateral_excursion_m": _signed_excursion(gesture_wrist[:, 0]),
        "right_wrist_loop_area_m2": _signed_loop_area(
            gesture_wrist[:, 0], gesture_wrist[:, 1]
        ),
        "foot_width_span_m": float(np.ptp(foot_width)),
        "wrist_height_span_m": float(np.ptp(wrist_height)),
        "foot_arm_correlation": foot_arm_correlation,
        "left_elbow_angle_span_deg": float(np.ptp(left_elbow)),
        "right_elbow_angle_span_deg": float(np.ptp(right_elbow)),
        "left_knee_angle_span_deg": float(np.ptp(left_knee)),
        "right_knee_angle_span_deg": float(np.ptp(right_knee)),
        "airborne_fraction": airborne_fraction,
        "contact_foot_speed_p95_mps": contact_foot_speed_p95,
        "dominant_motion_frequency_hz": _dominant_frequency(
            wrist_height + pelvis[:, 1], fps
        ),
    }

    signal = np.column_stack(
        [
            pelvis[:, 1],
            foot_width,
            wrist_height,
            left_wrist,
            right_wrist,
            left_elbow_pos,
            right_elbow_pos,
            left_elbow,
            right_elbow,
            left_knee,
            right_knee,
        ]
    )
    return metrics, signal


def _criterion(
    name: str,
    value: float,
    operator: str,
    threshold: float,
    *,
    required: bool = True,
) -> Criterion:
    operations: dict[str, Callable[[float, float], bool]] = {
        ">=": lambda left, right: left >= right,
        "<=": lambda left, right: left <= right,
        ">": lambda left, right: left > right,
        "<": lambda left, right: left < right,
    }
    if operator not in operations:
        raise ValueError(f"unsupported criterion operator {operator}")
    passed = bool(np.isfinite(value) and operations[operator](value, threshold))
    return Criterion(name, float(value), operator, float(threshold), passed, required)


def semantic_criteria(profile: str, metrics: Mapping[str, float]) -> list[Criterion]:
    gesture_profiles = {
        "push",
        "pull",
        "left_swipe",
        "right_swipe",
        "clockwise",
        "anticlockwise",
    }
    c: list[Criterion] = [
        _criterion(
            "stable_skeleton",
            metrics["max_bone_length_relative_drift"],
            "<=",
            0.01,
        ),
        _criterion(
            "plausible_minimum_body_scale",
            metrics["median_body_height_m"],
            ">=",
            1.0,
        ),
        _criterion(
            "plausible_maximum_body_scale",
            metrics["median_body_height_m"],
            "<=",
            2.3,
        ),
        _criterion(
            "same_spot",
            metrics["root_horizontal_span_m"],
            "<=",
            0.35 if profile not in gesture_profiles else 0.25,
        ),
    ]
    if np.isfinite(metrics["contact_foot_speed_p95_mps"]):
        c.append(
            _criterion(
                "low_contact_foot_skate",
                metrics["contact_foot_speed_p95_mps"],
                "<=",
                0.25,
                required=False,
            )
        )
    if profile in gesture_profiles:
        c += [
            _criterion(
                "observable_arm_motion", metrics["mean_arm_speed_mps"], ">=", 0.04
            ),
            _criterion("keeps_facing_radar", metrics["body_yaw_span_deg"], "<=", 35.0),
        ]
    else:
        c.append(
            _criterion("observable_motion", metrics["mean_body_speed_mps"], ">=", 0.08)
        )
    if profile == "jump":
        c += [
            _criterion(
                "vertical_root_motion", metrics["root_vertical_span_m"], ">=", 0.08
            ),
            _criterion("leg_motion", metrics["mean_leg_speed_mps"], ">=", 0.20),
            _criterion("not_jumping_jack", metrics["foot_width_span_m"], "<=", 0.28),
        ]
        if np.isfinite(metrics["airborne_fraction"]):
            c.append(
                _criterion(
                    "feet_leave_ground", metrics["airborne_fraction"], ">=", 0.02
                )
            )
    elif profile == "squat":
        c += [
            _criterion("squat_depth", metrics["root_vertical_span_m"], ">=", 0.13),
            _criterion(
                "knee_flexion",
                0.5
                * (
                    metrics["left_knee_angle_span_deg"]
                    + metrics["right_knee_angle_span_deg"]
                ),
                ">=",
                35.0,
            ),
            _criterion(
                "feet_remain_width_stable", metrics["foot_width_span_m"], "<=", 0.22
            ),
        ]
        if np.isfinite(metrics["airborne_fraction"]):
            c.append(
                _criterion(
                    "feet_stay_grounded", metrics["airborne_fraction"], "<=", 0.20
                )
            )
    elif profile == "jack":
        c += [
            _criterion(
                "arms_raise_over_cycle", metrics["wrist_height_span_m"], ">=", 0.35
            ),
            _criterion(
                "feet_spread_over_cycle", metrics["foot_width_span_m"], ">=", 0.22
            ),
            _criterion(
                "arm_foot_coordination", metrics["foot_arm_correlation"], ">=", 0.35
            ),
        ]
    elif profile == "boxing":
        c += [
            _criterion("fast_arms", metrics["mean_arm_speed_mps"], ">=", 0.35),
            _criterion(
                "left_arm_punch_reach", metrics["left_wrist_forward_span_m"], ">=", 0.18
            ),
            _criterion(
                "right_arm_punch_reach",
                metrics["right_wrist_forward_span_m"],
                ">=",
                0.18,
            ),
            _criterion("left_full_arm", metrics["left_elbow_path_m"], ">=", 0.20),
            _criterion("right_full_arm", metrics["right_elbow_path_m"], ">=", 0.20),
        ]
    elif profile in gesture_profiles:
        c += [
            _criterion("right_hand_travel", metrics["right_wrist_path_m"], ">=", 0.35),
            _criterion(
                "right_elbow_participates", metrics["right_elbow_path_m"], ">=", 0.15
            ),
        ]
        if profile == "push":
            c.append(
                _criterion(
                    "forward_push_direction",
                    metrics["right_wrist_forward_excursion_m"],
                    ">=",
                    0.16,
                )
            )
        elif profile == "pull":
            c.append(
                _criterion(
                    "backward_pull_direction",
                    metrics["right_wrist_forward_excursion_m"],
                    "<=",
                    -0.16,
                )
            )
        elif profile == "left_swipe":
            c.append(
                _criterion(
                    "left_swipe_direction",
                    metrics["right_wrist_lateral_excursion_m"],
                    ">=",
                    0.20,
                )
            )
        elif profile == "right_swipe":
            c.append(
                _criterion(
                    "right_swipe_direction",
                    metrics["right_wrist_lateral_excursion_m"],
                    "<=",
                    -0.20,
                )
            )
        else:
            c += [
                _criterion(
                    "circular_horizontal_span",
                    metrics["right_wrist_lateral_span_m"],
                    ">=",
                    0.20,
                ),
                _criterion(
                    "circular_vertical_span",
                    metrics["right_wrist_vertical_span_m"],
                    ">=",
                    0.20,
                ),
            ]
            if profile == "clockwise":
                c.append(
                    _criterion(
                        "clockwise_direction_from_radar",
                        metrics["right_wrist_loop_area_m2"],
                        "<=",
                        -0.008,
                    )
                )
            else:
                c.append(
                    _criterion(
                        "anticlockwise_direction_from_radar",
                        metrics["right_wrist_loop_area_m2"],
                        ">=",
                        0.008,
                    )
                )
    elif profile == "generic_stationary":
        c.append(
            _criterion("limb_observability", metrics["mean_arm_speed_mps"], ">=", 0.12)
        )
    return c


def _radar_score(metrics: Mapping[str, float]) -> float:
    stationary = np.clip(1.0 - metrics["root_horizontal_span_m"] / 0.6, 0.0, 1.0)
    observable = np.clip(metrics["mean_body_speed_mps"] / 0.45, 0.0, 1.0)
    arm = np.clip(metrics["mean_arm_speed_mps"] / 0.8, 0.0, 1.0)
    alias_balance = np.clip(1.0 - metrics["speed_exceedance_fraction"] / 0.8, 0.0, 1.0)
    return float(
        100.0
        * (0.38 * stationary + 0.27 * observable + 0.20 * arm + 0.15 * alias_balance)
    )


def _load_motion(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as archive:
        if "posed_joints" not in archive.files:
            raise ValueError(f"{path} has no posed_joints")
        joints = np.asarray(archive["posed_joints"], dtype=np.float64)
        contacts = (
            np.asarray(archive["foot_contacts"])
            if "foot_contacts" in archive.files
            else None
        )
    return joints, contacts


def discover_motion_records(root: Path) -> list[MotionRecord]:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    records: list[MotionRecord] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for stem, metadata in sorted(manifest.items()):
            relative = metadata.get("kimodo_npz") or f"{stem}.npz"
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(f"manifest motion is missing: {path}")
            amass_relative = metadata.get("amass_npz")
            amass = (
                root / amass_relative
                if amass_relative
                else path.with_name(f"{path.stem}_amass.npz")
            )
            spec = MOTION_CATALOG.get(path.parent.name)
            validation_profile = metadata.get("validation_profile")
            if not validation_profile:
                validation_profile = (
                    spec.validation_profile if spec else "generic_stationary"
                )
            records.append(
                MotionRecord(
                    motion_id=path.stem,
                    motion_key=str(metadata.get("motion_key") or path.parent.name),
                    npz_path=path,
                    amass_path=amass if amass.is_file() else None,
                    prompt=metadata.get("prompt"),
                    validation_profile=str(validation_profile),
                )
            )
        return records

    for path in sorted(root.rglob("*.npz")):
        if path.name.endswith(("_amass.npz", "_mesh.npz")):
            continue
        key = path.parent.name
        spec = MOTION_CATALOG.get(key)
        amass = path.with_name(f"{path.stem}_amass.npz")
        records.append(
            MotionRecord(
                motion_id=path.stem,
                motion_key=key,
                npz_path=path,
                amass_path=amass if amass.is_file() else None,
                prompt=None,
                validation_profile=(
                    spec.validation_profile if spec else "generic_stationary"
                ),
            )
        )
    return records


def audit_record(
    record: MotionRecord,
    *,
    root: Path,
    fps: float,
    alias_speed_mps: float,
    require_amass: bool,
) -> tuple[dict, np.ndarray]:
    joints, contacts = _load_motion(record.npz_path)
    metrics, signal = motion_metrics(
        joints,
        foot_contacts=contacts,
        fps=fps,
        alias_speed_mps=alias_speed_mps,
    )
    criteria = semantic_criteria(record.validation_profile, metrics)
    required = [criterion for criterion in criteria if criterion.required]
    semantic_score = (
        100.0 * sum(item.passed for item in required) / max(len(required), 1)
    )
    radar_score = _radar_score(metrics)
    failures = [item.name for item in required if not item.passed]
    warnings = [item.name for item in criteria if not item.required and not item.passed]
    if require_amass and record.amass_path is None:
        failures.append("missing_amass_export")
    if metrics["speed_exceedance_fraction"] > 0.35:
        warnings.append("high_radar_alias_risk")
    if failures:
        status = "fail"
    elif warnings or semantic_score < 100.0:
        status = "review"
    else:
        status = "pass"
    quality_score = 0.65 * semantic_score + 0.35 * radar_score
    serializable_metrics = {
        name: (float(value) if np.isfinite(value) else None)
        for name, value in metrics.items()
    }
    result = {
        "motion_id": record.motion_id,
        "motion_key": record.motion_key,
        "validation_profile": record.validation_profile,
        "status": status,
        "semantic_score": float(semantic_score),
        "radar_suitability_score": radar_score,
        "quality_score": float(quality_score),
        "failures": failures,
        "warnings": warnings,
        "criteria": [asdict(item) for item in criteria],
        "metrics": serializable_metrics,
        "prompt": record.prompt,
        "npz": str(record.npz_path.relative_to(root)),
        "amass": (
            None
            if record.amass_path is None
            else str(record.amass_path.relative_to(root))
        ),
        "posed_joints_sha256": _sha256_array(joints),
    }
    return result, signal


def shift_invariant_similarity(
    first: np.ndarray,
    second: np.ndarray,
    *,
    periodic: bool,
    max_shift_fraction: float = 0.25,
    frames: int = 90,
) -> float:
    first = _resample(first, frames)
    second = _resample(second, frames)
    combined = np.concatenate([first, second], axis=0)
    scale = combined.std(axis=0)
    retained = scale > 1e-7
    if not np.any(retained):
        return 1.0
    first = first[:, retained]
    second = second[:, retained]
    first = (first - first.mean(axis=0)) / scale[retained]
    second = (second - second.mean(axis=0)) / scale[retained]
    shifts = (
        range(-int(frames * max_shift_fraction), int(frames * max_shift_fraction) + 1)
        if periodic
        else (0,)
    )
    best = -1.0
    for shift in shifts:
        shifted = np.roll(second, shift, axis=0)
        denominator = np.linalg.norm(first) * np.linalg.norm(shifted)
        similarity = float(np.sum(first * shifted) / max(denominator, 1e-12))
        best = max(best, similarity)
    return float(np.clip(best, -1.0, 1.0))


def _periodic_for_key(key: str) -> bool:
    spec = MOTION_CATALOG.get(key)
    return bool(spec and spec.periodic)


def rank_diverse_records(
    rows: list[dict],
    signals: Mapping[str, np.ndarray],
    *,
    select_count: int,
) -> tuple[list[dict], list[dict]]:
    if not rows:
        return [], []
    pairwise = []
    similarity: dict[tuple[str, str], float] = {}
    periodic = _periodic_for_key(rows[0]["motion_key"])
    for first, second in itertools.combinations(rows, 2):
        value = shift_invariant_similarity(
            signals[first["motion_id"]],
            signals[second["motion_id"]],
            periodic=periodic,
        )
        key = tuple(sorted((first["motion_id"], second["motion_id"])))
        similarity[key] = value
        pairwise.append(
            {
                "first": key[0],
                "second": key[1],
                "similarity": value,
                "distance": 1.0 - value,
            }
        )

    eligible = [row for row in rows if row["status"] != "fail"]
    if not eligible:
        for row in rows:
            row["selected"] = False
        return [], sorted(pairwise, key=lambda item: item["similarity"], reverse=True)

    selected = [max(eligible, key=lambda row: row["quality_score"])]
    remaining = [row for row in eligible if row is not selected[0]]
    while remaining and len(selected) < select_count:

        def selection_score(row: dict) -> float:
            minimum_distance = min(
                1.0 - similarity[tuple(sorted((row["motion_id"], chosen["motion_id"])))]
                for chosen in selected
            )
            return 0.75 * minimum_distance + 0.25 * row["quality_score"] / 100.0

        choice = max(remaining, key=selection_score)
        selected.append(choice)
        remaining.remove(choice)

    selected_ids = {row["motion_id"] for row in selected}
    for index, row in enumerate(selected, start=1):
        row["diversity_selection_rank"] = index
    for row in rows:
        row["selected"] = row["motion_id"] in selected_ids
        if selected and not row["selected"]:
            row["maximum_similarity_to_selected"] = max(
                similarity.get(
                    tuple(sorted((row["motion_id"], chosen["motion_id"]))),
                    1.0 if row["motion_id"] == chosen["motion_id"] else -1.0,
                )
                for chosen in selected
            )
    return selected, sorted(pairwise, key=lambda item: item["similarity"], reverse=True)


def audit_motion_bank(
    root: Path,
    *,
    fps: float = DEFAULT_FPS,
    alias_speed_mps: float = DEFAULT_ALIAS_SPEED_MPS,
    select_per_class: int = 12,
    require_amass: bool = True,
) -> dict:
    if fps <= 0.0 or alias_speed_mps <= 0.0:
        raise ValueError("fps and alias_speed_mps must be positive")
    if select_per_class <= 0:
        raise ValueError("select_per_class must be positive")
    root = root.resolve()
    records = discover_motion_records(root)
    if not records:
        raise FileNotFoundError(f"no Kimodo motion NPZ files under {root}")
    by_key: dict[str, list[tuple[dict, np.ndarray]]] = {}
    for record in records:
        result, signal = audit_record(
            record,
            root=root,
            fps=fps,
            alias_speed_mps=alias_speed_mps,
            require_amass=require_amass,
        )
        by_key.setdefault(record.motion_key, []).append((result, signal))

    activities = {}
    for key, entries in sorted(by_key.items()):
        rows = [entry[0] for entry in entries]
        signals = {entry[0]["motion_id"]: entry[1] for entry in entries}
        selected, pairwise = rank_diverse_records(
            rows, signals, select_count=select_per_class
        )
        rows.sort(
            key=lambda row: (
                {"pass": 0, "review": 1, "fail": 2}[row["status"]],
                0 if row.get("selected", False) else 1,
                -row["quality_score"],
                row["motion_id"],
            )
        )
        activities[key] = {
            "count": len(rows),
            "status_counts": {
                status: sum(row["status"] == status for row in rows)
                for status in ("pass", "review", "fail")
            },
            "selected_motion_ids": [row["motion_id"] for row in selected],
            "records": rows,
            "pairwise_similarity": pairwise,
        }
    return {
        "format_version": 1,
        "root": str(root),
        "fps": fps,
        "alias_speed_mps": alias_speed_mps,
        "require_amass": require_amass,
        "selection": {
            "method": "quality-seeded farthest-point selection in body-relative kinematic signal space",
            "select_per_class": select_per_class,
            "independence_unit": "generated motion clip, never overlapping windows",
        },
        "scope": (
            "Kinematic pre-render QA. Passing is necessary but does not validate "
            "electromagnetic scattering or downstream radar utility."
        ),
        "activities": activities,
    }


def write_audit(report: Mapping, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "motion_key",
            "motion_id",
            "status",
            "selected",
            "diversity_selection_rank",
            "semantic_score",
            "radar_suitability_score",
            "quality_score",
            "root_horizontal_span_m",
            "root_vertical_span_m",
            "mean_arm_speed_mps",
            "peak_joint_speed_mps",
            "speed_exceedance_fraction",
            "max_bone_length_relative_drift",
            "contact_foot_speed_p95_mps",
            "failures",
            "warnings",
            "npz",
            "amass",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key, activity in report["activities"].items():
            for row in activity["records"]:
                metrics = row["metrics"]
                writer.writerow(
                    {
                        "motion_key": key,
                        "motion_id": row["motion_id"],
                        "status": row["status"],
                        "selected": row["selected"],
                        "diversity_selection_rank": row.get("diversity_selection_rank"),
                        "semantic_score": f"{row['semantic_score']:.4f}",
                        "radar_suitability_score": f"{row['radar_suitability_score']:.4f}",
                        "quality_score": f"{row['quality_score']:.4f}",
                        "root_horizontal_span_m": metrics["root_horizontal_span_m"],
                        "root_vertical_span_m": metrics["root_vertical_span_m"],
                        "mean_arm_speed_mps": metrics["mean_arm_speed_mps"],
                        "peak_joint_speed_mps": metrics["peak_joint_speed_mps"],
                        "speed_exceedance_fraction": metrics[
                            "speed_exceedance_fraction"
                        ],
                        "max_bone_length_relative_drift": metrics[
                            "max_bone_length_relative_drift"
                        ],
                        "contact_foot_speed_p95_mps": metrics[
                            "contact_foot_speed_p95_mps"
                        ],
                        "failures": ";".join(row["failures"]),
                        "warnings": ";".join(row["warnings"]),
                        "npz": row["npz"],
                        "amass": row["amass"],
                    }
                )


def legacy_screen(root: str | Path, fps: float = DEFAULT_FPS) -> list[dict]:
    """Return the old ``kimodo_pipeline.screen`` row shape for downstream scripts."""

    root_path = Path(root).resolve()
    report = audit_motion_bank(
        root_path,
        fps=fps,
        select_per_class=10_000,
        require_amass=True,
    )
    rows = []
    for key, activity in report["activities"].items():
        for row in activity["records"]:
            metrics = row["metrics"]
            rows.append(
                {
                    "frames": int(metrics["frames"]),
                    "peak": metrics["peak_joint_speed_mps"],
                    "alias_frac": metrics["speed_exceedance_fraction"],
                    "vspan": metrics["root_vertical_span_m"],
                    "lateral": metrics["root_horizontal_span_m"],
                    "mean_speed": metrics["mean_body_speed_mps"],
                    "limb_speed": metrics["mean_arm_speed_mps"],
                    "npz": str(root_path / row["npz"]),
                    "amass": (
                        None if row["amass"] is None else str(root_path / row["amass"])
                    ),
                    "activity": key,
                    "prompt": row["prompt"] or "?",
                    "PASS": row["status"] != "fail",
                }
            )
    rows.sort(key=lambda row: (row["activity"], -row["PASS"], -row["limb_speed"]))
    return rows

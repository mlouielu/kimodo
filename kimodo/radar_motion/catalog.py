# SPDX-License-Identifier: Apache-2.0
"""Curated, explicit motion definitions for radar-oriented generation.

The prompts intentionally describe observable *whole-arm* motion and a fixed
stance.  This is more reliable than asking a text-to-motion model for a terse
class label such as ``PH`` or ``jump`` and hoping it infers the acquisition
protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MotionKind = Literal["activity", "pose", "di_gesture", "corpus"]


@dataclass(frozen=True)
class MotionSpec:
    """One semantic motion class and its prompt variations.

    When ``segment_durations`` is set, each prompt is a period-separated
    timeline for the ``gen.py --multi_prompt`` backend and ``hold_segment``
    names the segment that contains the pose itself (without the raise and
    lower transitions), so downstream export can slice it out by frame.
    """

    key: str
    display_name: str
    kind: MotionKind
    duration_seconds: float
    prompts: tuple[str, ...]
    validation_profile: str
    periodic: bool = False
    convention: str | None = None
    segment_durations: tuple[float, ...] = ()
    hold_segment: int | None = None

    def __post_init__(self) -> None:
        if not self.key or not self.prompts:
            raise ValueError("motion specifications need a key and prompts")
        if self.duration_seconds <= 0.0:
            raise ValueError("motion duration must be positive")
        if not self.segment_durations:
            if self.hold_segment is not None:
                raise ValueError("hold_segment requires segment_durations")
            return
        if any(duration <= 0.0 for duration in self.segment_durations):
            raise ValueError("segment durations must be positive")
        if abs(sum(self.segment_durations) - self.duration_seconds) > 1e-6:
            raise ValueError("duration_seconds must equal the segment duration sum")
        if self.hold_segment is None or not 0 <= self.hold_segment < len(self.segment_durations):
            raise ValueError("segmented motions need a hold_segment index in range")
        for prompt in self.prompts:
            sentences = [text for text in (part.strip() for part in prompt.split(".")) if text]
            if len(sentences) != len(self.segment_durations):
                raise ValueError(
                    f"prompt must have exactly {len(self.segment_durations)} sentences "
                    f"(one per segment): {prompt!r}"
                )


ACTIVITY_CATALOG: dict[str, MotionSpec] = {
    "boxing": MotionSpec(
        key="boxing",
        display_name="Boxing",
        kind="activity",
        duration_seconds=6.0,
        periodic=True,
        validation_profile="boxing",
        prompts=(
            "A person faces forward and shadowboxes in one spot, alternating clear full-arm left and right punches while keeping both feet near their starting positions.",
            "A person stands in place in a boxing guard and repeatedly throws straight punches with both arms, fully extending each elbow and returning each fist to the chest.",
            "A person performs steady shadowboxing without walking, mixing alternating jabs and crosses using the shoulders, elbows, forearms, and hands.",
            "A person remains centered and throws a repeated sequence of left and right full-arm punches at chest height.",
        ),
    ),
    "jack": MotionSpec(
        key="jack",
        display_name="Jumping jack",
        kind="activity",
        duration_seconds=6.0,
        periodic=True,
        validation_profile="jack",
        prompts=(
            "A person faces forward and performs repeated classic jumping jacks in one spot, spreading both legs while raising both arms overhead and then returning to attention.",
            "A person repeatedly performs symmetrical jumping jacks without traveling, coordinating wide leg jumps with both hands moving from the thighs to above the head.",
            "A person stays centered and completes steady full-body jumping-jack cycles with straight arms and synchronized feet.",
            "A person performs moderate-speed jumping jacks on the spot, clearly alternating between feet together with arms down and feet apart with arms overhead.",
        ),
    ),
    "jump": MotionSpec(
        key="jump",
        display_name="Vertical jump",
        kind="activity",
        duration_seconds=6.0,
        periodic=True,
        validation_profile="jump",
        prompts=(
            "A person faces forward and repeatedly jumps straight upward and lands in the same spot, keeping the feet roughly parallel and avoiding jumping-jack or crossing motions.",
            "A person performs several small two-foot vertical jumps in place with natural arm motion, returning to the same standing position after every landing.",
            "A person remains centered and repeatedly bends the knees, jumps vertically with both feet, and lands under the body.",
            "A person performs controlled straight up-and-down jumps on the spot, without moving sideways or spreading the legs like a jumping jack.",
        ),
    ),
    "squat": MotionSpec(
        key="squat",
        display_name="Squat",
        kind="activity",
        duration_seconds=6.0,
        periodic=True,
        validation_profile="squat",
        prompts=(
            "A person faces forward and repeatedly performs slow bodyweight squats in one spot, keeping both feet planted while lowering the hips and standing fully upright.",
            "A person remains centered with feet fixed and completes several deep squat-and-stand cycles, with the torso upright and no jumping.",
            "A person slowly bends both knees and lowers the pelvis into a squat, then rises to standing, repeating the motion without stepping.",
            "A person performs controlled parallel squats on the spot, clearly alternating between an upright stance and a low seated posture while both feet remain on the floor.",
        ),
    ),
}


POSE_CATALOG: dict[str, MotionSpec] = {
    "stand_still": MotionSpec(
        key="stand_still",
        display_name="Standing still",
        kind="pose",
        duration_seconds=6.0,
        periodic=False,
        validation_profile="stand_still_pose",
        prompts=(
            "A person faces forward and stands naturally in one spot with both arms relaxed beside the body, with only subtle natural body sway.",
            "A person remains upright facing forward with the feet planted and the arms resting at the sides, holding a neutral standing pose without walking or gesturing.",
            "A person stands still facing forward, keeping both hands beside the thighs and making only small natural balance movements.",
            "A person holds a quiet neutral stance with the shoulders level, the arms low, and the feet in their starting positions.",
        ),
        convention="baseline null class; both hands stay below chest height throughout",
    ),
    "t_shape": MotionSpec(
        key="t_shape",
        display_name="T-shape",
        kind="pose",
        duration_seconds=8.0,
        periodic=False,
        validation_profile="t_shape_pose",
        segment_durations=(1.5, 5.0, 1.5),
        hold_segment=1,
        prompts=(
            "A person stands in place facing forward and lifts both arms out to the sides, stopping exactly when the hands reach shoulder height. "
            "The person holds both arms straight out to the sides, level with the shoulders and parallel to the floor, hands no higher than the shoulders, forming a capital T shape. "
            "The person lowers both arms back down to rest beside the body.",
        ),
        convention="symmetric class; a left/right sign error in the constraints is invisible here, so validate on the single-arm classes first",
    ),
    "left_arm_horizontal": MotionSpec(
        key="left_arm_horizontal",
        display_name="Left arm horizontal",
        kind="pose",
        duration_seconds=8.0,
        periodic=False,
        validation_profile="left_arm_horizontal_pose",
        segment_durations=(1.5, 5.0, 1.5),
        hold_segment=1,
        prompts=(
            "A person stands in place facing forward and lifts their left arm sideways, stopping exactly when the left hand reaches shoulder height, while the right arm hangs relaxed. "
            "The person holds the left arm straight out to the left side, level with the shoulder and parallel to the floor with the left hand no higher than the shoulder, while the right arm hangs beside the body. "
            "The person lowers the left arm back down to rest beside the body.",
        ),
        convention="left is the performing person's anatomical left",
    ),
    "right_arm_horizontal": MotionSpec(
        key="right_arm_horizontal",
        display_name="Right arm horizontal",
        kind="pose",
        duration_seconds=8.0,
        periodic=False,
        validation_profile="right_arm_horizontal_pose",
        segment_durations=(1.5, 5.0, 1.5),
        hold_segment=1,
        prompts=(
            "A person stands in place facing forward and lifts their right arm sideways, stopping exactly when the right hand reaches shoulder height, while the left arm hangs relaxed. "
            "The person holds the right arm straight out to the right side, level with the shoulder and parallel to the floor with the right hand no higher than the shoulder, while the left arm hangs beside the body. "
            "The person lowers the right arm back down to rest beside the body.",
        ),
        convention="right is the performing person's anatomical right",
    ),
    "both_arm_front": MotionSpec(
        key="both_arm_front",
        display_name="Both arms forward",
        kind="pose",
        duration_seconds=8.0,
        periodic=False,
        validation_profile="both_arms_front_pose",
        segment_durations=(1.5, 5.0, 1.5),
        hold_segment=1,
        prompts=(
            "A standing person facing forward lifts both arms straight forward with the elbows locked straight, stopping exactly when the hands reach shoulder height. "
            "The person holds both arms fully extended straight forward at shoulder height with the elbows locked straight, the arms parallel to the floor and to each other, and the hands directly in front of the shoulders at maximum reach. "
            "The person lowers both arms back down to rest beside the body.",
        ),
        convention=(
            "forward is straight ahead of the person's chest; this class collapses toward "
            "the T-shape or a V under text guidance alone and should be constraint-driven"
        ),
    ),
}


DI_GESTURES: dict[str, MotionSpec] = {
    "PH": MotionSpec(
        key="PH",
        display_name="Push",
        kind="di_gesture",
        duration_seconds=4.0,
        validation_profile="push",
        prompts=(
            "A person stands facing the radar without stepping, raises the right hand near the chest, and makes one clear push straight forward using the shoulder, full arm, elbow, forearm, and open hand, then returns to rest.",
            "A person remains standing in one spot and performs a deliberate forward pushing gesture at chest height with the whole right arm and palm, extending away from the torso and returning.",
            "A person faces forward with both feet planted and makes one broad full-arm push toward the viewer, visibly extending the shoulder and elbow together with the hand.",
        ),
        convention="forward is from the person's chest toward the radar",
    ),
    "PL": MotionSpec(
        key="PL",
        display_name="Pull",
        kind="di_gesture",
        duration_seconds=4.0,
        validation_profile="pull",
        prompts=(
            "A person stands facing the radar without stepping, begins with the right arm extended forward, and makes one clear pulling gesture toward the chest using the shoulder, elbow, forearm, and hand, then relaxes.",
            "A person remains in one spot and draws the open right hand from far in front of the body back toward the torso with a broad full-arm pull.",
            "A person faces forward with both feet planted and performs one deliberate pull toward the chest, bending and moving the entire right arm rather than moving only the fingers or wrist.",
        ),
        convention="pull travels from the radar-facing reach back toward the chest",
    ),
    "LS": MotionSpec(
        key="LS",
        display_name="Left swipe",
        kind="di_gesture",
        duration_seconds=4.0,
        validation_profile="left_swipe",
        prompts=(
            "A person stands facing the radar without stepping and makes one broad left swipe at chest height with the right hand and entire arm, moving from the person's right side toward the person's left side, then returns to rest.",
            "A person remains centered and sweeps the right palm horizontally toward their left using the shoulder, elbow, forearm, and hand together, not just the wrist.",
            "A person performs a clear full-arm horizontal swipe toward their left while facing forward and keeping the feet and torso mostly still.",
        ),
        convention="left and right are the performing person's anatomical directions",
    ),
    "RS": MotionSpec(
        key="RS",
        display_name="Right swipe",
        kind="di_gesture",
        duration_seconds=4.0,
        validation_profile="right_swipe",
        prompts=(
            "A person stands facing the radar without stepping and makes one broad right swipe at chest height with the right hand and entire arm, moving from the person's left side toward the person's right side, then returns to rest.",
            "A person remains centered and sweeps the right palm horizontally toward their right using the shoulder, elbow, forearm, and hand together, not just the wrist.",
            "A person performs a clear full-arm horizontal swipe toward their right while facing forward and keeping the feet and torso mostly still.",
        ),
        convention="left and right are the performing person's anatomical directions",
    ),
    "CT": MotionSpec(
        key="CT",
        display_name="Clockwise turning",
        kind="di_gesture",
        duration_seconds=4.0,
        validation_profile="clockwise",
        prompts=(
            "A person stands facing the radar without stepping and draws one large clockwise circle in the vertical plane with the right hand as seen by the radar, moving the shoulder, elbow, forearm, and hand together.",
            "A person remains centered and performs one broad clockwise circular gesture at chest height using the whole right arm and open palm, as viewed from in front of the person.",
            "A person faces forward and traces a clearly visible clockwise loop with the full right arm, keeping the torso and feet mostly still.",
        ),
        convention="clockwise is defined from the radar/viewer in front of the person",
    ),
    "AT": MotionSpec(
        key="AT",
        display_name="Anticlockwise turning",
        kind="di_gesture",
        duration_seconds=4.0,
        validation_profile="anticlockwise",
        prompts=(
            "A person stands facing the radar without stepping and draws one large anticlockwise circle in the vertical plane with the right hand as seen by the radar, moving the shoulder, elbow, forearm, and hand together.",
            "A person remains centered and performs one broad counterclockwise circular gesture at chest height using the whole right arm and open palm, as viewed from in front of the person.",
            "A person faces forward and traces a clearly visible anticlockwise loop with the full right arm, keeping the torso and feet mostly still.",
        ),
        convention="anticlockwise is defined from the radar/viewer in front of the person",
    ),
}


DI_GESTURE_CODES = tuple(DI_GESTURES)
MOTION_CATALOG: dict[str, MotionSpec] = {
    **ACTIVITY_CATALOG,
    **POSE_CATALOG,
    **DI_GESTURES,
}


def normalize_motion_key(value: str) -> str:
    """Resolve friendly names and DI-Gesture codes to a catalog key."""

    raw = value.strip()
    upper = raw.upper()
    if upper in DI_GESTURES:
        return upper
    aliases = {
        "jumping_jack": "jack",
        "jumping-jack": "jack",
        "jumping jack": "jack",
        "squatting": "squat",
        "jumping": "jump",
        "push": "PH",
        "pull": "PL",
        "left_swipe": "LS",
        "left swipe": "LS",
        "right_swipe": "RS",
        "right swipe": "RS",
        "clockwise": "CT",
        "anticlockwise": "AT",
        "counterclockwise": "AT",
    }
    normalized = raw.lower().replace("-", "_")
    return aliases.get(raw.lower(), aliases.get(normalized, normalized))


def resolve_motion_specs(values: list[str]) -> list[MotionSpec]:
    """Resolve comma/space-normalized keys while preserving requested order."""

    resolved: list[MotionSpec] = []
    seen: set[str] = set()
    for value in values:
        if value == "all":
            keys = list(MOTION_CATALOG)
        elif value in {"activities", "all-activities"}:
            keys = list(ACTIVITY_CATALOG)
        elif value in {"poses", "drai-poses", "drai_poses"}:
            keys = list(POSE_CATALOG)
        elif value in {"gestures", "di-gestures", "all-gestures"}:
            keys = list(DI_GESTURES)
        else:
            keys = [normalize_motion_key(value)]
        for key in keys:
            if key not in MOTION_CATALOG:
                raise ValueError(
                    f"unknown motion {value!r}; choose from {', '.join(MOTION_CATALOG)}"
                )
            if key not in seen:
                resolved.append(MOTION_CATALOG[key])
                seen.add(key)
    return resolved

# SPDX-License-Identifier: Apache-2.0
"""Rank public Kimodo/SEED text annotations for stationary radar sensing.

The public NVIDIA timeline corpus is JSONL with one motion per row and an
``events`` list.  BONES-SEED metadata can optionally be joined by ``filename``
to use structured movement, body-position, repetition, and prop fields.

This module ranks *prompts*, not motion files.  Its lexical score is an
auditable shortlist mechanism; the generated motion must still pass kinematic
validation in :mod:`kimodo.radar_motion.validation`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Iterable, Mapping

_SPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^a-z0-9 ]+")


def normalize_description(value: str) -> str:
    text = _NON_WORD.sub(" ", value.lower())
    return _SPACE.sub(" ", text).strip()


def _contains(text: str, phrases: Iterable[str]) -> bool:
    padded = f" {text} "
    return any(f" {phrase} " in padded for phrase in phrases)


def _truthy(value: object) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    if text in {"", "none", "nan", "null"}:
        return None
    return None


@dataclass(frozen=True)
class CorpusOccurrence:
    filename: str
    description: str
    duration_seconds: float | None
    human_annotated: bool
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass
class RankedPrompt:
    description: str
    normalized_description: str
    score: float
    components: dict[str, float]
    flags: list[str]
    corpus_occurrences: int
    human_annotated_occurrences: int
    median_duration_seconds: float | None
    example_filenames: list[str]
    candidate_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


STATIONARY_POSITIVE = (
    "in place",
    "on the spot",
    "without stepping",
    "feet planted",
    "remains standing",
    "stands still",
    "standing still",
    "stationary",
    "facing forward",
)
LOCOMOTION = (
    "walks",
    "walking",
    "runs",
    "running",
    "jogs",
    "jogging",
    "crawls",
    "crawling",
    "travels",
    "moves forward",
    "moves backward",
    "steps forward",
    "steps backward",
    "walks away",
    "walks toward",
    "approaches",
    "leaves",
)
OBSERVABLE = (
    "arm",
    "arms",
    "hand",
    "hands",
    "punch",
    "boxing",
    "wave",
    "clap",
    "push",
    "pull",
    "swipe",
    "circle",
    "rotate",
    "turning",
    "squat",
    "bend",
    "jump",
    "kick",
    "stretch",
    "raise",
    "lower",
    "torso",
    "leans",
)
SUBTLE = (
    "finger",
    "fingers",
    "blink",
    "eye",
    "eyes",
    "facial",
    "breathes",
    "breathing",
    "looks around",
    "nods slightly",
)
REPEATED = (
    "repeatedly",
    "repeats",
    "several times",
    "multiple times",
    "cycles",
    "alternating",
    "back and forth",
)
PROP_WORDS = (
    "chair",
    "table",
    "door",
    "ball",
    "box",
    "phone",
    "book",
    "tool",
    "object",
    "weapon",
    "bottle",
    "cup",
    "newspaper",
    "rope",
)
NON_STANDING = (
    "sitting",
    "seated",
    "lying",
    "lies down",
    "on the floor",
    "crawling",
    "kneeling",
)


def load_metadata_csv(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    rows: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            filename = str(row.get("filename", "")).strip()
            if filename:
                rows[filename] = {str(key): "" if value is None else str(value) for key, value in row.items()}
    return rows


def iter_timeline_occurrences(
    timeline_path: Path,
    *,
    metadata: Mapping[str, Mapping[str, str]] | None = None,
) -> Iterable[CorpusOccurrence]:
    metadata = metadata or {}
    with timeline_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {timeline_path}:{line_number}: {exc}") from exc
            filename = str(row.get("filename", "")).strip()
            propagated = row.get("propagated_from_filename")
            human_annotated = propagated in (None, "", False)
            row_metadata = metadata.get(filename, {})
            events = row.get("events") or []
            for event in events:
                description = str(event.get("description", "")).strip()
                if not description:
                    continue
                try:
                    duration = float(event["end_time"]) - float(event["start_time"])
                except (KeyError, TypeError, ValueError):
                    duration = None
                if duration is not None and duration <= 0.0:
                    duration = None
                yield CorpusOccurrence(
                    filename=filename,
                    description=description,
                    duration_seconds=duration,
                    human_annotated=human_annotated,
                    metadata=row_metadata,
                )


def score_occurrences(occurrences: list[CorpusOccurrence]) -> RankedPrompt:
    if not occurrences:
        raise ValueError("cannot score an empty occurrence list")
    description = occurrences[0].description.strip()
    text = normalize_description(description)
    metadata_rows = [item.metadata for item in occurrences if item.metadata]

    horizontal_values = [_truthy(row.get("content_horizontal_move")) for row in metadata_rows]
    horizontal_values = [value for value in horizontal_values if value is not None]
    repeated_values = [_truthy(row.get("content_repeated_action")) for row in metadata_rows]
    repeated_values = [value for value in repeated_values if value is not None]
    props = [str(row.get("content_props", "")).strip().lower() for row in metadata_rows]
    body_positions = [str(row.get("content_body_position", "")).strip().lower() for row in metadata_rows]

    flags: list[str] = []
    stationarity = 0.55
    if _contains(text, STATIONARY_POSITIVE):
        stationarity += 0.35
        flags.append("explicitly_stationary")
    if horizontal_values:
        no_horizontal_fraction = 1.0 - sum(horizontal_values) / len(horizontal_values)
        stationarity = 0.4 * stationarity + 0.6 * no_horizontal_fraction
        if no_horizontal_fraction >= 0.8:
            flags.append("metadata_no_horizontal_move")
    if _contains(text, LOCOMOTION):
        stationarity -= 0.65
        flags.append("locomotion_language")
    stationarity = float(min(1.0, max(0.0, stationarity)))

    observability = 0.25
    observable_hits = sum(_contains(text, (phrase,)) for phrase in OBSERVABLE)
    observability += min(0.65, 0.13 * observable_hits)
    if _contains(text, SUBTLE):
        observability -= 0.35
        flags.append("subtle_motion_language")
    if observable_hits:
        flags.append("radar_observable_body_motion")
    observability = float(min(1.0, max(0.0, observability)))

    repeatability = 0.35
    if _contains(text, REPEATED):
        repeatability += 0.5
        flags.append("explicit_repetition")
    if repeated_values:
        repeatability = 0.5 * repeatability + 0.5 * (sum(repeated_values) / len(repeated_values))
    repeatability = float(min(1.0, max(0.0, repeatability)))

    prop_independence = 1.0
    lexical_prop = _contains(text, PROP_WORDS)
    structured_prop = any(value not in {"", "0", "none", "nan"} for value in props)
    if lexical_prop or structured_prop:
        prop_independence = 0.05
        flags.append("prop_or_scene_interaction")

    standing = 0.65
    if "standing" in text or "stands" in text:
        standing = 1.0
    if any("standing" in value for value in body_positions):
        standing = 1.0
    if _contains(text, NON_STANDING):
        standing = 0.1
        flags.append("nonstanding_posture")

    durations = [item.duration_seconds for item in occurrences if item.duration_seconds is not None]
    median_duration = float(median(durations)) if durations else None
    if median_duration is None:
        atomicity = 0.6
    elif 0.6 <= median_duration <= 8.0:
        atomicity = 1.0
    elif 0.25 <= median_duration <= 12.0:
        atomicity = 0.6
    else:
        atomicity = 0.2
        flags.append("awkward_segment_duration")

    components = {
        "stationarity": stationarity,
        "radar_observability": observability,
        "repeatability": repeatability,
        "prop_independence": prop_independence,
        "standing_posture": standing,
        "atomic_duration": atomicity,
    }
    weights = {
        "stationarity": 0.30,
        "radar_observability": 0.25,
        "repeatability": 0.12,
        "prop_independence": 0.15,
        "standing_posture": 0.10,
        "atomic_duration": 0.08,
    }
    score = 100.0 * sum(components[name] * weight for name, weight in weights.items())
    return RankedPrompt(
        description=description,
        normalized_description=text,
        score=float(score),
        components=components,
        flags=sorted(set(flags)),
        corpus_occurrences=len(occurrences),
        human_annotated_occurrences=sum(item.human_annotated for item in occurrences),
        median_duration_seconds=median_duration,
        example_filenames=sorted({item.filename for item in occurrences})[:10],
    )


def rank_corpus(
    timeline_path: Path,
    *,
    metadata_path: Path | None = None,
    minimum_occurrences: int = 1,
) -> list[RankedPrompt]:
    metadata = load_metadata_csv(metadata_path)
    grouped: dict[str, list[CorpusOccurrence]] = {}
    for occurrence in iter_timeline_occurrences(timeline_path, metadata=metadata):
        key = normalize_description(occurrence.description)
        grouped.setdefault(key, []).append(occurrence)

    ranked = [
        score_occurrences(occurrences) for occurrences in grouped.values() if len(occurrences) >= minimum_occurrences
    ]
    ranked.sort(
        key=lambda item: (
            -item.score,
            -item.human_annotated_occurrences,
            -item.corpus_occurrences,
            item.normalized_description,
        )
    )
    for index, item in enumerate(ranked, start=1):
        item.candidate_id = f"seed-{index:06d}"
    return ranked


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_ranking(
    ranked: list[RankedPrompt],
    output: Path,
    *,
    timeline_path: Path,
    metadata_path: Path | None,
    limit: int | None = None,
) -> None:
    selected = ranked if limit is None else ranked[:limit]
    payload = {
        "format_version": 1,
        "method": "auditable lexical/structured radar-suitability shortlist",
        "important_scope": (
            "Scores rank text prompts for generation. They do not certify that "
            "Kimodo generated the requested motion; run kimodo_radar audit."
        ),
        "source": {
            "timeline_jsonl": str(timeline_path.resolve()),
            "timeline_sha256": _sha256(timeline_path),
            "metadata_csv": (None if metadata_path is None else str(metadata_path.resolve())),
            "metadata_sha256": (None if metadata_path is None else _sha256(metadata_path)),
        },
        "candidate_count_before_limit": len(ranked),
        "candidates": [item.to_dict() for item in selected],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = output.with_suffix(".csv")
    component_names = list(selected[0].components) if selected else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rank",
                "candidate_id",
                "score",
                "description",
                "corpus_occurrences",
                "human_annotated_occurrences",
                "median_duration_seconds",
                *component_names,
                "flags",
            ],
        )
        writer.writeheader()
        for index, item in enumerate(selected, start=1):
            writer.writerow(
                {
                    "rank": index,
                    "candidate_id": item.candidate_id,
                    "score": f"{item.score:.4f}",
                    "description": item.description,
                    "corpus_occurrences": item.corpus_occurrences,
                    "human_annotated_occurrences": item.human_annotated_occurrences,
                    "median_duration_seconds": item.median_duration_seconds,
                    **{name: f"{item.components[name]:.4f}" for name in component_names},
                    "flags": ";".join(item.flags),
                }
            )


def load_ranked_prompts(
    path: Path,
    *,
    top: int,
    minimum_score: float = 70.0,
) -> list[RankedPrompt]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = []
    for row in payload.get("candidates", []):
        if float(row["score"]) < minimum_score:
            continue
        candidates.append(RankedPrompt(**row))
        if len(candidates) == top:
            break
    return candidates

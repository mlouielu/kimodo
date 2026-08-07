# SPDX-License-Identifier: Apache-2.0
"""Generation planning and one-model-load orchestration.

The legacy pipeline launched one Python process per activity, loading the large
Kimodo model repeatedly.  This module writes one prompt plan, invokes the tested
``gen.py`` backend once, and then organizes its generic outputs by semantic
class using the backend manifest.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

from .catalog import MotionSpec
from .corpus import RankedPrompt
from .pose_constraints import build_hold_constraints


@dataclass(frozen=True)
class GenerationPrompt:
    motion_key: str
    display_name: str
    kind: str
    validation_profile: str
    prompt_index: int
    prompt: str
    duration_seconds: float
    corpus_candidate_id: str | None = None
    corpus_score: float | None = None
    # Segmented prompts run through the gen.py --multi_prompt timeline mode;
    # hold_segment marks the transition-free pose segment for later slicing.
    segment_durations: tuple[float, ...] = ()
    hold_segment: int | None = None


@dataclass(frozen=True)
class GenerationPlan:
    prompts: tuple[GenerationPrompt, ...]
    samples_per_prompt: int
    model: str
    seed: int
    diffusion_steps: int
    batch_size: int
    deterministic: bool

    def to_dict(self) -> dict:
        return {
            "format_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "samples_per_prompt": self.samples_per_prompt,
            "model": self.model,
            "seed": self.seed,
            "diffusion_steps": self.diffusion_steps,
            "batch_size": self.batch_size,
            "deterministic": self.deterministic,
            "expected_motion_count": len(self.prompts) * self.samples_per_prompt,
            "prompts": [asdict(prompt) for prompt in self.prompts],
        }


def build_generation_plan(
    specs: Iterable[MotionSpec],
    *,
    samples_per_prompt: int,
    model: str = "kimodo-smplx-rp",
    seed: int = 0,
    diffusion_steps: int = 100,
    batch_size: int = 32,
    deterministic: bool = False,
    corpus_prompts: Iterable[RankedPrompt] = (),
) -> GenerationPlan:
    if samples_per_prompt <= 0:
        raise ValueError("samples_per_prompt must be positive")
    if diffusion_steps <= 0 or batch_size <= 0:
        raise ValueError("diffusion_steps and batch_size must be positive")
    if "smplx" not in model.lower():
        raise ValueError(
            "radar motion generation requires a Kimodo SMPL-X model so AMASS and SMPL-X mesh export remain available"
        )
    prompts: list[GenerationPrompt] = []
    for spec in specs:
        for index, prompt in enumerate(spec.prompts):
            prompts.append(
                GenerationPrompt(
                    motion_key=spec.key,
                    display_name=spec.display_name,
                    kind=spec.kind,
                    validation_profile=spec.validation_profile,
                    prompt_index=index,
                    prompt=prompt,
                    duration_seconds=spec.duration_seconds,
                    segment_durations=spec.segment_durations,
                    hold_segment=spec.hold_segment,
                )
            )
    for index, candidate in enumerate(corpus_prompts):
        prompts.append(
            GenerationPrompt(
                motion_key=candidate.candidate_id,
                display_name=candidate.description,
                kind="corpus",
                validation_profile="generic_stationary",
                prompt_index=index,
                prompt=candidate.description,
                duration_seconds=float(candidate.median_duration_seconds or 4.0),
                corpus_candidate_id=candidate.candidate_id,
                corpus_score=candidate.score,
            )
        )
    if not prompts:
        raise ValueError("generation plan contains no prompts")
    text_values = [prompt.prompt for prompt in prompts]
    if len(set(text_values)) != len(text_values):
        raise ValueError("generation prompts must be unique for manifest routing")
    return GenerationPlan(
        prompts=tuple(prompts),
        samples_per_prompt=samples_per_prompt,
        model=model,
        seed=seed,
        diffusion_steps=diffusion_steps,
        batch_size=batch_size,
        deterministic=deterministic,
    )


def _safe_key(value: str) -> str:
    result = "".join(character if character.isalnum() or character in "_-" else "_" for character in value)
    if not result:
        raise ValueError(f"motion key {value!r} has no safe filename characters")
    return result


def _duration_field(prompt: GenerationPrompt) -> str:
    if prompt.segment_durations:
        return " ".join(f"{duration:g}" for duration in prompt.segment_durations)
    return f"{prompt.duration_seconds:g}"


def _write_prompt_file(
    prompts: Iterable[GenerationPrompt],
    path: Path,
    constraints_by_key: Mapping[str, str] | None = None,
) -> None:
    lines = []
    for prompt in prompts:
        line = f"{prompt.prompt} | {_duration_field(prompt)}"
        relative = (constraints_by_key or {}).get(prompt.motion_key)
        if relative:
            # Resolved by the backend relative to this prompt file's directory.
            line += f" | {relative}"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def backend_command(
    plan: GenerationPlan,
    *,
    prompt_file: Path,
    raw_output: Path,
    python: str = sys.executable,
    backend: Path | None = None,
    multi_prompt: bool = False,
) -> list[str]:
    repo_root = Path(__file__).resolve().parents[2]
    backend = backend or repo_root / "gen.py"
    command = [
        python,
        str(backend),
        "--prompt_file",
        str(prompt_file),
        "--output",
        str(raw_output),
        "--model",
        plan.model,
        "--num_samples",
        str(plan.samples_per_prompt),
        "--batch_size",
        str(plan.batch_size),
        "--diffusion_steps",
        str(plan.diffusion_steps),
        "--seed",
        str(plan.seed),
        "--export_amass",
        "--overwrite",
    ]
    if multi_prompt:
        command.append("--multi_prompt")
    if plan.deterministic:
        command.append("--deterministic")
    return command


def _hold_frames(prompt: GenerationPrompt, metadata: Mapping) -> tuple[int, int] | None:
    """Frame window of the declared hold segment inside the stitched timeline.

    Prefer the backend's exact per-segment frame counts; fall back to the
    planned durations at the reported frame rate (identical arithmetic to
    ``gen.py`` ``segments_from_spec``).
    """

    if not prompt.segment_durations or prompt.hold_segment is None:
        return None
    segment_frames = metadata.get("segment_frames")
    if not segment_frames:
        fps = float(metadata.get("fps", 30.0))
        segment_frames = [int(duration * fps) for duration in prompt.segment_durations]
    if len(segment_frames) != len(prompt.segment_durations):
        raise RuntimeError(
            f"backend returned {len(segment_frames)} segments for a "
            f"{len(prompt.segment_durations)}-segment prompt: {prompt.prompt!r}"
        )
    start = int(sum(segment_frames[: prompt.hold_segment]))
    return start, start + int(segment_frames[prompt.hold_segment])


def _organize_backend_outputs(
    plan: GenerationPlan,
    *,
    output_root: Path,
    raw_outputs: Iterable[Path],
) -> dict:
    by_prompt = {prompt.prompt: prompt for prompt in plan.prompts}
    preflight = []
    observed_counts: dict[str, int] = {}
    for raw_output in raw_outputs:
        manifest_path = raw_output / "manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"generation backend did not write {manifest_path}")
        backend_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(backend_manifest, dict):
            raise RuntimeError("generation backend manifest must be a JSON object")
        for backend_stem, metadata in sorted(backend_manifest.items()):
            if not isinstance(metadata, dict):
                raise RuntimeError(f"backend manifest entry {backend_stem!r} is not an object")
            if backend_stem != Path(backend_stem).name:
                raise RuntimeError(f"unsafe backend output stem: {backend_stem!r}")
            prompt_text = metadata.get("prompt")
            if prompt_text not in by_prompt:
                raise RuntimeError(f"backend manifest prompt is absent from generation plan: {prompt_text!r}")
            prompt = by_prompt[prompt_text]
            counter_key = f"{prompt.motion_key}:{prompt.prompt_index}"
            observed_counts[counter_key] = observed_counts.get(counter_key, 0) + 1
            source_motion = raw_output / f"{backend_stem}.npz"
            source_amass = raw_output / f"{backend_stem}_amass.npz"
            if not source_motion.is_file() or not source_amass.is_file():
                raise RuntimeError(
                    f"backend output pair is incomplete for {backend_stem}: "
                    f"motion={source_motion.is_file()} amass={source_amass.is_file()}"
                )
            preflight.append((backend_stem, metadata, prompt, source_motion, source_amass))

    expected = len(plan.prompts) * plan.samples_per_prompt
    if len(preflight) != expected:
        raise RuntimeError(f"expected {expected} generated motions, backend returned {len(preflight)}")
    incomplete = {
        f"{prompt.motion_key}:p{prompt.prompt_index:02d}": observed_counts.get(
            f"{prompt.motion_key}:{prompt.prompt_index}", 0
        )
        for prompt in plan.prompts
        if observed_counts.get(f"{prompt.motion_key}:{prompt.prompt_index}", 0) != plan.samples_per_prompt
    }
    if incomplete:
        raise RuntimeError(
            "generation backend returned an unbalanced prompt bank: "
            f"{incomplete}; expected {plan.samples_per_prompt} each"
        )

    counters: dict[str, int] = {}
    organized: dict[str, dict] = {}
    for backend_stem, metadata, prompt, source_motion, source_amass in preflight:
        counter_key = f"{prompt.motion_key}:{prompt.prompt_index}"
        sample_index = counters.get(counter_key, 0)
        counters[counter_key] = sample_index + 1
        motion_key = _safe_key(prompt.motion_key)
        destination_dir = output_root / motion_key
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination_stem = f"{motion_key}__p{prompt.prompt_index:02d}__s{sample_index:02d}"

        destination_motion = destination_dir / f"{destination_stem}.npz"
        destination_amass = destination_dir / f"{destination_stem}_amass.npz"
        os.replace(source_motion, destination_motion)
        os.replace(source_amass, destination_amass)

        record = {
            **metadata,
            "motion_key": prompt.motion_key,
            "display_name": prompt.display_name,
            "kind": prompt.kind,
            "validation_profile": prompt.validation_profile,
            "prompt_index": prompt.prompt_index,
            "sample_index": sample_index,
            "corpus_candidate_id": prompt.corpus_candidate_id,
            "corpus_score": prompt.corpus_score,
            "kimodo_npz": str(destination_motion.relative_to(output_root)),
            "amass_npz": str(destination_amass.relative_to(output_root)),
            "backend_stem": backend_stem,
        }
        hold = _hold_frames(prompt, metadata)
        if hold is not None:
            record["hold_segment"] = prompt.hold_segment
            record["hold_start_frame"], record["hold_stop_frame"] = hold
        organized[str(destination_motion.relative_to(output_root).with_suffix(""))] = record

    return organized


def run_generation(
    plan: GenerationPlan,
    output_root: Path,
    *,
    python: str = sys.executable,
    backend: Path | None = None,
    dry_run: bool = False,
    pose_constraints: bool = True,
) -> dict:
    """Execute a plan and return the organized global manifest."""

    output_root = output_root.resolve()
    plan_path = output_root / "generation_plan.json"
    backend_root = output_root / "_backend_output"

    # Plain prompts stay in the GPU-batched backend mode; segmented prompts
    # need the --multi_prompt timeline mode, so they run as a second invocation.
    groups = []
    batched = [prompt for prompt in plan.prompts if not prompt.segment_durations]
    timelines = [prompt for prompt in plan.prompts if prompt.segment_durations]
    if batched:
        groups.append(("batched", batched, output_root / "generation_prompts.txt", False))
    if timelines:
        groups.append(("timeline", timelines, output_root / "generation_timelines.txt", True))

    # Hold keyframe constraints keep segmented poses on target (arms level,
    # elbows straight) where text guidance alone drifts.
    constraint_payloads: dict[str, list[dict]] = {}
    constraint_relpaths: dict[str, str] = {}
    if pose_constraints:
        for prompt in timelines:
            if prompt.motion_key in constraint_payloads:
                continue
            payload = build_hold_constraints(
                prompt.validation_profile,
                prompt.segment_durations,
                prompt.hold_segment,
            )
            if payload is None:
                continue
            constraint_payloads[prompt.motion_key] = payload
            constraint_relpaths[prompt.motion_key] = (
                f"constraints/{_safe_key(prompt.motion_key)}.json"
            )

    commands = [
        {
            "group": group,
            "argv": backend_command(
                plan,
                prompt_file=prompt_file,
                raw_output=backend_root / group,
                python=python,
                backend=backend,
                multi_prompt=multi_prompt,
            ),
        }
        for group, _, prompt_file, multi_prompt in groups
    ]
    if dry_run:
        return {
            "dry_run": True,
            "commands": commands,
            "pose_constraint_files": constraint_relpaths,
            "expected": plan.to_dict(),
        }

    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise FileExistsError(f"generation output must be a new or empty directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n")
    for key, relative in constraint_relpaths.items():
        constraint_path = output_root / relative
        constraint_path.parent.mkdir(parents=True, exist_ok=True)
        constraint_path.write_text(
            json.dumps(constraint_payloads[key], indent=2) + "\n", encoding="utf-8"
        )
    for group, prompts, prompt_file, multi_prompt in groups:
        _write_prompt_file(
            prompts,
            prompt_file,
            constraints_by_key=constraint_relpaths if multi_prompt else None,
        )
    (output_root / "generation_command.json").write_text(json.dumps({"commands": commands}, indent=2) + "\n")

    for command in commands:
        subprocess.run(command["argv"], check=True)
    raw_outputs = [backend_root / group for group, _, _, _ in groups]
    manifest = _organize_backend_outputs(plan, output_root=output_root, raw_outputs=raw_outputs)
    for group, _, _, _ in groups:
        metadata_dir = output_root / "metadata" / "backend" / group
        metadata_dir.mkdir(parents=True, exist_ok=True)
        for name in ("manifest.json", "run_info.json"):
            source = backend_root / group / name
            if source.exists():
                shutil.move(str(source), metadata_dir / name)
        try:
            (backend_root / group).rmdir()
        except OSError:
            pass
    try:
        backend_root.rmdir()
    except OSError:
        pass
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

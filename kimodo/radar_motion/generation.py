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
from typing import Iterable

from .catalog import MotionSpec
from .corpus import RankedPrompt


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


def _write_prompt_file(plan: GenerationPlan, path: Path) -> None:
    lines = [f"{prompt.prompt} | {prompt.duration_seconds:g}" for prompt in plan.prompts]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def backend_command(
    plan: GenerationPlan,
    *,
    prompt_file: Path,
    raw_output: Path,
    python: str = sys.executable,
    backend: Path | None = None,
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
    if plan.deterministic:
        command.append("--deterministic")
    return command


def _organize_backend_outputs(
    plan: GenerationPlan,
    *,
    output_root: Path,
    raw_output: Path,
) -> dict:
    manifest_path = raw_output / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"generation backend did not write {manifest_path}")
    backend_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(backend_manifest, dict):
        raise RuntimeError("generation backend manifest must be a JSON object")
    by_prompt = {prompt.prompt: prompt for prompt in plan.prompts}
    preflight = []
    observed_counts: dict[str, int] = {}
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
        organized[str(destination_motion.relative_to(output_root).with_suffix(""))] = record

    return organized


def run_generation(
    plan: GenerationPlan,
    output_root: Path,
    *,
    python: str = sys.executable,
    backend: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Execute a plan and return the organized global manifest."""

    output_root = output_root.resolve()
    plan_path = output_root / "generation_plan.json"
    prompt_file = output_root / "generation_prompts.txt"
    raw_output = output_root / "_backend_output"
    command = backend_command(
        plan,
        prompt_file=prompt_file,
        raw_output=raw_output,
        python=python,
        backend=backend,
    )
    if dry_run:
        return {"dry_run": True, "argv": command, "expected": plan.to_dict()}

    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise FileExistsError(f"generation output must be a new or empty directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n")
    _write_prompt_file(plan, prompt_file)
    (output_root / "generation_command.json").write_text(json.dumps({"argv": command}, indent=2) + "\n")

    subprocess.run(command, check=True)
    manifest = _organize_backend_outputs(plan, output_root=output_root, raw_output=raw_output)
    metadata_dir = output_root / "metadata" / "backend"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "run_info.json"):
        source = raw_output / name
        if source.exists():
            shutil.move(str(source), metadata_dir / name)
    try:
        raw_output.rmdir()
    except OSError:
        pass
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

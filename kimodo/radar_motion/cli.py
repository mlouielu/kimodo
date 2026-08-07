# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for radar-oriented Kimodo motion corpora."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import MOTION_CATALOG, resolve_motion_specs
from .corpus import load_ranked_prompts, rank_corpus, write_ranking
from .generation import build_generation_plan, run_generation
from .mesh import export_mesh_bank
from .preview import render_audit_video
from .validation import audit_motion_bank, write_audit


def _motion_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _audit_command(args: argparse.Namespace) -> dict:
    output_dir = args.output_dir or args.root / "audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = audit_motion_bank(
        args.root,
        fps=args.fps,
        alias_speed_mps=args.alias_speed_mps,
        select_per_class=args.select_per_class,
        require_amass=not args.no_require_amass,
    )
    report_path = output_dir / "motion_audit.json"
    write_audit(report, report_path)
    print(f"wrote {report_path}")
    print(f"wrote {report_path.with_suffix('.csv')}")
    if args.preview:
        video = output_dir / "motion_qa.mp4"
        render_audit_video(
            report,
            video,
            mode=args.preview_mode,
            columns=args.preview_columns,
            rows=args.preview_rows,
            width=args.preview_resolution[0],
            height=args.preview_resolution[1],
        )
        print(f"wrote {video}")
    if args.strict:
        failures = sum(activity["status_counts"]["fail"] for activity in report["activities"].values())
        if failures:
            raise SystemExit(f"motion audit failed: {failures} clip(s) require regeneration")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kimodo_radar",
        description=(
            "Generate, rank, validate, preview, and mesh SMPL-X motions before expensive mmWave radar simulation."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog = subparsers.add_parser("catalog", help="list curated activities and DI-Gestures")
    catalog.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    rank = subparsers.add_parser(
        "rank-corpus",
        help="rank public SEED timeline descriptions for stationary radar sensing",
    )
    rank.add_argument("timeline_jsonl", type=Path)
    rank.add_argument("--metadata-csv", type=Path)
    rank.add_argument("--output", type=Path, required=True)
    rank.add_argument("--limit", type=int, default=500)
    rank.add_argument("--minimum-occurrences", type=int, default=1)

    generate = subparsers.add_parser("generate", help="generate a structured SMPL-X/AMASS motion bank")
    generate.add_argument(
        "--motions",
        default="activities",
        help=(
            "comma list of boxing,jack,jump,squat,PH,PL,LS,RS,CT,AT,"
            "stand_still,t_shape,left_arm_horizontal,right_arm_horizontal,both_arm_front; "
            "or activities, poses, gestures, all"
        ),
    )
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--samples-per-prompt", type=int, default=3)
    generate.add_argument("--model", default="kimodo-smplx-rp")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--diffusion-steps", type=int, default=100)
    generate.add_argument("--batch-size", type=int, default=32)
    generate.add_argument("--deterministic", action="store_true")
    generate.add_argument("--python", default=sys.executable)
    generate.add_argument("--backend", type=Path)
    generate.add_argument("--dry-run", action="store_true")
    generate.add_argument(
        "--no-pose-constraints",
        action="store_true",
        help="disable the automatic hold keyframe constraints for segmented pose classes",
    )
    generate.add_argument(
        "--ranked-corpus",
        type=Path,
        help="optional rank-corpus JSON whose top prompts should also be generated",
    )
    generate.add_argument("--corpus-top", type=int, default=0)
    generate.add_argument("--corpus-minimum-score", type=float, default=70.0)
    generate.add_argument(
        "--audit",
        action="store_true",
        help="immediately validate and render a QA video after generation",
    )
    generate.add_argument("--select-per-class", type=int, default=12)

    audit = subparsers.add_parser("audit", help="validate correctness and select a diverse motion subset")
    audit.add_argument("root", type=Path)
    audit.add_argument("--output-dir", type=Path)
    audit.add_argument("--fps", type=float, default=30.0)
    audit.add_argument("--alias-speed-mps", type=float, default=2.5)
    audit.add_argument("--select-per-class", type=int, default=12)
    audit.add_argument("--no-require-amass", action="store_true")
    audit.add_argument("--strict", action="store_true")
    audit.add_argument("--preview", action="store_true")
    audit.add_argument("--preview-mode", choices=("all", "passing", "selected"), default="all")
    audit.add_argument("--preview-columns", type=int, default=4)
    audit.add_argument("--preview-rows", type=int, default=3)
    audit.add_argument("--preview-resolution", type=int, nargs=2, default=(1920, 1080))

    preview = subparsers.add_parser("preview", help="render an existing audit report")
    preview.add_argument("report", type=Path)
    preview.add_argument("--output", type=Path, required=True)
    preview.add_argument("--mode", choices=("all", "passing", "selected"), default="all")
    preview.add_argument("--columns", type=int, default=4)
    preview.add_argument("--rows", type=int, default=3)
    preview.add_argument("--resolution", type=int, nargs=2, default=(1920, 1080))

    mesh = subparsers.add_parser("mesh", help="convert audited AMASS motions to SMPL-X mesh sequences")
    mesh.add_argument("report", type=Path)
    mesh.add_argument("--output", type=Path, required=True)
    mesh.add_argument("--smplx-model-dir", type=Path, required=True)
    mesh.add_argument("--selection", choices=("selected", "passing", "all"), default="selected")
    mesh.add_argument("--format", choices=("npz", "obj"), default="npz")
    mesh.add_argument("--recenter-horizontal", action="store_true")
    mesh.add_argument("--no-ground", action="store_true")
    mesh.add_argument("--chunk-frames", type=int, default=64)
    mesh.add_argument(
        "--trim",
        choices=("none", "hold"),
        default="none",
        help="export only the audited transition-free hold window (pose classes; other clips stay full length)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "catalog":
        rows = [
            {
                "key": key,
                "display_name": spec.display_name,
                "kind": spec.kind,
                "duration_seconds": spec.duration_seconds,
                "prompt_variants": len(spec.prompts),
                "validation_profile": spec.validation_profile,
                "convention": spec.convention,
            }
            for key, spec in MOTION_CATALOG.items()
        ]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(
                    f"{row['key']:>6}  {row['kind']:<10}  "
                    f"{row['duration_seconds']:>3.0f}s  "
                    f"{row['prompt_variants']} prompts  {row['display_name']}"
                )
        return

    if args.command == "rank-corpus":
        ranked = rank_corpus(
            args.timeline_jsonl,
            metadata_path=args.metadata_csv,
            minimum_occurrences=args.minimum_occurrences,
        )
        write_ranking(
            ranked,
            args.output,
            timeline_path=args.timeline_jsonl,
            metadata_path=args.metadata_csv,
            limit=args.limit,
        )
        print(f"ranked {len(ranked)} unique corpus descriptions")
        print(f"wrote {args.output}")
        print(f"wrote {args.output.with_suffix('.csv')}")
        return

    if args.command == "generate":
        specs = resolve_motion_specs(_motion_values(args.motions))
        corpus_prompts = []
        if args.ranked_corpus:
            if args.corpus_top <= 0:
                raise SystemExit("--ranked-corpus requires --corpus-top > 0")
            corpus_prompts = load_ranked_prompts(
                args.ranked_corpus,
                top=args.corpus_top,
                minimum_score=args.corpus_minimum_score,
            )
        plan = build_generation_plan(
            specs,
            samples_per_prompt=args.samples_per_prompt,
            model=args.model,
            seed=args.seed,
            diffusion_steps=args.diffusion_steps,
            batch_size=args.batch_size,
            deterministic=args.deterministic,
            corpus_prompts=corpus_prompts,
        )
        result = run_generation(
            plan,
            args.output,
            python=args.python,
            backend=args.backend,
            dry_run=args.dry_run,
            pose_constraints=not args.no_pose_constraints,
        )
        if args.dry_run:
            print(json.dumps(result, indent=2))
            return
        print(f"generated and organized {len(result)} motions under {args.output}")
        if args.audit:
            audit_args = argparse.Namespace(
                root=args.output,
                output_dir=args.output / "audit",
                fps=30.0,
                alias_speed_mps=2.5,
                select_per_class=args.select_per_class,
                no_require_amass=False,
                strict=False,
                preview=True,
                preview_mode="all",
                preview_columns=4,
                preview_rows=3,
                preview_resolution=(1920, 1080),
            )
            _audit_command(audit_args)
        return

    if args.command == "audit":
        _audit_command(args)
        return

    if args.command == "preview":
        report = _load_report(args.report)
        render_audit_video(
            report,
            args.output,
            mode=args.mode,
            columns=args.columns,
            rows=args.rows,
            width=args.resolution[0],
            height=args.resolution[1],
        )
        print(f"wrote {args.output}")
        return

    if args.command == "mesh":
        report = _load_report(args.report)
        manifest = export_mesh_bank(
            report,
            args.output,
            args.smplx_model_dir,
            selection=args.selection,
            output_format=args.format,
            recenter_horizontal=args.recenter_horizontal,
            ground=not args.no_ground,
            chunk_frames=args.chunk_frames,
            trim=args.trim,
        )
        print(f"exported {len(manifest['records'])} mesh sequences to {args.output}")
        return

    raise AssertionError(args.command)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""
Batch-generate Kimodo motions from text prompts, with full reproducibility
metadata. Two modes:

  DEFAULT (independent clips): each prompt -> one standalone motion; prompts are
  GPU-batched (multi_prompt=False, like generate_eval.py). --num_samples makes
  variations by replicating the prompt across the batch.

  --multi_prompt (timeline / multi-sequence): each prompt is ONE motion made of
  sequential segments separated by periods, stitched with --num_transition_frames
  (multi_prompt=True, like kimodo_gen). Per-segment durations are space-separated.
  --num_samples makes variations via the model. One model call per timeline.

Examples:
  # independent clips
  python generate_from_prompts.py --prompts "a person waves" "a person claps" \
      --duration 4 --output gen --model kimodo-smplx-rp --export_amass

  # one stitched timeline: walk 3s -> turn 2s -> sit 4s, 3 variations
  python generate_from_prompts.py --multi_prompt \
      --prompts "a person walks forward. the person turns around. the person sits down" \
      --duration "3 2 4" --num_samples 3 --num_transition_frames 5 --output gen

  # timelines from a file (one per line; segments by '.', durations after '|',
  # optional per-line constraints JSON after a second '|', resolved relative
  # to the prompt file)
  python generate_from_prompts.py --multi_prompt --prompt_file timelines.txt --output gen
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from kimodo.model import DEFAULT_MODEL, load_model
from kimodo.tools import seed_everything
from kimodo.constraints import load_constraints_lst
from kimodo.exports.motion_io import save_kimodo_npz


def parse_args():
    p = argparse.ArgumentParser(description="Generate Kimodo motions from prompts (+ multi-prompt).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompts", type=str, nargs="+",
                     help="Prompts. In --multi_prompt each entry is one timeline "
                          "(segments separated by '.').")
    src.add_argument("--prompt_file", type=str,
                     help="One prompt/timeline per line; optional '| <sec...>' duration suffix.")
    p.add_argument("--duration", type=str, default="6.0",
                   help="Seconds. In --multi_prompt, space-separated per segment (e.g. '3 2 4') "
                        "or a single value for all segments.")
    p.add_argument("--num_samples", type=int, default=1, help="Variations per prompt/timeline.")
    p.add_argument("--output", type=str, default="generated")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--batch_size", type=int, default=32, help="GPU batch size (default mode only).")
    p.add_argument("--diffusion_steps", type=int, default=100)
    p.add_argument("--multi_prompt", action="store_true",
                   help="Timeline mode: each prompt is a period-separated multi-sequence motion.")
    p.add_argument("--num_transition_frames", type=int, default=5,
                   help="Transition frames between segments (multi_prompt mode).")
    p.add_argument("--no_postprocess", action="store_true",
                   help="Disable foot-skate post-processing (on by default, ignored for G1).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--constraints_file", type=str, default=None)
    p.add_argument("--export_amass", action="store_true", help="Also export AMASS NPZ (SMPL-X only).")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--repro_dirs", action="store_true",
                   help="Write per-motion kimodo_gen-schema meta.json folders for --input_folder repro.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--text_encoder_fp32", action="store_true")
    return p.parse_args()


# ---- helpers copied from generate_eval.py ----
def _slice_output_at(output: dict[str, Any], index: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in output.items():
        if isinstance(v, dict):
            out[k] = _slice_output_at(v, index)
        elif isinstance(v, np.ndarray) and v.ndim > 0:
            out[k] = v[index]
        else:
            out[k] = v
    return out


def _crop_output(output: dict[str, Any], num_frames: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in output.items():
        if isinstance(v, dict):
            out[k] = _crop_output(v, num_frames)
        elif isinstance(v, np.ndarray) and v.ndim >= 1:
            out[k] = v[:num_frames]
        else:
            out[k] = v
    return out


def _add_batch_dim(single: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in single.items():
        if isinstance(v, dict):
            out[k] = _add_batch_dim(v)
        elif isinstance(v, np.ndarray):
            out[k] = v[None, ...]
        else:
            out[k] = v
    return out


def parse_lines(args):
    """Return list of (prompt_string, duration_string, constraints_path | None).

    Line format: ``prompt [| durations [| constraints.json]]``. Duration falls
    back to --duration; a relative constraints path is resolved against the
    prompt file's directory.
    """
    items: list[tuple[str, str, str | None]] = []
    if args.prompt_file:
        base = Path(args.prompt_file).resolve().parent
        for line in Path(args.prompt_file).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [part.strip() for part in line.split("|")]
            if len(parts) > 3:
                raise SystemExit(f"too many '|' fields in prompt line: {line!r}")
            prompt = parts[0]
            dur = parts[1] if len(parts) > 1 and parts[1] else args.duration
            cpath = parts[2] if len(parts) > 2 and parts[2] else None
            if cpath and not os.path.isabs(cpath):
                cpath = str(base / cpath)
            items.append((prompt, dur, cpath))
    else:
        items = [(t, args.duration, None) for t in args.prompts]
    return items


def segments_from_spec(prompt: str, duration_str: str, fps: float):
    """Split a timeline prompt on periods -> (segment_texts, per_segment_num_frames)."""
    texts = [t.strip() for t in prompt.split(".")]
    texts = [t + "." for t in texts if t]
    n = len(texts)
    ds = str(duration_str).split()
    if len(ds) == 1:
        nf = [int(float(ds[0]) * fps)] * n
    else:
        if len(ds) != n:
            raise ValueError(f"{n} segments but {len(ds)} durations for prompt: {prompt!r}")
        nf = [int(float(x) * fps) for x in ds]
    return texts, nf


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def collect_env(device: str, deterministic: bool) -> dict:
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": (torch.backends.cudnn.version() if torch.cuda.is_available() else None),
        "device": device,
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "deterministic": deterministic,
    }
    try:
        from importlib.metadata import version
        info["kimodo"] = version("kimodo")
    except Exception:
        try:
            import kimodo
            info["kimodo"] = getattr(kimodo, "__version__", "unknown")
        except Exception:
            info["kimodo"] = "unknown"
    return info


def save_one(single, name, out_root, amass_converter, meta_entry, manifest,
             repro_meta=None, constraints_file=None):
    save_kimodo_npz(str(out_root / f"{name}.npz"), single)
    if amass_converter is not None:
        amass_converter.convert_save_npz(
            _add_batch_dim(single), str(out_root / f"{name}_amass.npz")
        )
    manifest[name] = meta_entry
    if repro_meta is not None:
        rd = out_root / "repro" / name
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "meta.json").write_text(json.dumps(repro_meta, indent=2))
        if constraints_file:
            shutil.copy2(constraints_file, rd / "constraints.json")


def main():
    args = parse_args()

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model, resolved_name = load_model(
        args.model, device=device, default_family="Kimodo",
        return_resolved_name=True, text_encoder_fp32=args.text_encoder_fp32,
    )
    print(f"Generating with model: {resolved_name} "
          f"({'multi-prompt timeline' if args.multi_prompt else 'independent clips'})")
    fps = model.fps
    use_postprocess = False if "g1" in resolved_name else (not args.no_postprocess)

    if args.export_amass and resolved_name != "kimodo-smplx-rp":
        raise SystemExit("--export_amass requires --model kimodo-smplx-rp.")
    amass_converter = None
    if args.export_amass:
        from kimodo.exports.smplx import AMASSConverter
        amass_converter = AMASSConverter(skeleton=model.skeleton, fps=model.fps)

    constraints_sha = None
    shared_constraint = None
    if args.constraints_file:
        shared_constraint = load_constraints_lst(
            args.constraints_file, model.skeleton, device=torch.device(device)
        )
        constraints_sha = sha256_file(args.constraints_file)
    cfile_base = os.path.basename(args.constraints_file) if args.constraints_file else None

    # Per-line constraints (third '|' field) override the shared file.
    line_constraint_cache: dict[str, tuple[list, str]] = {}

    def line_constraints(cpath):
        """Return (constraint_lst, file_base, sha) for a line; falls back to the shared file."""
        if cpath is None:
            return (shared_constraint if shared_constraint is not None else []), cfile_base, constraints_sha
        if cpath not in line_constraint_cache:
            loaded = load_constraints_lst(cpath, model.skeleton, device=torch.device(device))
            line_constraint_cache[cpath] = (loaded, sha256_file(cpath))
        loaded, sha = line_constraint_cache[cpath]
        return loaded, os.path.basename(cpath), sha

    lines = parse_lines(args)
    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    run_info = {
        "command": " ".join(sys.argv),
        "argv": sys.argv,
        "config": {
            "mode": "multi_prompt" if args.multi_prompt else "batched",
            "seed": args.seed,
            "batch_size": args.batch_size,
            "num_samples": args.num_samples,
            "diffusion_steps": args.diffusion_steps,
            "num_transition_frames": args.num_transition_frames,
            "default_duration": args.duration,
            "post_processing": use_postprocess,
            "constraints_file": args.constraints_file,
            "constraints_sha256": constraints_sha,
            "export_amass": args.export_amass,
            "deterministic": args.deterministic,
            "cfg": "model_default",
        },
        "model": {"requested": args.model, "resolved": resolved_name, "fps": fps},
        "environment": collect_env(device, args.deterministic),
        "prompts": [
            {"prompt": p, "duration": d, "constraints_file": c} for (p, d, c) in lines
        ],
        "reproducibility_note": (
            "Whole-run repro: re-run `command` with identical config + hardware "
            "(use --deterministic). Per-motion repro via kimodo_gen --input_folder "
            "is exact for multi_prompt timelines and for batched runs only when "
            "batch_size==1."
        ),
    }
    (out_root / "run_info.json").write_text(json.dumps(run_info, indent=2))

    manifest: dict[str, dict] = {}

    if args.multi_prompt:
        # ---- timeline mode: one model call per prompt, num_samples variations ----
        for i, (prompt, dur, cpath) in enumerate(tqdm(lines, desc="timelines")):
            texts, seg_frames = segments_from_spec(prompt, dur, fps)
            tl_seed = args.seed + i
            seed_everything(tl_seed)
            # multi_prompt: constraint_lst is a flat list (or []), NOT per-sample.
            # Frame indices are global timeline frames; the model crops them
            # per segment.
            constraint_lst, line_cfile, line_csha = line_constraints(cpath)
            output = model(
                texts,
                seg_frames,
                constraint_lst=constraint_lst,
                num_denoising_steps=args.diffusion_steps,
                num_samples=args.num_samples,
                multi_prompt=True,
                num_transition_frames=args.num_transition_frames,
                post_processing=use_postprocess,
                return_numpy=True,
                progress_bar=lambda x: tqdm(x, leave=False),
            )
            n_out = int(output["posed_joints"].shape[0])
            seg_durs = [nf / fps for nf in seg_frames]
            for b in range(n_out):
                name = f"{i:04d}_{b:02d}" if n_out > 1 else f"{i:04d}"
                single = _slice_output_at(output, b)  # full stitched timeline (no crop)
                entry = {
                    "mode": "multi_prompt",
                    "prompt": prompt,
                    "segments": texts,
                    "segment_durations_sec": seg_durs,
                    "segment_frames": seg_frames,
                    "num_transition_frames": args.num_transition_frames,
                    "total_frames": int(single["posed_joints"].shape[0]),
                    "fps": fps,
                    "model": resolved_name,
                    "diffusion_steps": args.diffusion_steps,
                    "post_processing": use_postprocess,
                    "num_samples": args.num_samples,
                    "sample_index": b,
                    "seed_base": args.seed,
                    "timeline_seed": tl_seed,
                    "constraints_file": line_cfile,
                    "constraints_sha256": line_csha,
                    "cfg": "model_default",
                }
                repro = None
                if args.repro_dirs:
                    repro = {
                        "texts": texts,
                        "durations": seg_durs,
                        "num_samples": args.num_samples,
                        "seed": tl_seed,
                        "diffusion_steps": args.diffusion_steps,
                    }
                save_one(single, name, out_root, amass_converter, entry, manifest,
                         repro_meta=repro, constraints_file=cpath or args.constraints_file)
    else:
        # ---- default mode: independent clips, GPU-batched ----
        jobs = []  # (name, text, dur_float, constraints_path)
        for i, (prompt, dur, cpath) in enumerate(lines):
            d = float(str(dur).split()[0])  # single value in this mode
            for s in range(args.num_samples):
                name = f"{i:04d}_{s:02d}" if args.num_samples > 1 else f"{i:04d}"
                jobs.append((name, prompt, d, cpath))

        for start in tqdm(range(0, len(jobs), args.batch_size), desc="batches"):
            batch = jobs[start: start + args.batch_size]
            if not args.overwrite:
                batch = [j for j in batch if not (out_root / f"{j[0]}.npz").is_file()]
            if not batch:
                continue
            names = [j[0] for j in batch]
            texts = [j[1] for j in batch]
            num_frames = [int(j[2] * fps) for j in batch]
            batch_seed = args.seed + start
            seed_everything(batch_seed)
            batch_constraints = [line_constraints(j[3]) for j in batch]
            constraint_lst = [loaded for loaded, _, _ in batch_constraints]
            output = model(
                texts, num_frames,
                constraint_lst=constraint_lst,
                num_denoising_steps=args.diffusion_steps,
                multi_prompt=False,
                post_processing=use_postprocess,
                return_numpy=True,
                progress_bar=lambda x: tqdm(x, leave=False),
            )
            for b in range(len(texts)):
                single = _crop_output(_slice_output_at(output, b), num_frames[b])
                dur_sec = num_frames[b] / fps
                entry = {
                    "mode": "batched",
                    "prompt": texts[b],
                    "duration_sec": dur_sec,
                    "num_frames": num_frames[b],
                    "fps": fps,
                    "model": resolved_name,
                    "diffusion_steps": args.diffusion_steps,
                    "multi_prompt": False,
                    "post_processing": use_postprocess,
                    "num_samples": args.num_samples,
                    "seed_base": args.seed,
                    "batch_seed": batch_seed,
                    "batch_size": args.batch_size,
                    "batch_start": start,
                    "index_in_batch": b,
                    "constraints_file": batch_constraints[b][1],
                    "constraints_sha256": batch_constraints[b][2],
                    "cfg": "model_default",
                }
                repro = None
                if args.repro_dirs:
                    repro = {
                        "text": texts[b],
                        "duration": dur_sec,
                        "num_samples": 1,
                        "seed": batch_seed,
                        "diffusion_steps": args.diffusion_steps,
                    }
                save_one(single, names[b], out_root, amass_converter, entry, manifest,
                         repro_meta=repro, constraints_file=batch[b][3] or args.constraints_file)

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done. Wrote {len(manifest)} motion(s) + manifest.json + run_info.json to {out_root}.")


if __name__ == "__main__":
    main()
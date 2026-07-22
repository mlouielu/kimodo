#!/usr/bin/env python3
"""Colab-side Kimodo activity pipeline: GENERATE -> SCREEN -> PACK, ALL classes.

Generates every activity (boxing / jack / jump / squat) from Kimodo and screens
each clip WITHOUT a SMPL-X model (reads the plain kimodo npz `posed_joints`,
which are global joint positions). The heavy radar sim runs later on the
workstation; this hands back only the clips worth simming, organized by class.

Per-activity screening (radhar_eval/EVAL_RESULTS.md E10). The radar's +/-2.5 m/s
max unambiguous velocity means fast limbs ALIAS. Whether that's bad depends on
the class:
  * jump / squat -- the real subject is SLOW and clean, so aliasing sim is a
    mismatch: KEEP the strict alias gate, and require real vertical motion.
  * boxing / jack -- fast punches / arm swings, the REAL signal aliases too, so
    screening aliasing out would make sim LESS real: drop the alias gate, just
    require the clip stays in place and actually moves its limbs.
All classes: must stay roughly in place (subject inside the range gate) and carry
an *_amass.npz (needed downstream by to_smplx.py).

Typical Colab use:
    # generate all four classes + screen + pack + download
    python kimodo_pipeline.py --generate --activity all --num-samples 16 \
        --root kimodo_gen --pack good_motions.zip

    # just screen + pack what's already generated
    python kimodo_pipeline.py --root kimodo_gen --pack good_motions.zip
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

FPS_DEFAULT = 30.0
ALIAS = 2.5  # self-collect.cfg max unambiguous velocity (m/s)
ARM_JOINTS = [16, 17, 18, 19, 20, 21]  # SMPL-22 shoulders/elbows/wrists

# Per-activity default prompt + PASS gates. Gate keys are optional:
#   max_alias  : alias_frac must be <= this   (drop clips that over-alias)
#   min_vspan  : root vertical range >= this   (it actually jumps/squats)
#   max_lateral: root horizontal drift <= this (stays in place)
#   min_limb   : mean arm-joint speed >= this  (it actually moves its arms)
# NOTE: no max_lateral gate — horizontal drift is removed downstream by
# to_smplx.py --recenter (subject pinned in place), so wandering clips (e.g.
# shadowboxing footwork) are fixed, not rejected. `lateral` stays in the table
# as a diagnostic only.
ACTIVITIES = {
    "jump": dict(
        prompt="A person bounces lightly up and down on the spot, arms swinging naturally.",
        gates=dict(max_alias=0.15, min_vspan=0.05),
    ),
    "squat": dict(
        prompt="A person slowly squats down and stands back up repeatedly, staying in place.",
        gates=dict(max_alias=0.20, min_vspan=0.10),
    ),
    "boxing": dict(
        prompt="A person shadowboxes in place, throwing steady punches with both hands.",
        gates=dict(min_limb=0.5),   # fast arms OK — real aliases too
    ),
    "jack": dict(
        prompt="A person does jumping jacks in place, arms going up and down.",
        gates=dict(min_limb=0.5),   # fast arms OK
    ),
}


# --------------------------------------------------------------------------- #
# MULTI-ACTIVITY SEQUENCES (clinical ADL + falls) with PER-ACTIVITY DURATIONS.
# Kimodo takes one sentence per activity + `--duration "d1 d2 ..."`, so we get the
# EXACT per-activity timeline -> dense per-frame labels FOR FREE (the thing that is
# expensive/impossible to annotate in real data). Each entry:
#   sentences  : one "A person ..." sentence per activity (joined for the prompt)
#   activities : the label per activity (the frame-label vocabulary)
#   durations  : seconds per activity (the kimodo --duration string)
# --------------------------------------------------------------------------- #
SEQUENCES = {
    "adl_sit_stand": dict(
        sentences=["A person walks in", "A person sits down on a chair",
                   "A person stands up from the chair", "A person walks out"],
        activities=["walk-in", "chair-sit-down", "chair-stand-up", "walk-out"],
        durations=[2.0, 2.0, 2.0, 2.0]),
    "fall_from_chair": dict(
        sentences=["A person walks in", "A person sits down on a chair",
                   "A person suddenly falls down to the floor from the chair",
                   "A person stands up from the floor", "A person walks out"],
        activities=["walk-in", "chair-sit-down", "fall-down", "floor-stand-up", "walk-out"],
        durations=[2.0, 2.0, 3.0, 2.0, 2.0]),
    "fall_standing": dict(
        sentences=["A person walks in", "A person stands still for a moment",
                   "A person loses balance and collapses to the ground",
                   "A person stands up from the floor", "A person walks out"],
        activities=["walk-in", "standing", "fall-down", "floor-stand-up", "walk-out"],
        durations=[2.0, 2.0, 3.0, 2.0, 2.0]),
    "fall_forward": dict(
        sentences=["A person walks in", "A person trips and falls forward onto the floor",
                   "A person stands up from the floor", "A person walks out"],
        activities=["walk-in", "fall-down", "floor-stand-up", "walk-out"],
        durations=[2.0, 3.0, 2.0, 2.0]),
    "near_fall_sit": dict(   # HARD NEGATIVE: fast controlled sit, NOT a fall
        sentences=["A person walks in", "A person sits down quickly on a chair",
                   "A person stands up from the chair", "A person walks out"],
        activities=["walk-in", "chair-sit-down", "chair-stand-up", "walk-out"],
        durations=[2.0, 2.0, 2.0, 2.0]),
    "near_fall_liedown": dict(  # HARD NEGATIVE: deliberate lie-down, NOT a fall
        sentences=["A person walks in", "A person lies down on the floor deliberately",
                   "A person stands up from the floor", "A person walks out"],
        activities=["walk-in", "lie-down", "floor-stand-up", "walk-out"],
        durations=[2.0, 3.0, 2.0, 2.0]),
}


def _gen_sequence_one(args, name):
    s = SEQUENCES[name]
    prompt = ". ".join(s["sentences"]) + "."
    dur = " ".join(str(d) for d in s["durations"])
    out = os.path.join(args.root, name)
    cmd = [args.python, args.gen_script,
           "--model", args.model, "--export_amass", "--overwrite",
           "--duration", dur, "--num_samples", str(args.num_samples),
           "--prompts", prompt, "--output", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return f"[sequence {name}] FAILED\n{r.stderr[-600:]}"
    write_timelines(out, s, args.fps)
    return f"[sequence {name}] generated {args.num_samples} sample(s) + timelines -> {out}"


def generate_sequences(args, names):
    """Generate multi-activity sequences via kimodo, in parallel (args.jobs)."""
    print(f"generating {len(names)} sequence(s) with {args.jobs} parallel job(s)")
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for f in as_completed([ex.submit(_gen_sequence_one, args, n) for n in names]):
            print(f.result(), flush=True)


def write_timelines(out_dir, seq, fps):
    """For each generated plain npz, save <stem>_timeline.json with frame-level
    labels derived from the per-activity durations (rescaled to actual frame count)."""
    durs = np.array(seq["durations"], float)
    cum = np.concatenate([[0.0], np.cumsum(durs)]) / durs.sum()      # cumulative fraction
    for f in find_plain_npz(out_dir):
        d = np.load(f, allow_pickle=True)
        if "posed_joints" not in set(d.files):
            continue
        F = int(d["posed_joints"].shape[0])
        bnd = [int(round(c * F)) for c in cum]                       # frame boundaries
        segments = [{"activity": a, "start": bnd[i], "end": bnd[i + 1]}
                    for i, a in enumerate(seq["activities"])]
        per_frame = np.empty(F, object)
        for seg in segments:
            per_frame[seg["start"]:seg["end"]] = seg["activity"]
        stem = os.path.splitext(f)[0]
        with open(stem + "_timeline.json", "w") as fh:
            json.dump({"activities": seq["activities"], "durations": seq["durations"],
                       "n_frames": F, "fps": fps, "segments": segments,
                       "per_frame_labels": [str(x) for x in per_frame]}, fh, indent=2)
        print(f"    timeline {os.path.basename(stem)}: {F} frames, "
              f"segments={[(s['activity'], s['start'], s['end']) for s in segments]}")


# --------------------------------------------------------------------------- #
# Screening (no SMPL-X model — plain kimodo npz posed_joints)
# --------------------------------------------------------------------------- #
def joint_profile(npz_path, fps=FPS_DEFAULT):
    d = np.load(npz_path, allow_pickle=True)
    if "posed_joints" not in set(d.files):
        return None  # an *_amass.npz or non-kimodo npz
    J = d["posed_joints"].astype(np.float32)   # (T,22,3) GLOBAL (pelvis==root)
    if J.shape[0] < 3:
        return None
    root = J[:, 0]
    vel = np.linalg.norm(np.diff(J, axis=0), axis=2) * fps   # (T-1,22)
    arm = [j for j in ARM_JOINTS if j < J.shape[1]]
    # Kimodo posed_joints are Y-UP (the AMASS export is Z-up; different frame).
    # Vertical span = Y; horizontal drift = X,Z. Velocities use the 3-D norm so
    # they are axis-independent.
    return dict(
        frames=J.shape[0],
        peak=float(vel.max()),
        alias_frac=float((vel.max(1) > ALIAS).mean()),
        vspan=float(np.ptp(root[:, 1])),
        lateral=float(np.hypot(np.ptp(root[:, 0]), np.ptp(root[:, 2]))),
        mean_speed=float(vel.mean()),
        limb_speed=float(vel[:, arm].mean()) if arm else 0.0,
    )


def passes(prof, gates):
    if "max_alias" in gates and prof["alias_frac"] > gates["max_alias"]:
        return False
    if "min_vspan" in gates and prof["vspan"] < gates["min_vspan"]:
        return False
    if "max_lateral" in gates and prof["lateral"] > gates["max_lateral"]:
        return False
    if "min_limb" in gates and prof["limb_speed"] < gates["min_limb"]:
        return False
    return True


def activity_of(root, npz_path):
    """First path component under root == activity subdir name."""
    parts = os.path.relpath(npz_path, root).split(os.sep)
    return parts[0] if parts else "?"


def find_plain_npz(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True)):
        if f.endswith(("_amass.npz", "_mesh.npz")):
            continue
        out.append(f)
    return out


def load_prompts(root):
    prompts = {}
    for mf in glob.glob(os.path.join(root, "**", "manifest.json"), recursive=True):
        try:
            man = json.loads(open(mf).read())
        except Exception:
            continue
        d = os.path.dirname(mf)
        for stem, meta in man.items():
            if isinstance(meta, dict) and "prompt" in meta:
                prompts[os.path.join(d, stem)] = meta["prompt"]
    return prompts


def amass_sibling(plain_npz):
    stem = os.path.splitext(plain_npz)[0]
    c = stem + "_amass.npz"
    return c if os.path.exists(c) else None


def screen(root, fps):
    prompts = load_prompts(root)
    rows = []
    for f in find_plain_npz(root):
        p = joint_profile(f, fps)
        if p is None:
            continue
        act = activity_of(root, f)
        gates = ACTIVITIES.get(act, {}).get("gates", dict(max_lateral=0.40))
        p.update(npz=f, amass=amass_sibling(f), activity=act,
                 prompt=prompts.get(os.path.splitext(f)[0], "?"))
        p["PASS"] = passes(p, gates) and p["amass"] is not None
        rows.append(p)
    rows.sort(key=lambda r: (r["activity"], -r["PASS"], -r["limb_speed"]))
    return rows


def rel(root, path):
    return os.path.relpath(path, root)


def print_table(rows, root):
    if not rows:
        return
    print(f"{'clip':38s} {'act':>6s} {'peak':>5s} {'alias%':>6s} {'vspan':>6s} "
          f"{'lat':>5s} {'limbv':>6s}  PASS")
    for r in rows:
        tag = "YES" if r["PASS"] else ("no-amass" if r["amass"] is None else ".")
        print(f"{rel(root, r['npz']):38s} {r['activity']:>6s} {r['peak']:5.2f} "
              f"{r['alias_frac']*100:5.0f}% {r['vspan']:6.2f} {r['lateral']:5.2f} "
              f"{r['limb_speed']:6.2f}  {tag}")
    # per-activity yield
    print("\nper-activity yield (pass/total):")
    acts = {}
    for r in rows:
        acts.setdefault(r["activity"], [0, 0])
        acts[r["activity"]][0] += int(r["PASS"]); acts[r["activity"]][1] += 1
    for a, (p, t) in sorted(acts.items()):
        g = ACTIVITIES.get(a, {}).get("gates", {})
        print(f"  {a:8s} {p}/{t}   gates={g}")


# --------------------------------------------------------------------------- #
# Generation (calls YOUR gen.py wrapper) — one activity per output subdir
# --------------------------------------------------------------------------- #
def _gen_activity_one(args, a):
    prompt = args.prompt_override or ACTIVITIES[a]["prompt"]
    out = os.path.join(args.root, a)
    cmd = [args.python, args.gen_script,
           "--model", args.model, "--export_amass", "--overwrite",
           "--duration", str(args.duration),
           "--num_samples", str(args.num_samples),
           "--prompts", prompt, "--output", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (f"[generate {a}] FAILED\n{r.stderr[-600:]}" if r.returncode
            else f"[generate {a}] {args.num_samples} sample(s) -> {out}")


def generate(args, acts):
    print(f"generating {len(acts)} activity(ies) with {args.jobs} parallel job(s)")
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for f in as_completed([ex.submit(_gen_activity_one, args, a) for a in acts]):
            print(f.result(), flush=True)


# --------------------------------------------------------------------------- #
# Packing
# --------------------------------------------------------------------------- #
def pack(rows, root, zip_path, keep_all=False):
    picks = rows if keep_all else [r for r in rows if r["PASS"]]
    report = [{k: r[k] for k in ("activity", "peak", "alias_frac", "vspan",
                                 "lateral", "mean_speed", "limb_speed", "PASS", "prompt")}
              | {"npz": rel(root, r["npz"]),
                 "amass": rel(root, r["amass"]) if r["amass"] else None}
              for r in rows]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for r in picks:
            for f in (r["npz"], r["amass"]):
                if f and os.path.exists(f):
                    z.write(f, rel(root, f))
        z.writestr("screen_report.json", json.dumps(report, indent=2))
    per = {}
    for r in picks:
        per[r["activity"]] = per.get(r["activity"], 0) + 1
    print(f"\npacked {len(picks)} clip(s) -> {zip_path}   by class: {per}")
    return zip_path


def maybe_colab_download(path):
    try:
        from google.colab import files  # type: ignore
        files.download(path)
        print(f"(triggered Colab download of {path})")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="kimodo_gen")
    ap.add_argument("--fps", type=float, default=FPS_DEFAULT)
    ap.add_argument("--activity", default="all",
                    help="comma list of {boxing,jack,jump,squat} or 'all'")
    # generation
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--sequence", default=None,
                    help="comma list of multi-activity sequences (or 'all'): "
                         + ",".join(SEQUENCES))
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("KIMODO_JOBS", "1")),
                    help="parallel generation jobs (H100: try 4-8; each loads its own model)")
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--model", default="kimodo-smplx-rp",
                    help="MUST be SMPL-X for AMASS export")
    ap.add_argument("--prompt-override", default=None,
                    help="use this prompt for ALL selected activities (else per-class default)")
    ap.add_argument("--gen-script", default="gen.py")
    ap.add_argument("--python", default=sys.executable)
    # packing
    ap.add_argument("--pack", default=None)
    ap.add_argument("--keep-all", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    # ---- multi-activity SEQUENCE mode (clinical ADL + falls, dense frame labels) ----
    if args.sequence:
        seqs = (list(SEQUENCES) if args.sequence == "all"
                else [s.strip() for s in args.sequence.split(",") if s.strip()])
        unknown = [s for s in seqs if s not in SEQUENCES]
        if unknown:
            raise SystemExit(f"unknown sequences {unknown}; known: {list(SEQUENCES)}")
        if "smplx" not in args.model.lower():
            print(f"WARNING: --model {args.model} is not SMPL-X; AMASS export "
                  f"(needed downstream) only happens for kimodo-smplx-rp.")
        generate_sequences(args, seqs)
        print("\nSequence generation done. Each sample has an *_amass.npz (-> to_smplx.py)"
              " and a *_timeline.json (dense per-frame activity labels).")
        return

    acts = (list(ACTIVITIES) if args.activity == "all"
            else [a.strip() for a in args.activity.split(",") if a.strip()])
    unknown = [a for a in acts if a not in ACTIVITIES]
    if unknown:
        raise SystemExit(f"unknown activities {unknown}; known: {list(ACTIVITIES)}")

    if args.generate:
        if "smplx" not in args.model.lower():
            print(f"WARNING: --model {args.model} is not SMPL-X; AMASS export "
                  f"(needed downstream) only happens for kimodo-smplx-rp.")
        generate(args, acts)

    rows = screen(args.root, args.fps)
    if not rows:
        raise SystemExit(f"No plain kimodo npz (with posed_joints) under {args.root}.")
    print_table(rows, args.root)

    if args.pack:
        pack(rows, args.root, args.pack, keep_all=args.keep_all)
        if not args.no_download:
            maybe_colab_download(args.pack)


if __name__ == "__main__":
    main()

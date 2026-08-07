# Radar-oriented motion corpus

`kimodo_radar` builds a motion bank for mmWave simulation in five explicit
stages:

1. rank candidate activities from the public Kimodo/SEED text corpus;
2. generate several prompt and seed variations with Kimodo-SMPL-X;
3. reject semantically wrong or unsuitable kinematics before RF rendering;
4. inspect front/side montage videos and choose a diverse subset;
5. skin the accepted AMASS parameters into SMPL-X mesh sequences.

The audit is deliberately performed on the inexpensive 22-joint Kimodo output.
It does not claim that a motion is electromagnetically realistic or that it will
improve a downstream radar model. It prevents expensive radar simulation of
obviously wrong, wandering, duplicated, or incorrectly directed motions.

## Install

The ranking, audit, and skeleton video use the normal Kimodo dependencies. Mesh
skinning also needs the official SMPL-X Python package:

```bash
pip install -e '.[radar]'
kimodo_radar --help
```

`python -m kimodo.radar_motion` is equivalent to `kimodo_radar`. The old
`kimodo_pipeline.py` file is now a compatibility entry point rather than a
second implementation.

## 1. Rank activities from the public corpus

Kimodo's proprietary Rigplay training corpus is not distributed. The public
[SEED Timeline Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations)
provide JSONL events with descriptions and time boundaries. Optional
[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) metadata adds
structured movement, repetition, posture, and prop fields.

Download only the standalone annotation file (about 80 MB), without the motion
assets:

```bash
huggingface-cli download nvidia/SEED-Timeline-Annotations timelines.jsonl \
  --repo-type dataset --local-dir corpus/seed-timelines
```

If you have accepted the gated BONES-SEED license, its matching optional files
are `metadata/seed_metadata_v003.csv` and
`metadata/seed_metadata_v002_temporal_labels.jsonl`.

```bash
kimodo_radar rank-corpus corpus/seed-timelines/timelines.jsonl \
  --output runs/corpus_candidates.json \
  --limit 500
```

Add `--metadata-csv /path/to/seed_metadata_v003.csv` when the gated structured
metadata is available; ranking works from the standalone timelines without it.

The score favors motions which are stationary, visibly move radar-observable
body parts, repeat cleanly, need no props, use a standing posture, and have an
atomic duration. The output contains every score component, source hashes, and
a CSV for manual review. This is a text shortlist, not proof that the generated
motion follows the text.

Top corpus descriptions can be added to a generation run with
`--ranked-corpus`, `--corpus-top`, and `--corpus-minimum-score`.

## 2. Generate activities and DI-Gestures

Generate the four curated gym activities:

```bash
kimodo_radar generate \
  --motions activities \
  --samples-per-prompt 3 \
  --output runs/gym_v1 \
  --audit
```

Each activity has four deliberately different prompts. Three samples per
prompt therefore produce 12 independent clips per class. In particular,
vertical jump prompts exclude crossing/jumping-jack motion and squat prompts
require planted feet and no jumping.

Generate the six DI-Gesture classes:

```bash
kimodo_radar generate \
  --motions gestures \
  --samples-per-prompt 3 \
  --output runs/di_gesture_v1 \
  --audit
```

The supported codes are:

| Code | Gesture | Direction convention |
|---|---|---|
| PH | push | chest toward the radar |
| PL | pull | extended reach back toward the chest |
| LS | left swipe | the performing person's anatomical left |
| RS | right swipe | the performing person's anatomical right |
| CT | clockwise turn | clockwise as seen by the radar in front |
| AT | anticlockwise turn | anticlockwise as seen by the radar in front |

These definitions follow the six-class vocabulary from the
[DI-Gesture paper](https://arxiv.org/abs/2111.06195), while the prompts explicitly
request shoulder/elbow/forearm/hand motion and planted feet. Kimodo's 22-joint
QA representation has no finger joints, so the automated test verifies wrist
travel and elbow participation—not finger articulation.

Generate the five DRAI pose classes:

```bash
kimodo_radar generate \
  --motions poses \
  --samples-per-prompt 3 \
  --output runs/drai_pose_v1 \
  --audit
```

Except for `stand_still`, each pose is generated as a three-segment
`--multi_prompt` timeline (`raise. hold. lower.`, 1.5 s + 5 s + 1.5 s) so that
the clip contains an explicit transition-free hold. The generation manifest
records the hold segment's exact frame window (`hold_start_frame`,
`hold_stop_frame`); the audit judges the arm geometry inside that window (with
a small margin against segment-boundary bleed) and the mesh export can slice
it out with `--trim hold`. Because text boundaries are nominal rather than
enforced, the audit still verifies quiescence and wrist placement instead of
trusting the timeline blindly.

Text guidance alone drifts on these classes—held arms creep above shoulder
height (a V instead of a T) and forward holds bend at the elbow—so generation
also authors automatic **hold keyframe constraints** (one `end-effector`
constraints JSON per class under `constraints/`, referenced from the timeline
prompt file). They pin both wrists, the hip height, the root position, and the
heading every 0.5 s across the margin-trimmed hold, exploiting the fact that
the smplx22 rest pose is a T-pose: the T-shape target is the identity, the
forward hold is a ±90° shoulder rotation (which geometrically forces a locked
elbow at full reach), and a hanging arm is a ±75° shoulder drop. The raise and
lower segments stay unconstrained so the transitions remain natural. Disable
with `--no-pose-constraints` to measure how far the text alone gets.

Generation loads the Kimodo model once per backend mode: plain prompts run as
one GPU-batched invocation and segmented pose timelines run as a second
`--multi_prompt` invocation. Every run writes the exact prompts, durations,
seed, model, commands, backend metadata, plain Kimodo NPZ, and AMASS NPZ. Use
`--dry-run` to inspect the plan without loading a model.

## 3. Audit correctness and diversity

Audit an existing bank without regenerating it:

```bash
kimodo_radar audit runs/gym_v1 \
  --output-dir runs/gym_v1/audit \
  --select-per-class 8 \
  --preview
```

The audit checks:

- fixed-position root drift and large body yaw;
- malformed skeletons through body-scale and bone-length consistency checks;
- class-specific vertical, knee, foot, arm, and coordination behavior;
- PH/PL/LS/RS direction and CT/AT signed loop direction;
- pose hold duration, arm steadiness, and wrist geometry inside the
  transition-free hold window;
- full-arm gesture participation via wrist and elbow paths;
- peak velocity and the fraction above a configurable radar velocity limit;
- contact-conditioned foot skate (reported as a review warning);
- missing AMASS siblings;
- duplicate-like motion using body-relative, time-resampled kinematics.

Selection starts from the highest-quality passing clip and uses farthest-point
selection to retain distinct clips. A generated clip—not overlapping windows
from one clip—is the independence unit.

Outputs are `motion_audit.json`, a flat `motion_audit.csv`, a montage MP4, and
mid-motion PNG posters. Red tiles fail, amber tiles need review, and green tiles
pass. Front and side views preserve root drift and use one sequence-level floor
offset, so the preview does not silently hide wandering, jumping, or foot skate.

Absolute radar-to-human placement is a scene concern: the audit checks that the
person does not turn substantially during a gesture, but SM3D must still place
the radar and initial human boresight face-to-face.

## 4. Re-render a saved audit

```bash
kimodo_radar preview runs/gym_v1/audit/motion_audit.json \
  --output runs/gym_v1/audit/selected.mp4 \
  --mode selected \
  --columns 4 --rows 2
```

Use `--mode all` for correctness review and `--mode selected` to inspect only
the proposed diverse subset.

## 5. Export SMPL-X mesh sequences

The model directory must contain `smplx/SMPLX_NEUTRAL.npz` (and any requested
gender variants). For example, if the file is
`/mnt/e2tb/unc/mmwave/models/smplx/SMPLX_NEUTRAL.npz`, pass the parent models
directory:

```bash
kimodo_radar mesh runs/gym_v1/audit/motion_audit.json \
  --output runs/gym_v1/meshes \
  --smplx-model-dir /mnt/e2tb/unc/mmwave/models \
  --selection selected \
  --format npz
```

The compact NPZ contains `vertices[T,V,3]`, constant `faces[F,3]`, and JSON
metadata. `--format obj` emits one OBJ per frame. Grounding uses one vertical
offset for the entire sequence. Optional `--recenter-horizontal` likewise
applies one rigid horizontal offset and preserves frame-to-frame translation;
it never pins the person independently in every frame.

`--trim hold` exports only the audited transition-free hold window of pose
classes (the raise and lower transitions are dropped before SMPL-X skinning,
so no forward passes are spent on discarded frames and grounding uses the kept
frames only). Clips without a hold window—activities, gestures, corpus
motions—are exported in full, and each mesh record notes `trimmed_to_hold`
plus the source frame range.

## Output layout

```text
run/
  generation_plan.json
  generation_prompts.txt
  generation_timelines.txt
  generation_command.json
  constraints/
    t_shape.json
  manifest.json
  boxing/
    boxing__p00__s00.npz
    boxing__p00__s00_amass.npz
  PH/
    PH__p00__s00.npz
    PH__p00__s00_amass.npz
  metadata/backend/
  audit/
    motion_audit.json
    motion_audit.csv
    motion_qa.mp4
```

Keep the complete generated bank and the audit report. Render radar only for a
frozen selected manifest, and record any later manual exclusions separately so
the corpus decision remains reproducible.

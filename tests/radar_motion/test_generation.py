from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from kimodo.radar_motion.catalog import resolve_motion_specs
from kimodo.radar_motion.generation import (
    _organize_backend_outputs,
    build_generation_plan,
    run_generation,
)


class GenerationTest(unittest.TestCase):
    def test_plan_uses_prompt_variants_and_one_backend_invocation(self) -> None:
        plan = build_generation_plan(
            resolve_motion_specs(["PH", "jump"]),
            samples_per_prompt=2,
            model="kimodo-smplx-rp",
            seed=17,
        )
        self.assertEqual(len(plan.prompts), 7)
        self.assertEqual(plan.to_dict()["expected_motion_count"], 14)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            result = run_generation(plan, output, dry_run=True)
            self.assertEqual(len(result["commands"]), 1)
            argv = result["commands"][0]["argv"]
            self.assertEqual(argv.count("gen.py"), 0)
            self.assertEqual(sum(value.endswith("gen.py") for value in argv), 1)
            self.assertEqual(argv.count("--prompt_file"), 1)
            self.assertIn("--export_amass", argv)
            self.assertNotIn("--multi_prompt", argv)
            self.assertFalse(output.exists())

    def test_segmented_poses_run_as_a_separate_timeline_invocation(self) -> None:
        plan = build_generation_plan(
            resolve_motion_specs(["PH", "t_shape"]),
            samples_per_prompt=2,
            model="kimodo-smplx-rp",
        )
        timeline = [prompt for prompt in plan.prompts if prompt.segment_durations]
        self.assertEqual([prompt.motion_key for prompt in timeline], ["t_shape"])
        self.assertEqual(timeline[0].hold_segment, 1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            result = run_generation(plan, output, dry_run=True)
            by_group = {command["group"]: command["argv"] for command in result["commands"]}
            self.assertEqual(set(by_group), {"batched", "timeline"})
            self.assertNotIn("--multi_prompt", by_group["batched"])
            self.assertIn("--multi_prompt", by_group["timeline"])
            self.assertEqual(
                result["pose_constraint_files"], {"t_shape": "constraints/t_shape.json"}
            )

    def test_generation_refuses_to_mix_with_an_existing_run(self) -> None:
        plan = build_generation_plan(
            resolve_motion_specs(["PH"]),
            samples_per_prompt=1,
            model="kimodo-smplx-rp",
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            output.mkdir()
            (output / "existing-motion.npz").touch()
            with self.assertRaises(FileExistsError):
                run_generation(plan, output)

    def test_unbalanced_backend_manifest_fails_before_moving_files(self) -> None:
        plan = build_generation_plan(
            resolve_motion_specs(["PH"]),
            samples_per_prompt=1,
            model="kimodo-smplx-rp",
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            raw = output / "_backend_output"
            raw.mkdir(parents=True)
            manifest = {}
            for index in range(3):
                stem = f"{index:04d}"
                manifest[stem] = {"prompt": plan.prompts[0].prompt}
                (raw / f"{stem}.npz").touch()
                (raw / f"{stem}_amass.npz").touch()
            (raw / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "unbalanced"):
                _organize_backend_outputs(plan, output_root=output, raw_outputs=[raw])
            self.assertFalse((output / "PH").exists())

    def test_backend_outputs_are_organized_with_reproducible_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend = root / "fake_backend.py"
            backend.write_text(
                textwrap.dedent(
                    """
                    import argparse
                    import json
                    from pathlib import Path
                    import numpy as np

                    parser = argparse.ArgumentParser(add_help=False)
                    parser.add_argument("--prompt_file")
                    parser.add_argument("--output")
                    parser.add_argument("--num_samples", type=int)
                    parser.add_argument("--multi_prompt", action="store_true")
                    args, _ = parser.parse_known_args()
                    output = Path(args.output)
                    output.mkdir(parents=True)
                    manifest = {}
                    lines = []
                    for line in Path(args.prompt_file).read_text().splitlines():
                        parts = line.split(" | ")
                        prompt, durations = parts[0], parts[1]
                        constraints = parts[2] if len(parts) > 2 else None
                        if constraints is not None:
                            base = Path(args.prompt_file).resolve().parent
                            assert (base / constraints).is_file(), constraints
                        lines.append((prompt, durations))
                    for prompt_index, (prompt, durations) in enumerate(lines):
                        for sample_index in range(args.num_samples):
                            stem = f"{prompt_index:04d}_{sample_index:02d}"
                            np.savez(output / f"{stem}.npz", posed_joints=np.zeros((3, 22, 3)))
                            np.savez(
                                output / f"{stem}_amass.npz",
                                trans=np.zeros((3, 3)),
                                poses=np.zeros((3, 165)),
                            )
                            entry = {"prompt": prompt, "sample_index": sample_index}
                            if args.multi_prompt:
                                entry["fps"] = 30.0
                                entry["segment_frames"] = [
                                    int(float(value) * 30.0) for value in durations.split()
                                ]
                            manifest[stem] = entry
                    (output / "manifest.json").write_text(json.dumps(manifest))
                    (output / "run_info.json").write_text("{}")
                    """
                ),
                encoding="utf-8",
            )
            plan = build_generation_plan(
                resolve_motion_specs(["PH", "t_shape"]),
                samples_per_prompt=2,
                model="kimodo-smplx-rp",
            )
            output = root / "generated"
            manifest = run_generation(plan, output, python=sys.executable, backend=backend)
            self.assertEqual(len(manifest), 8)
            self.assertTrue((output / "PH" / "PH__p00__s00.npz").is_file())
            self.assertTrue((output / "PH" / "PH__p02__s01_amass.npz").is_file())
            self.assertTrue((output / "t_shape" / "t_shape__p00__s01.npz").is_file())
            self.assertTrue((output / "metadata" / "backend" / "batched" / "run_info.json").is_file())
            self.assertTrue((output / "metadata" / "backend" / "timeline" / "run_info.json").is_file())
            self.assertTrue((output / "constraints" / "t_shape.json").is_file())
            timeline_lines = (output / "generation_timelines.txt").read_text().splitlines()
            self.assertTrue(all(line.endswith("| constraints/t_shape.json") for line in timeline_lines))
            self.assertFalse((output / "_backend_output").exists())
            gesture = manifest["PH/PH__p00__s00"]
            self.assertNotIn("hold_start_frame", gesture)
            pose = manifest["t_shape/t_shape__p00__s00"]
            self.assertEqual(pose["hold_segment"], 1)
            self.assertEqual(pose["hold_start_frame"], 45)
            self.assertEqual(pose["hold_stop_frame"], 195)


if __name__ == "__main__":
    unittest.main()

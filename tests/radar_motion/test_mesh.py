from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from kimodo.radar_motion.mesh import (
    amass_to_vertices,
    load_amass_parameters,
    save_mesh_sequence,
)


class MeshExportTest(unittest.TestCase):
    def test_empty_amass_motion_is_rejected_early(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty_amass.npz"
            np.savez(
                path,
                trans=np.zeros((0, 3), dtype=np.float32),
                poses=np.zeros((0, 165), dtype=np.float32),
            )
            with self.assertRaisesRegex(ValueError, "T>0"):
                load_amass_parameters(path, recenter_horizontal=False)

    def test_skinning_pads_a_partial_final_chunk_without_exporting_padding(self) -> None:
        class FakeOutput:
            def __init__(self, vertices: torch.Tensor) -> None:
                self.vertices = vertices

        class FakeModel:
            num_expression_coeffs = 10
            faces = np.array(((0, 1, 2),), dtype=np.int64)

            def __init__(self, batch_size: int) -> None:
                self.batch_size = batch_size
                self.batch_sizes = []

            def __call__(self, **values):
                sizes = {len(value) for value in values.values()}
                if sizes != {self.batch_size}:
                    raise AssertionError(sizes)
                self.batch_sizes.append(self.batch_size)
                frame = values["transl"][:, None, :]
                return FakeOutput(frame.repeat(1, 3, 1))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "motion_amass.npz"
            frames = 5
            np.savez(
                path,
                trans=np.arange(frames * 3, dtype=np.float32).reshape(frames, 3),
                poses=np.zeros((frames, 165), dtype=np.float32),
                betas=np.zeros(16, dtype=np.float32),
            )
            created = []

            def create(*_args, **kwargs):
                model = FakeModel(kwargs["batch_size"])
                created.append(model)
                return model

            fake_smplx = mock.Mock(create=create)
            with mock.patch.dict("sys.modules", {"smplx": fake_smplx}):
                vertices, faces, metadata = amass_to_vertices(
                    path,
                    root,
                    ground=False,
                    chunk_frames=3,
                )
            self.assertEqual(vertices.shape, (frames, 3, 3))
            self.assertEqual(created[0].batch_sizes, [3, 3])
            np.testing.assert_array_equal(faces, FakeModel.faces)
            self.assertEqual(metadata["frames"], frames)

    def test_frame_range_slices_before_skinning_and_grounds_kept_frames_only(self) -> None:
        class FakeOutput:
            def __init__(self, vertices: torch.Tensor) -> None:
                self.vertices = vertices

        class FakeModel:
            num_expression_coeffs = 10
            faces = np.array(((0, 1, 2),), dtype=np.int64)

            def __init__(self, batch_size: int) -> None:
                self.batch_size = batch_size
                self.skinned_frames = 0

            def __call__(self, **values):
                self.skinned_frames += self.batch_size
                frame = values["transl"][:, None, :]
                return FakeOutput(frame.repeat(1, 3, 1))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "motion_amass.npz"
            frames = 10
            trans = np.zeros((frames, 3), dtype=np.float32)
            trans[:, 2] = np.arange(frames)  # transition frames sit lowest
            np.savez(
                path,
                trans=trans,
                poses=np.zeros((frames, 165), dtype=np.float32),
                betas=np.zeros(16, dtype=np.float32),
            )
            created = []

            def create(*_args, **kwargs):
                model = FakeModel(kwargs["batch_size"])
                created.append(model)
                return model

            fake_smplx = mock.Mock(create=create)
            with mock.patch.dict("sys.modules", {"smplx": fake_smplx}):
                vertices, _, metadata = amass_to_vertices(
                    path,
                    root,
                    ground=True,
                    chunk_frames=4,
                    frame_range=(3, 7),
                )
            self.assertEqual(vertices.shape[0], 4)
            self.assertEqual(created[0].skinned_frames, 4)
            self.assertEqual(metadata["frames"], 4)
            self.assertEqual(metadata["source_frames"], frames)
            self.assertEqual(metadata["source_frame_range"], [3, 7])
            # Ground offset comes from kept frame 3, not discarded frame 0.
            self.assertEqual(metadata["ground_offset_removed_m"], 3.0)
            with mock.patch.dict("sys.modules", {"smplx": fake_smplx}):
                with self.assertRaisesRegex(ValueError, "frame_range"):
                    amass_to_vertices(path, root, frame_range=(3, 11))

    def test_packed_amass_loader_preserves_motion_when_recentering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion_amass.npz"
            trans = np.array(
                ((5.0, -3.0, 0.0), (5.2, -2.9, 0.1), (5.4, -2.8, 0.2)),
                dtype=np.float32,
            )
            poses = np.arange(3 * 165, dtype=np.float32).reshape(3, 165) / 1_000
            np.savez(
                path,
                trans=trans,
                poses=poses,
                betas=np.zeros(16, dtype=np.float32),
                gender=np.array("neutral"),
                mocap_frame_rate=np.array(30.0),
            )
            parts, centered, betas, gender, fps = load_amass_parameters(path, recenter_horizontal=True)
            np.testing.assert_allclose(centered[0, :2], 0.0)
            np.testing.assert_allclose(np.diff(centered[:, :2], axis=0), np.diff(trans[:, :2], axis=0))
            np.testing.assert_allclose(parts["body_pose"], poses[:, 3:66])
            self.assertEqual(len(betas), 16)
            self.assertEqual(gender, "neutral")
            self.assertEqual(fps, 30.0)

    def test_compact_mesh_sequence_is_self_describing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mesh.npz"
            vertices = np.zeros((2, 4, 3), dtype=np.float32)
            faces = np.array(((0, 1, 2), (0, 2, 3)), dtype=np.int64)
            result = save_mesh_sequence(
                output,
                vertices,
                faces,
                {"fps": 30.0, "grounded_with_one_sequence_offset": True},
                output_format="npz",
            )
            self.assertEqual(result["format"], "compressed_vertices_npz")
            with np.load(output, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["faces"], faces)
                metadata = json.loads(str(archive["metadata_json"]))
            self.assertTrue(metadata["grounded_with_one_sequence_offset"])


if __name__ == "__main__":
    unittest.main()

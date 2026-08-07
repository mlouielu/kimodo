# SPDX-License-Identifier: Apache-2.0
"""AMASS SMPL-X parameters to compact or OBJ mesh sequences."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np


def _decode_gender(value: object) -> str:
    array = np.asarray(value)
    item = array.item() if array.ndim == 0 else array.tolist()
    if isinstance(item, bytes):
        item = item.decode()
    gender = str(item).lower().strip()
    return gender if gender in {"male", "female", "neutral"} else "neutral"


def load_amass_parameters(
    path: Path,
    *,
    recenter_horizontal: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, str, float]:
    """Load packed or unpacked AMASS/SMPL-X arrays without changing pose."""

    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        arrays = {key: archive[key] for key in archive.files}
    if "trans" not in arrays:
        raise ValueError(f"{path} is missing AMASS trans")
    trans = np.asarray(arrays["trans"], dtype=np.float32).copy()
    if trans.ndim != 2 or trans.shape[1] != 3 or len(trans) == 0:
        raise ValueError(f"AMASS trans must have shape [T,3] with T>0, got {trans.shape}")
    if not np.isfinite(trans).all():
        raise ValueError("AMASS trans contains non-finite values")
    if recenter_horizontal:
        # AMASS is Z-up, so X/Y are the ground plane. Apply one rigid offset
        # to the full sequence; never erase frame-to-frame translation.
        trans[:, :2] -= trans[[0], :2]
    frames = len(trans)
    betas = np.asarray(arrays.get("betas", np.zeros(16)), dtype=np.float32).reshape(-1)
    if len(betas) == 0 or not np.isfinite(betas).all():
        raise ValueError("AMASS betas must be a non-empty finite vector")
    gender = _decode_gender(arrays.get("gender", "neutral"))
    fps = float(np.asarray(arrays.get("mocap_frame_rate", 30.0)).reshape(-1)[0])
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"AMASS mocap_frame_rate must be positive, got {fps}")

    def zeros(width: int) -> np.ndarray:
        return np.zeros((frames, width), dtype=np.float32)

    if "poses" in keys:
        poses = np.asarray(arrays["poses"], dtype=np.float32)
        if poses.shape[1] < 66:
            raise ValueError(f"packed poses must have at least 66 values, got {poses.shape}")
        parts = {
            "global_orient": poses[:, :3],
            "body_pose": poses[:, 3:66],
            "jaw_pose": poses[:, 66:69] if poses.shape[1] >= 69 else zeros(3),
            "leye_pose": poses[:, 69:72] if poses.shape[1] >= 72 else zeros(3),
            "reye_pose": poses[:, 72:75] if poses.shape[1] >= 75 else zeros(3),
            "left_hand_pose": poses[:, 75:120] if poses.shape[1] >= 120 else zeros(45),
            "right_hand_pose": poses[:, 120:165] if poses.shape[1] >= 165 else zeros(45),
        }
    else:
        if "root_orient" not in arrays or "pose_body" not in arrays:
            raise ValueError(f"{path} is missing root_orient or pose_body")
        eyes = np.asarray(arrays.get("pose_eye", zeros(6)), dtype=np.float32)
        hands = np.asarray(arrays.get("pose_hand", zeros(90)), dtype=np.float32)
        parts = {
            "global_orient": np.asarray(arrays["root_orient"], dtype=np.float32),
            "body_pose": np.asarray(arrays["pose_body"], dtype=np.float32),
            "jaw_pose": np.asarray(arrays.get("pose_jaw", zeros(3)), dtype=np.float32),
            "leye_pose": eyes[:, :3],
            "reye_pose": eyes[:, 3:6],
            "left_hand_pose": hands[:, :45],
            "right_hand_pose": hands[:, 45:90],
        }
    expected_widths = {
        "global_orient": 3,
        "body_pose": 63,
        "jaw_pose": 3,
        "leye_pose": 3,
        "reye_pose": 3,
        "left_hand_pose": 45,
        "right_hand_pose": 45,
    }
    for name, values in parts.items():
        if values.shape != (frames, expected_widths[name]):
            raise ValueError(f"{name} must have shape {(frames, expected_widths[name])}, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values")
    return parts, trans, betas, gender, fps


def amass_to_vertices(
    path: Path,
    model_dir: Path,
    *,
    recenter_horizontal: bool = False,
    ground: bool = True,
    flat_hand_mean: bool = True,
    chunk_frames: int = 64,
    frame_range: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Skin one AMASS motion with the official ``smplx`` Python package.

    ``frame_range`` slices the pose parameters before skinning (half-open
    ``[start, stop)`` in source frames), so trimming a hold window never pays
    for SMPL-X forward passes on discarded transition frames and grounding is
    computed from the kept frames only.
    """

    try:
        import smplx
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "SMPL-X mesh export needs the optional `smplx` package. Install Kimodo with `pip install -e '.[radar]'`."
        ) from exc
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    parts, trans, betas, gender, fps = load_amass_parameters(path, recenter_horizontal=recenter_horizontal)
    source_frames = len(trans)
    if frame_range is not None:
        start, stop = int(frame_range[0]), int(frame_range[1])
        if not 0 <= start < stop <= source_frames:
            raise ValueError(
                f"frame_range {frame_range} is outside the {source_frames}-frame motion {path}"
            )
        trans = trans[start:stop]
        parts = {name: values[start:stop] for name, values in parts.items()}
    model = smplx.create(
        str(model_dir),
        model_type="smplx",
        gender=gender,
        num_betas=len(betas),
        use_pca=False,
        flat_hand_mean=flat_hand_mean,
        batch_size=min(chunk_frames, len(trans)),
    )
    model_batch_size = min(chunk_frames, len(trans))
    vertices = []

    def tensor(values: np.ndarray):
        return torch.as_tensor(values, dtype=torch.float32)

    def padded_chunk(values: np.ndarray, start: int, stop: int) -> np.ndarray:
        chunk = values[start:stop]
        missing = model_batch_size - len(chunk)
        if missing:
            chunk = np.concatenate([chunk, np.repeat(chunk[[-1]], missing, axis=0)], axis=0)
        return chunk

    with torch.inference_mode():
        for start in range(0, len(trans), model_batch_size):
            stop = min(start + model_batch_size, len(trans))
            count = stop - start
            output = model(
                betas=tensor(np.repeat(betas[None, :], model_batch_size, axis=0)),
                expression=torch.zeros(
                    (model_batch_size, model.num_expression_coeffs),
                    dtype=torch.float32,
                ),
                transl=tensor(padded_chunk(trans, start, stop)),
                **{name: tensor(padded_chunk(values, start, stop)) for name, values in parts.items()},
            )
            vertices.append(output.vertices[:count].detach().cpu().numpy().astype(np.float32))
    vertex_array = np.concatenate(vertices, axis=0)
    ground_offset = 0.0
    if ground:
        ground_offset = float(vertex_array[:, :, 2].min())
        vertex_array[:, :, 2] -= ground_offset
    metadata = {
        "source_amass": str(path.resolve()),
        "frames": len(vertex_array),
        "source_frames": source_frames,
        "source_frame_range": None if frame_range is None else [int(frame_range[0]), int(frame_range[1])],
        "fps": fps,
        "gender": gender,
        "num_betas": len(betas),
        "vertices_per_frame": int(vertex_array.shape[1]),
        "faces": int(len(model.faces)),
        "coordinate_system": "AMASS Z-up",
        "recenter_horizontal": recenter_horizontal,
        "grounded_with_one_sequence_offset": ground,
        "ground_offset_removed_m": ground_offset,
        "flat_hand_mean": flat_hand_mean,
    }
    return vertex_array, np.asarray(model.faces, dtype=np.int64), metadata


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in vertices)
        handle.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)


def save_mesh_sequence(
    output: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    metadata: Mapping,
    *,
    output_format: str,
) -> dict:
    output_format = output_format.lower()
    if output_format == "npz":
        if output.suffix != ".npz":
            output = output.with_suffix(".npz")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                vertices=np.asarray(vertices, dtype=np.float32),
                faces=np.asarray(faces, dtype=np.int64),
                metadata_json=json.dumps(dict(metadata)),
            )
        os.replace(temporary, output)
        return {"format": "compressed_vertices_npz", "path": str(output)}
    if output_format == "obj":
        output.mkdir(parents=True, exist_ok=False)
        for frame_index, frame_vertices in enumerate(vertices):
            _write_obj(
                output / f"frame_{frame_index:04d}.obj",
                frame_vertices,
                faces,
            )
        (output / "metadata.json").write_text(json.dumps(dict(metadata), indent=2) + "\n")
        return {
            "format": "obj_sequence",
            "path": str(output),
            "frames": len(vertices),
        }
    raise ValueError("mesh output format must be npz or obj")


def export_mesh_bank(
    report: Mapping,
    output_root: Path,
    model_dir: Path,
    *,
    selection: str = "selected",
    output_format: str = "npz",
    recenter_horizontal: bool = False,
    ground: bool = True,
    chunk_frames: int = 64,
    trim: str = "none",
) -> dict:
    if trim not in {"none", "hold"}:
        raise ValueError("trim must be none or hold")
    source_root = Path(report["root"])
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for key, activity in report["activities"].items():
        for row in activity["records"]:
            include = (
                selection == "all"
                or (selection == "passing" and row["status"] != "fail")
                or (selection == "selected" and row.get("selected"))
            )
            if not include:
                continue
            if row["amass"] is None:
                raise FileNotFoundError(f"{row['motion_id']} has no AMASS sibling")
            amass_path = source_root / row["amass"]
            # Pose classes carry the audited transition-free hold window;
            # clips without one (activities, gestures) export in full.
            frame_range = None
            if trim == "hold" and row.get("hold"):
                frame_range = (row["hold"]["start_frame"], row["hold"]["stop_frame"])
            vertices, faces, metadata = amass_to_vertices(
                amass_path,
                model_dir,
                recenter_horizontal=recenter_horizontal,
                ground=ground,
                chunk_frames=chunk_frames,
                frame_range=frame_range,
            )
            destination = output_root / key / row["motion_id"]
            if output_format == "npz":
                destination = destination.with_name(f"{destination.name}_mesh.npz")
            saved = save_mesh_sequence(
                destination,
                vertices,
                faces,
                metadata,
                output_format=output_format,
            )
            records.append(
                {
                    "motion_key": key,
                    "motion_id": row["motion_id"],
                    "source_amass": str(amass_path),
                    "trimmed_to_hold": frame_range is not None,
                    **saved,
                    "metadata": metadata,
                }
            )
    manifest = {
        "format_version": 1,
        "selection": selection,
        "output_format": output_format,
        "smplx_model_dir": str(model_dir.resolve()),
        "recenter_horizontal": recenter_horizontal,
        "ground": ground,
        "trim": trim,
        "records": records,
    }
    (output_root / "mesh_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

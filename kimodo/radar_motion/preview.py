# SPDX-License-Identifier: Apache-2.0
"""Dependency-light skeleton montage video for pre-render motion QA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .validation import SMPL22, SMPL22_BONES

LEFT_JOINTS = {1, 4, 7, 10, 13, 16, 18, 20}
RIGHT_JOINTS = {2, 5, 8, 11, 14, 17, 19, 21}
STATUS_COLORS = {
    "pass": (54, 198, 112),
    "review": (242, 171, 46),
    "fail": (231, 76, 60),
}


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _load_joints(root: Path, row: Mapping) -> np.ndarray:
    with np.load(root / row["npz"], allow_pickle=False) as archive:
        joints = np.asarray(archive["posed_joints"], dtype=np.float64)
    if joints.shape[1:] != (22, 3):
        raise ValueError(f"preview needs SMPL-22 joints, got {joints.shape}")
    # Use an anatomical frame for consistent front/side views, but preserve
    # root translation so wandering and turning remain visible to the reviewer.
    first_root = joints[0, SMPL22["pelvis"]].copy()
    left_world = joints[0, SMPL22["left_hip"]] - joints[0, SMPL22["right_hip"]]
    left_world[1] = 0.0
    left_world /= np.linalg.norm(left_world).clip(1e-8)
    up_world = np.array([0.0, 1.0, 0.0])
    forward_world = np.cross(left_world, up_world)
    forward_world /= np.linalg.norm(forward_world).clip(1e-8)
    relative_world = joints - first_root[None, None, :]
    transformed = np.stack(
        [
            np.einsum("tjc,c->tj", relative_world, left_world),
            np.einsum("tjc,c->tj", relative_world, up_world),
            np.einsum("tjc,c->tj", relative_world, forward_world),
        ],
        axis=2,
    )
    # One sequence-level ground offset preserves jumps and reveals foot skate.
    transformed[:, :, 1] -= transformed[:, :, 1].min()
    return transformed


def _project(
    joints: np.ndarray,
    *,
    horizontal_axis: int,
    box: tuple[int, int, int, int],
    scale: float,
) -> np.ndarray:
    left, top, right, bottom = box
    center_x = 0.5 * (left + right)
    floor_y = bottom - 10
    points = np.empty((len(joints), 2), dtype=np.float64)
    points[:, 0] = center_x + scale * joints[:, horizontal_axis]
    points[:, 1] = floor_y - scale * joints[:, 1]
    return points


def _draw_skeleton(
    draw: ImageDraw.ImageDraw,
    points: np.ndarray,
    *,
    width: int,
) -> None:
    for parent, child in SMPL22_BONES:
        if parent in LEFT_JOINTS or child in LEFT_JOINTS:
            color = (72, 151, 255)
        elif parent in RIGHT_JOINTS or child in RIGHT_JOINTS:
            color = (255, 112, 105)
        else:
            color = (224, 232, 240)
        draw.line(
            [tuple(points[parent]), tuple(points[child])],
            fill=color,
            width=width,
        )
    radius = max(2, width)
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(242, 246, 250))


def _draw_tile(
    image: Image.Image,
    row: Mapping,
    joints: np.ndarray,
    *,
    frame_index: int,
    box: tuple[int, int, int, int],
) -> None:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = box
    status = str(row["status"])
    color = STATUS_COLORS.get(status, (160, 160, 160))
    draw.rounded_rectangle(box, radius=12, fill=(25, 31, 43), outline=color, width=3)
    header_height = 50
    draw.rectangle((left + 3, top + 3, right - 3, top + header_height), fill=(34, 42, 58))
    rank = row.get("diversity_selection_rank")
    selection = f"  SELECT {rank}" if row.get("selected") else ""
    title = f"{row['motion_id']}  {status.upper()}{selection}"
    draw.text((left + 10, top + 7), title, fill=color, font=_font(17, bold=True))
    quality = float(row["quality_score"])
    drift = float(row["metrics"]["root_horizontal_span_m"])
    draw.text(
        (left + 10, top + 29),
        f"quality {quality:4.1f}   drift {drift:.2f} m",
        fill=(191, 202, 218),
        font=_font(13),
    )

    pose = joints[min(frame_index, len(joints) - 1)]
    body_top = top + header_height + 8
    view_width = (right - left - 20) // 2
    height = bottom - body_top - 20
    scale = min(0.42 * view_width / 0.65, 0.82 * height / 1.9)
    front_box = (left + 8, body_top, left + 8 + view_width, bottom - 8)
    side_box = (left + 12 + view_width, body_top, right - 8, bottom - 8)
    floor_y = bottom - 18
    draw.line((front_box[0], floor_y, front_box[2], floor_y), fill=(89, 102, 122), width=2)
    draw.line((side_box[0], floor_y, side_box[2], floor_y), fill=(89, 102, 122), width=2)
    draw.text((front_box[0] + 5, body_top + 2), "FRONT", fill=(129, 143, 164), font=_font(11))
    draw.text((side_box[0] + 5, body_top + 2), "SIDE", fill=(129, 143, 164), font=_font(11))
    _draw_skeleton(draw, _project(pose, horizontal_axis=0, box=front_box, scale=scale), width=3)
    _draw_skeleton(draw, _project(pose, horizontal_axis=2, box=side_box, scale=scale), width=3)


def _page_rows(report: Mapping, mode: str, per_page: int) -> list[tuple[str, list[Mapping]]]:
    pages = []
    for key, activity in report["activities"].items():
        rows = list(activity["records"])
        if mode == "selected":
            rows = [row for row in rows if row.get("selected")]
        elif mode == "passing":
            rows = [row for row in rows if row["status"] != "fail"]
        elif mode != "all":
            raise ValueError("preview mode must be all, passing, or selected")
        for start in range(0, len(rows), per_page):
            pages.append((key, rows[start : start + per_page]))
    return pages


def render_audit_video(
    report: Mapping,
    output: Path,
    *,
    mode: str = "all",
    columns: int = 4,
    rows: int = 3,
    width: int = 1920,
    height: int = 1080,
    fps: int | None = None,
) -> dict:
    root = Path(report["root"])
    fps = int(round(report["fps"])) if fps is None else fps
    if columns <= 0 or rows <= 0 or fps <= 0:
        raise ValueError("preview columns, rows, and fps must be positive")
    if width < 320 or height < 240 or width % 2 or height % 2:
        raise ValueError("preview resolution must be even and at least 320x240")
    per_page = columns * rows
    pages = _page_rows(report, mode, per_page)
    if not pages:
        raise ValueError(f"no records available for preview mode {mode!r}")
    output.parent.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, np.ndarray] = {}
    for _, page in pages:
        for row in page:
            loaded[row["motion_id"]] = _load_joints(root, row)

    header = 70
    gap = 12
    tile_width = (width - gap * (columns + 1)) // columns
    tile_height = (height - header - gap * (rows + 1)) // rows
    title_font = _font(30, bold=True)
    subtitle_font = _font(16)

    container = av.open(str(output), mode="w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "medium"}
    posters = []
    total_frames = 0
    try:
        for page_index, (key, page) in enumerate(pages):
            page_frames = max(len(loaded[row["motion_id"]]) for row in page)
            poster_frame = min(page_frames // 2, page_frames - 1)
            for frame_index in range(page_frames):
                image = Image.new("RGB", (width, height), (14, 18, 27))
                draw = ImageDraw.Draw(image)
                draw.text(
                    (gap, 12), f"{key}: motion correctness and diversity QA", fill=(241, 245, 249), font=title_font
                )
                draw.text(
                    (width - 520, 18),
                    "Front + side views | red=fail, amber=review, green=pass",
                    fill=(155, 169, 190),
                    font=subtitle_font,
                )
                for index, row in enumerate(page):
                    tile_row, tile_column = divmod(index, columns)
                    left = gap + tile_column * (tile_width + gap)
                    top = header + gap + tile_row * (tile_height + gap)
                    _draw_tile(
                        image,
                        row,
                        loaded[row["motion_id"]],
                        frame_index=frame_index,
                        box=(left, top, left + tile_width, top + tile_height),
                    )
                if frame_index == poster_frame:
                    poster = output.with_name(f"{output.stem}_{key}_page{page_index + 1:02d}.png")
                    image.save(poster)
                    posters.append(str(poster))
                video_frame = av.VideoFrame.from_image(image)
                for packet in stream.encode(video_frame):
                    container.mux(packet)
                total_frames += 1
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    metadata = {
        "format_version": 1,
        "video": str(output),
        "posters": posters,
        "mode": mode,
        "fps": fps,
        "resolution": [width, height],
        "pages": len(pages),
        "total_frames": total_frames,
        "views": ["anatomical front", "anatomical side"],
        "grounding": "one sequence-level vertical offset; airborne frames preserved",
        "root_motion": "preserved so drift remains visible",
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata

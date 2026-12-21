# SPDX-License-Identifier: Apache-2.0
"""Prepare bounded RGB inputs for the OpenVINO Glimmer vision encoder."""

from __future__ import annotations

import base64
import io
import json
import math
from importlib.util import find_spec
from pathlib import Path
from typing import Any, NamedTuple


def image_tensor(image: dict):
    import numpy as np
    import openvino as ov
    from PIL import Image

    data = base64.b64decode(image["data"], validate=True)
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as source:
            if source.width * source.height > 32 * 1024 * 1024:
                raise ValueError("Image exceeds 32 megapixels")
            pixels = np.asarray(source.convert("RGB"), dtype=np.uint8)
            return ov.Tensor(pixels[None, ...], shared_memory=False)
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Cannot decode PNG or JPEG image") from error


def patch_grid(width: int, height: int, processor: dict, limit: int) -> tuple[int, int]:
    """Match the Muse Glimmer grid selection in GenAI for images and temporal pairs."""
    patch = processor["patch_size"] * processor["merge_size"]
    rows, cols = height / patch, width / patch
    if rows * cols > limit:
        rows = math.sqrt(limit * height / width)
        cols = rows * width / height
    grids = [
        (h, w)
        for h in (math.floor(rows), math.ceil(rows))
        for w in (math.floor(cols), math.ceil(cols))
        if h >= 1 and w >= 1 and h * w <= limit
    ]
    if not grids:
        raise ValueError("Image aspect ratio is outside the Glimmer patch budget")
    return min(grids, key=lambda grid: abs(grid[0] / grid[1] - height / width))


def image_positions(width: int, height: int, processor: dict) -> int:
    rows, cols = patch_grid(width, height, processor, processor["max_image_tokens"])
    return rows * cols + 2  # One start and one end marker.


class Video(NamedTuple):
    tensor: Any
    metadata: Any
    positions: int


def video_processor(target: Path, config: dict) -> dict | None:
    # The original 1.0 IR also ships processor_config.json. Only the 1.5
    # vision tower has the video compression settings used by this path.
    vision = config.get("vision_config", {})
    path = target / "processor_config.json"
    if not vision.get("video_compression_ratio") or not path.is_file() or find_spec("av") is None:
        return None
    processor = json.loads(path.read_text()).get("video_processor") or {}
    if processor.get("video_processor_type") != "MuseGlimmerVideoProcessor":
        return None
    if processor.get("temporal_patch_size") != 2 or not processor.get("do_sample_frames"):
        return None
    required = ("fps", "num_frames", "patch_size", "merge_size", "max_video_frame_tokens")
    if not all(processor.get(k, 0) > 0 for k in required):
        return None
    return processor


def sample_indices(count: int, duration: float, processor: dict) -> list[int]:
    """Select complete temporal pairs, including both ends of the clip."""
    if count <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Expected an MP4 with a known frame count and duration")
    # Match the pinned ExecuTorch Muse video sampling and source decode limits.
    if count > 18_000:
        raise ValueError("Video exceeds 18,000 source frames")
    samples = min(600, processor["num_frames"], count, int(duration * processor["fps"]))
    samples = max(2, samples - samples % 2)
    return [i * (count - 1) // (samples - 1) for i in range(samples)]


def _decode(container, processor, tokenizer) -> Video:
    import numpy as np
    import openvino as ov
    import openvino_genai as genai
    from av.video.reformatter import Interpolation

    if len(container.streams.video) != 1:
        raise ValueError("Expected exactly one MP4 video stream")
    stream = container.streams.video[0]
    codec = stream.codec_context
    width, height = codec.width, codec.height
    if width < 1 or height < 1 or width * height > 32 * 1024**2:
        raise ValueError("Invalid video dimensions or frame exceeds 32 megapixels")
    count = stream.frames
    duration = float((stream.duration or 0) * (stream.time_base or 0))
    selected = sample_indices(count, duration, processor)
    if count * width * height > 8 * 1024**3:
        raise ValueError("Video exceeds the source pixel limit")
    rows, cols = patch_grid(width, height, processor, processor["max_video_frame_tokens"])
    patch = processor["patch_size"] * processor["merge_size"]
    w, h = cols * patch, rows * patch
    if len(selected) * w * h > 96 * 1024**2:
        raise ValueError("Video exceeds the sampled pixel limit")

    # Decode in presentation order. Only the selected frames become RGB.
    codec.thread_count = 1
    codec.options = {"max_pixels": str(32 * 1024**2)}
    tensor = None
    index = 0
    for i, frame in enumerate(container.decode(stream)):
        if frame.width != width or frame.height != height or frame.is_corrupt:
            raise ValueError("Corrupt video or changing frame dimensions")
        if i != selected[index]:
            continue
        if frame.rotation % 90:
            raise ValueError("Expected video rotation in multiples of 90 degrees")
        scaled = frame.reformat(
            width=w, height=h, format="rgb24", interpolation=Interpolation.LANCZOS
        )
        rgb = np.rot90(scaled.to_ndarray(), frame.rotation // 90)
        if tensor is None:
            tensor = ov.Tensor(ov.Type.u8, [len(selected), *rgb.shape])
        while index < len(selected) and selected[index] == i:
            tensor.data[index] = rgb
            index += 1
        if index == len(selected):
            break
    if index != len(selected):
        raise ValueError("Video ended before its declared frame count")

    # GenAI indices address the tensor we supply. Use an identity mapping to
    # avoid sampling twice and preserve the span from the first to last frame.
    meta = genai.VideoMetadata()
    meta.frames_indices = list(range(len(selected)))
    meta.fps = (len(selected) - 1) * count / ((count - 1) * duration) if count > 1 else 2.0
    positions = 1  # <|vid_start|>
    for idx in range(0, len(selected), 2):
        timestamp = f"Time: {idx / meta.fps:.1f}s"
        positions += len(tokenizer.encode(timestamp, add_special_tokens=False).ids)
        positions += rows * cols + 1  # Patch tokens and a separator or <|vid_end|>.
    return Video(tensor, meta, positions)


def video_tensor(video: dict, processor: dict, tokenizer) -> Video:
    import av

    data = base64.b64decode(video["data"], validate=True)
    if data[4:8] != b"ftyp":
        raise ValueError("Expected an MP4 video")
    try:
        with av.open(io.BytesIO(data), format="mov", options={"enable_drefs": "0"}) as container:
            return _decode(container, processor, tokenizer)
    except av.error.FFmpegError as error:
        raise ValueError("Cannot decode MP4 video") from error

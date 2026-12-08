from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image


SUPPORTED_EXTENSIONS = {".webp", ".gif", ".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class WebPInfo:
    """Metadata describing an input image or animated WebP file."""

    file_path: str
    file_size: int
    width: int
    height: int
    is_animated: bool
    frame_count: int
    total_duration_ms: int
    fps: Optional[float]
    format_name: str
    has_alpha: bool = False

    @property
    def file_name(self) -> str:
        return os.path.basename(self.file_path)

    @property
    def resolution_text(self) -> str:
        return f"{self.width} × {self.height}"

    @property
    def fps_text(self) -> str:
        if not self.is_animated or self.frame_count <= 1:
            return "靜態 (1 禎)"
        if self.fps is None or self.fps <= 0:
            return f"動態 ({self.frame_count} 禎)"
        return f"{self.fps:.1f} fps ({self.frame_count} 禎)"


def format_bytes(num_bytes: int) -> str:
    """Format byte count into human-readable B / KB / MB string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _parse_webp_anmf_durations(data: bytes) -> Optional[list[int]]:
    """Fast-parse RIFF WEBP chunks to extract ANMF frame durations in ms."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None

    durations: list[int] = []
    pos = 12
    total = len(data)
    while pos + 8 <= total:
        fourcc = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        payload_start = pos + 8
        if fourcc == b"ANMF" and payload_start + 16 <= total:
            # Bytes 12..15 of ANMF header are 24-bit little-endian duration in ms
            b0, b1, b2 = data[payload_start + 12 : payload_start + 15]
            dur_ms = b0 | (b1 << 8) | (b2 << 16)
            durations.append(dur_ms if dur_ms > 0 else 100)
        # RIFF chunks are padded to even byte boundaries
        pos = payload_start + chunk_size + (chunk_size & 1)

    return durations if durations else None


def read_webp_info(file_path: str | Path) -> WebPInfo:
    """Inspect image dimensions, file size, animation status, and FPS."""
    path_str = str(file_path)
    file_size = os.path.getsize(path_str)

    with open(path_str, "rb") as f:
        raw_bytes = f.read()

    # Use Pillow to inspect dimensions, format, alpha, and fallback frame timing
    import io

    with Image.open(io.BytesIO(raw_bytes)) as im:
        width, height = im.size
        format_name = (im.format or Path(path_str).suffix.lstrip(".")).upper()
        n_frames = getattr(im, "n_frames", 1)
        is_animated = bool(getattr(im, "is_animated", False)) and n_frames > 1
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (
            im.mode == "P" and "transparency" in im.info
        )

        durations: list[int] = []
        if is_animated and format_name == "WEBP":
            anmf_durations = _parse_webp_anmf_durations(raw_bytes)
            if anmf_durations:
                durations = anmf_durations
                n_frames = len(anmf_durations)

        if is_animated and not durations:
            for idx in range(n_frames):
                im.seek(idx)
                im.load()
                dur = im.info.get("duration", 100)
                durations.append(int(dur) if dur and dur > 0 else 100)

    total_duration_ms = sum(durations) if durations else 0
    fps: Optional[float] = None
    if is_animated and total_duration_ms > 0:
        fps = n_frames / (total_duration_ms / 1000.0)

    return WebPInfo(
        file_path=path_str,
        file_size=file_size,
        width=width,
        height=height,
        is_animated=is_animated,
        frame_count=n_frames,
        total_duration_ms=total_duration_ms,
        fps=fps,
        format_name=format_name,
        has_alpha=has_alpha,
    )

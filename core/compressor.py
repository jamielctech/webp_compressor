from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass
from threading import Event
from typing import Callable, Optional

from PIL import Image

from core.webp_info import WebPInfo, read_webp_info


QUALITY_PRESETS: dict[str, int] = {
    "very_low": 25,   # 極低
    "low": 45,        # 低
    "medium": 70,     # 適中
    "high": 88,       # 高
    "unchanged": 98,  # 不變 (最高畫質上限，僅在超標時降質)
}


@dataclass
class CompressionSettings:
    """User-configurable parameters for WebP compression."""

    limit_bytes: int = 5 * 1024 * 1024  # Default 5 MB hard limit
    target_ratio: float = 0.95          # Target calculation size = 95% of limit
    hard_cap_ratio: float = 0.98        # Hard ceiling = 98% of limit
    skip_if_below: bool = True          # Skip compression if already under ceiling
    max_width: int = 640                # Max width in px (proportional scaling)
    keep_original_width: bool = False   # Ignore max_width and preserve source width
    allow_upscale: bool = False         # Do not upscale smaller images by default
    target_fps: int = 24                # Slider/input target FPS (1..60)
    keep_original_fps: bool = False     # Ignore FPS setting and preserve source FPS
    max_quality: int = 88               # Upper quality bound from quality preset
    smart_alpha_trim: bool = True       # Convert opaque RGBA/P frames to RGB to save 10-25%
    auto_downscale_fallback: bool = True  # Reduce resolution/FPS if q=1 exceeds cap
    webp_method: int = 4                # Encoder effort (0=fast .. 6=best/slowest)

    @property
    def target_bytes(self) -> int:
        return max(1024, int(self.limit_bytes * self.target_ratio))

    @property
    def hard_cap_bytes(self) -> int:
        return max(1024, int(self.limit_bytes * self.hard_cap_ratio))


@dataclass
class CompressionResult:
    """Result returned for a single preview or batch compression run."""

    success: bool
    skipped: bool
    output_bytes: Optional[bytes]
    output_size: int
    output_width: int
    output_height: int
    output_fps: Optional[float]
    output_frames: int
    is_animated: bool
    quality_used: Optional[int]
    fallback_scaled: bool
    message: str
    elapsed_ms: float
    output_path: Optional[str] = None


def _frame_has_transparency(frame: Image.Image) -> bool:
    if frame.mode in ("RGBA", "LA"):
        alpha_extrema = frame.getextrema()[-1]
        return alpha_extrema[0] < 255
    if frame.mode == "P" and "transparency" in frame.info:
        rgba = frame.convert("RGBA")
        return rgba.getextrema()[-1][0] < 255
    return False


def _extract_frames(
    file_path: str,
    smart_alpha_trim: bool = True,
) -> tuple[list[Image.Image], list[int], int, bool]:
    """Decode all frames, per-frame durations (ms), loop count, and transparency flag."""
    with Image.open(file_path) as im:
        loop = int(im.info.get("loop", 0) or 0)
        n_frames = getattr(im, "n_frames", 1)
        frames: list[Image.Image] = []
        durations: list[int] = []
        has_alpha = False
        source_has_alpha_channel = im.mode in ("RGBA", "LA", "PA") or (
            im.mode == "P" and "transparency" in im.info
        )

        for idx in range(n_frames):
            im.seek(idx)
            im.load()
            dur = int(im.info.get("duration", 100) or 100)
            if dur <= 0:
                dur = 100
            frame = im.copy()
            if smart_alpha_trim:
                if _frame_has_transparency(frame):
                    has_alpha = True
            elif source_has_alpha_channel or _frame_has_transparency(frame):
                has_alpha = True
            frames.append(frame)
            durations.append(dur)

    target_mode = "RGBA" if has_alpha else "RGB"
    normalized = [f.convert(target_mode) if f.mode != target_mode else f for f in frames]
    return normalized, durations, loop, has_alpha


def _resample_frames_fps(
    frames: list[Image.Image],
    durations: list[int],
    target_fps: int,
) -> tuple[list[Image.Image], list[int]]:
    """Downsample animated frames to target_fps while preserving real-time duration."""
    if len(frames) <= 1 or target_fps <= 0:
        return frames, durations

    total_ms = sum(durations)
    if total_ms <= 0:
        return frames, durations

    orig_fps = len(frames) / (total_ms / 1000.0)
    if orig_fps <= target_fps + 0.05:
        return frames, durations

    # Compute cumulative end timestamps for each original frame
    cum_ends: list[float] = []
    acc = 0.0
    for d in durations:
        acc += d
        cum_ends.append(acc)

    step_ms = 1000.0 / target_fps
    out_count = max(1, int(round(total_ms / step_ms)))
    if out_count >= len(frames):
        return frames, durations

    sampled_frames: list[Image.Image] = []
    sampled_durations: list[int] = []

    src_idx = 0
    for out_i in range(out_count):
        t = (out_i + 0.5) * step_ms
        while src_idx < len(cum_ends) - 1 and cum_ends[src_idx] < t:
            src_idx += 1
        sampled_frames.append(frames[src_idx])

    # Distribute integer durations so total playback duration stays accurate
    exact_dur = total_ms / len(sampled_frames)
    running_prev = 0
    for i in range(len(sampled_frames)):
        running_next = round((i + 1) * exact_dur)
        dur_i = max(10, running_next - running_prev)
        sampled_durations.append(dur_i)
        running_prev = running_next

    return sampled_frames, sampled_durations


def _compute_scaled_size(
    orig_w: int,
    orig_h: int,
    max_width: int,
    allow_upscale: bool,
) -> tuple[int, int]:
    """Return proportional (width, height) constrained by max_width."""
    if max_width <= 0:
        return orig_w, orig_h
    if orig_w <= max_width and not allow_upscale:
        return orig_w, orig_h
    if orig_w == max_width:
        return orig_w, orig_h
    scale = max_width / float(orig_w)
    new_w = max_width
    new_h = max(1, int(round(orig_h * scale)))
    return new_w, new_h


def _resize_frames(
    frames: list[Image.Image],
    width: int,
    height: int,
) -> list[Image.Image]:
    if not frames:
        return frames
    if frames[0].size == (width, height):
        return frames
    return [f.resize((width, height), Image.Resampling.LANCZOS) for f in frames]


def _encode_webp_bytes(
    frames: list[Image.Image],
    durations: list[int],
    loop: int,
    quality: int,
    method: int,
) -> bytes:
    """Encode static or animated WebP into bytes."""
    buf = io.BytesIO()
    if len(frames) == 1:
        frames[0].save(
            buf,
            format="WEBP",
            quality=quality,
            method=method,
        )
    else:
        frames[0].save(
            buf,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=loop,
            quality=quality,
            method=method,
            minimize_size=False,
        )
    return buf.getvalue()


def _binary_search_quality(
    frames: list[Image.Image],
    durations: list[int],
    loop: int,
    target_bytes: int,
    hard_cap_bytes: int,
    method: int,
    max_quality: int = 95,
    cancel_event: Optional[Event] = None,
) -> tuple[Optional[bytes], Optional[int], bytes, int]:
    """
    Search highest WebP quality in [1, max_quality] whose output <= target_bytes.
    Returns (best_bytes, best_quality, fallback_q1_bytes, fallback_q1_size).
    If best_bytes is None, fallback_q1_bytes is the smallest possible at this resolution.
    """
    # Fast path: try preset's max_quality first
    high_q = max(1, min(100, int(max_quality)))
    high_bytes = _encode_webp_bytes(frames, durations, loop, high_q, method)
    if len(high_bytes) <= target_bytes:
        return high_bytes, high_q, high_bytes, len(high_bytes)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Cancelled")

    # Check minimum quality lower bound
    q1_bytes = _encode_webp_bytes(frames, durations, loop, 1, method)
    if len(q1_bytes) > hard_cap_bytes:
        return None, None, q1_bytes, len(q1_bytes)

    if len(q1_bytes) > target_bytes:
        # Between 95% target and 98% hard cap: find best quality <= hard_cap_bytes
        low, high = 1, high_q - 1
        best_bytes = q1_bytes
        best_q = 1
        while low <= high:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Cancelled")
            mid = (low + high) // 2
            candidate = _encode_webp_bytes(frames, durations, loop, mid, method)
            if len(candidate) <= hard_cap_bytes:
                best_bytes = candidate
                best_q = mid
                low = mid + 1
            else:
                high = mid - 1
        return best_bytes, best_q, q1_bytes, len(q1_bytes)

    # Normal binary search for highest quality <= target_bytes (95%)
    low, high = 1, high_q - 1
    best_bytes = q1_bytes
    best_q = 1
    while low <= high:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Cancelled")
        mid = (low + high) // 2
        candidate = _encode_webp_bytes(frames, durations, loop, mid, method)
        if len(candidate) <= target_bytes:
            best_bytes = candidate
            best_q = mid
            low = mid + 1
        else:
            high = mid - 1

    return best_bytes, best_q, q1_bytes, len(q1_bytes)


def compress_webp_file(
    file_path: str,
    settings: CompressionSettings,
    info: Optional[WebPInfo] = None,
    cancel_event: Optional[Event] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> CompressionResult:
    """Compress a WebP (or supported image) to satisfy hard size limit & settings."""
    t0 = time.perf_counter()
    try:
        if info is None:
            info = read_webp_info(file_path)

        target_bytes = settings.target_bytes
        hard_cap_bytes = settings.hard_cap_bytes

        # Skip if already WebP and strictly within hard cap when option is checked
        if (
            settings.skip_if_below
            and info.format_name == "WEBP"
            and info.file_size <= hard_cap_bytes
        ):
            with open(file_path, "rb") as f:
                orig_bytes = f.read()
            elapsed = (time.perf_counter() - t0) * 1000.0
            return CompressionResult(
                success=True,
                skipped=True,
                output_bytes=orig_bytes,
                output_size=len(orig_bytes),
                output_width=info.width,
                output_height=info.height,
                output_fps=info.fps,
                output_frames=info.frame_count,
                is_animated=info.is_animated,
                quality_used=None,
                fallback_scaled=False,
                message="低於容量上限，保留原檔",
                elapsed_ms=elapsed,
            )

        if status_callback:
            status_callback("解碼影格中...")
        frames, durations, loop, _ = _extract_frames(
            file_path, smart_alpha_trim=settings.smart_alpha_trim
        )

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Cancelled")

        # Step 1: Resample FPS if animated and user wants FPS cap
        if len(frames) > 1 and not settings.keep_original_fps:
            frames, durations = _resample_frames_fps(
                frames, durations, settings.target_fps
            )

        # Step 2: Proportional width scaling
        if settings.keep_original_width:
            base_w, base_h = info.width, info.height
        else:
            base_w, base_h = _compute_scaled_size(
                info.width, info.height, settings.max_width, settings.allow_upscale
            )
        work_frames = _resize_frames(frames, base_w, base_h)

        if status_callback:
            status_callback("計算最佳壓縮品質...")

        best_bytes, best_q, q1_bytes, _ = _binary_search_quality(
            frames=work_frames,
            durations=durations,
            loop=loop,
            target_bytes=target_bytes,
            hard_cap_bytes=hard_cap_bytes,
            method=settings.webp_method,
            max_quality=settings.max_quality,
            cancel_event=cancel_event,
        )

        fallback_scaled = False
        final_w, final_h = base_w, base_h
        final_durations = durations
        final_frames_count = len(work_frames)

        # Step 3: Progressive fallback if even quality=1 exceeds hard_cap_bytes
        if best_bytes is None and settings.auto_downscale_fallback:
            fallback_scaled = True
            scale_factors = [0.85, 0.70, 0.55, 0.42, 0.30, 0.22, 0.15]
            for factor in scale_factors:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Cancelled")
                cand_w = max(32, int(round(base_w * factor)))
                cand_h = max(32, int(round(base_h * factor)))
                if status_callback:
                    status_callback(f"檔案仍過大，自動縮放至 {cand_w}×{cand_h}...")
                scaled_frames = _resize_frames(frames, cand_w, cand_h)
                best_bytes, best_q, q1_bytes, _ = _binary_search_quality(
                    frames=scaled_frames,
                    durations=durations,
                    loop=loop,
                    target_bytes=target_bytes,
                    hard_cap_bytes=hard_cap_bytes,
                    method=settings.webp_method,
                    max_quality=settings.max_quality,
                    cancel_event=cancel_event,
                )
                if best_bytes is not None:
                    final_w, final_h = cand_w, cand_h
                    break

            # If still above hard cap and animated, also reduce FPS further
            if best_bytes is None and len(frames) > 1:
                for fallback_fps in (12, 8, 5, 3):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Cancelled")
                    reduced_frames, reduced_durs = _resample_frames_fps(
                        frames, durations, fallback_fps
                    )
                    cand_w = max(32, int(round(base_w * 0.40)))
                    cand_h = max(32, int(round(base_h * 0.40)))
                    scaled_frames = _resize_frames(reduced_frames, cand_w, cand_h)
                    best_bytes, best_q, q1_bytes, _ = _binary_search_quality(
                        frames=scaled_frames,
                        durations=reduced_durs,
                        loop=loop,
                        target_bytes=target_bytes,
                        hard_cap_bytes=hard_cap_bytes,
                        method=settings.webp_method,
                        max_quality=settings.max_quality,
                        cancel_event=cancel_event,
                    )
                    if best_bytes is not None:
                        final_w, final_h = cand_w, cand_h
                        final_durations = reduced_durs
                        final_frames_count = len(reduced_frames)
                        break

        if best_bytes is None:
            # Could not get under hard cap even after fallback
            elapsed = (time.perf_counter() - t0) * 1000.0
            total_dur = sum(final_durations)
            out_fps = (
                final_frames_count / (total_dur / 1000.0)
                if final_frames_count > 1 and total_dur > 0
                else None
            )
            return CompressionResult(
                success=False,
                skipped=False,
                output_bytes=q1_bytes,
                output_size=len(q1_bytes),
                output_width=final_w,
                output_height=final_h,
                output_fps=out_fps,
                output_frames=final_frames_count,
                is_animated=final_frames_count > 1,
                quality_used=1,
                fallback_scaled=fallback_scaled,
                message="即使降至最低品質仍超過硬上限",
                elapsed_ms=elapsed,
            )

        total_dur = sum(final_durations)
        out_fps = (
            final_frames_count / (total_dur / 1000.0)
            if final_frames_count > 1 and total_dur > 0
            else None
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        note = "壓縮完成"
        if fallback_scaled:
            note = "壓縮完成 (已自動降解析度以符合上限)"

        return CompressionResult(
            success=True,
            skipped=False,
            output_bytes=best_bytes,
            output_size=len(best_bytes),
            output_width=final_w,
            output_height=final_h,
            output_fps=out_fps,
            output_frames=final_frames_count,
            is_animated=final_frames_count > 1,
            quality_used=best_q,
            fallback_scaled=fallback_scaled,
            message=note,
            elapsed_ms=elapsed,
        )

    except InterruptedError:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return CompressionResult(
            success=False,
            skipped=False,
            output_bytes=None,
            output_size=0,
            output_width=0,
            output_height=0,
            output_fps=None,
            output_frames=0,
            is_animated=False,
            quality_used=None,
            fallback_scaled=False,
            message="已取消",
            elapsed_ms=elapsed,
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return CompressionResult(
            success=False,
            skipped=False,
            output_bytes=None,
            output_size=0,
            output_width=0,
            output_height=0,
            output_fps=None,
            output_frames=0,
            is_animated=False,
            quality_used=None,
            fallback_scaled=False,
            message=f"錯誤: {exc}",
            elapsed_ms=elapsed,
        )

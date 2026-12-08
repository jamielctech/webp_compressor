from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


OutputMode = Literal["subfolder", "custom", "overwrite"]
CaseMode = Literal["keep", "lower", "upper"]


@dataclass
class OutputSettings:
    """Output destination and batch file renaming configuration."""

    mode: OutputMode = "subfolder"
    subfolder_name: str = "compressed_webp"
    custom_dir: str = ""
    preserve_subfolder_structure: bool = True

    # Renaming rules applied to stem (filename without extension)
    find_text: str = ""
    replace_text: str = ""
    use_regex: bool = False
    prefix: str = ""
    suffix: str = ""
    case_mode: CaseMode = "keep"


def sanitize_filename_stem(stem: str) -> str:
    """Remove characters illegal in Windows filenames and prevent empty names."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip().rstrip(".")
    return cleaned if cleaned else "output"


def transform_stem(stem: str, settings: OutputSettings) -> str:
    """Apply string replacement/deletion, prefix, suffix, and case conversion."""
    result = stem

    if settings.find_text:
        if settings.use_regex:
            try:
                result = re.sub(settings.find_text, settings.replace_text, result)
            except re.error:
                result = result.replace(settings.find_text, settings.replace_text)
        else:
            result = result.replace(settings.find_text, settings.replace_text)

    result = f"{settings.prefix}{result}{settings.suffix}"

    if settings.case_mode == "lower":
        result = result.lower()
    elif settings.case_mode == "upper":
        result = result.upper()

    return sanitize_filename_stem(result)


def resolve_output_path(
    source_path: str,
    settings: OutputSettings,
    root_dir: Optional[str] = None,
) -> Path:
    """Compute final .webp destination path based on output mode and rename rules."""
    src = Path(source_path)
    new_stem = transform_stem(src.stem, settings)
    out_filename = f"{new_stem}.webp"

    if settings.mode == "overwrite":
        return src.parent / out_filename

    if settings.mode == "custom" and settings.custom_dir.strip():
        base_dir = Path(settings.custom_dir.strip())
        if settings.preserve_subfolder_structure and root_dir:
            try:
                rel_parent = src.parent.relative_to(Path(root_dir))
                return base_dir / rel_parent / out_filename
            except ValueError:
                pass
        return base_dir / out_filename

    # Default: create subfolder inside source's directory (or root_dir if mirroring)
    sub_name = sanitize_filename_stem(settings.subfolder_name) or "compressed_webp"
    if settings.preserve_subfolder_structure and root_dir:
        try:
            root = Path(root_dir)
            rel_parent = src.parent.relative_to(root)
            return root / sub_name / rel_parent / out_filename
        except ValueError:
            pass
    return src.parent / sub_name / out_filename


def atomic_write_bytes(dest_path: Path, data: bytes) -> None:
    """Safely write bytes via temp file and atomic replace (safe for overwrite mode)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

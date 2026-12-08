from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class AppConfig:
    """Persisted user settings stored in local AppData."""

    size_value: float = 5.0
    size_unit: str = "MB"
    skip_if_below: bool = True
    max_width: int = 640
    keep_original_width: bool = False
    allow_upscale: bool = False
    target_fps: int = 24
    keep_original_fps: bool = False
    quality_preset: str = "high"
    smart_alpha_trim: bool = True
    auto_downscale_fallback: bool = True
    webp_method: int = 4
    include_subfolders: bool = True

    output_mode: str = "subfolder"
    subfolder_name: str = "compressed_webp"
    custom_dir: str = ""
    preserve_subfolder_structure: bool = True
    find_text: str = ""
    replace_text: str = ""
    use_regex: bool = False
    prefix: str = ""
    suffix: str = ""
    case_mode: str = "keep"


def _get_config_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        base = Path(appdata) / "WebPCompressor"
    else:
        base = Path.home() / ".webp_compressor"
    return base / "config.json"


def load_config() -> AppConfig:
    try:
        path = _get_config_path()
        if not path.exists():
            return AppConfig()
        data = json.loads(path.read_text(encoding="utf-8"))
        defaults = asdict(AppConfig())
        filtered = {k: data.get(k, v) for k, v in defaults.items()}
        return AppConfig(**filtered)
    except Exception:
        return AppConfig()


def save_config(cfg: AppConfig) -> None:
    path = _get_config_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(cfg), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load the editable runtime configuration."""
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Fail early with actionable errors for unsafe or incomplete settings."""
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    required = {
        "project": ("output_dir", "source_video_dir"),
        "detection": ("model", "confidence_threshold", "image_size", "tracker", "allowed_classes"),
        "risk": ("critical_ttc_s", "high_ttc_s", "warning_ttc_s"),
        "train": ("max_speed_kmh", "acceleration_mps2", "service_brake_mps2", "emergency_brake_mps2", "reaction_time_s"),
    }
    for section, keys in required.items():
        values = config.get(section)
        if not isinstance(values, dict):
            raise ValueError(f"Configuration section '{section}' must be a mapping")
        missing = [key for key in keys if key not in values]
        if missing:
            raise ValueError(f"Configuration section '{section}' is missing: {', '.join(missing)}")
    confidence = float(config["detection"]["confidence_threshold"])
    if not 0 < confidence <= 1:
        raise ValueError("detection.confidence_threshold must be greater than 0 and at most 1")
    speed = float(config["train"]["max_speed_kmh"])
    if speed <= 0:
        raise ValueError("train.max_speed_kmh must be positive")
    for key in ("acceleration_mps2", "service_brake_mps2", "emergency_brake_mps2"):
        if float(config["train"][key]) <= 0:
            raise ValueError(f"train.{key} must be positive")
    if float(config["train"]["reaction_time_s"]) < 0:
        raise ValueError("train.reaction_time_s cannot be negative")
    risks = config["risk"]
    if not (float(risks["critical_ttc_s"]) <= float(risks["high_ttc_s"]) <= float(risks["warning_ttc_s"])):
        raise ValueError("Risk TTC thresholds must be ordered critical <= high <= warning")

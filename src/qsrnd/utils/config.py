"""Load a YAML config file into the plain dicts/dataclasses the rest of the
codebase expects. Kept deliberately thin - this is a loader, not a schema
framework, so a typo'd key surfaces as a normal KeyError/TypeError at the
call site rather than being silently swallowed."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from qsrnd.eval.pipeline import ExperimentConfig


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def experiment_config_from_dict(d: dict[str, Any], **overrides: Any) -> ExperimentConfig:
    merged = {**d, **overrides}
    return ExperimentConfig(**merged)

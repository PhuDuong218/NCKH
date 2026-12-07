"""Đọc các tệp cấu hình YAML từ thư mục gốc dự án."""

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Cấu hình phải là một mapping YAML: {config_path}")
    return value


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]

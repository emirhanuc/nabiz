"""Yapılandırma dosyası okuma ve proje yolları."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_yaml(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """YAML yapılandırma dosyasını sözlük olarak okur.

    Args:
        path: YAML dosyasının yolu.

    Returns:
        Dosyanın içeriği.
    """
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: Path | str) -> Path:
    """Göreli bir yolu proje köküne göre mutlak yola çevirir.

    Args:
        path: Mutlak ya da proje köküne göreli yol.

    Returns:
        Mutlak yol.
    """
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p

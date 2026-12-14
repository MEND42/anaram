from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, List, Pattern

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTLETS_CONFIG = PROJECT_ROOT / "config" / "outlets.yaml"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class OutletConfig:
    key: str
    name: str
    language: str
    start_year: int
    cdx_prefixes: List[str]
    include_patterns: List[Pattern[str]] = field(default_factory=list)
    exclude_patterns: List[Pattern[str]] = field(default_factory=list)

    def matches_article_url(self, url: str) -> bool:
        for pat in self.exclude_patterns:
            if pat.search(url):
                return False
        if not self.include_patterns:
            return True
        return any(pat.search(url) for pat in self.include_patterns)


def load_outlets(config_path: Path = DEFAULT_OUTLETS_CONFIG) -> Dict[str, OutletConfig]:
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    outlets: Dict[str, OutletConfig] = {}
    for key, spec in raw.get("outlets", {}).items():
        outlets[key] = OutletConfig(
            key=key,
            name=spec["name"],
            language=spec.get("language", "fa-AF"),
            start_year=int(spec.get("start_year", 2010)),
            cdx_prefixes=list(spec.get("cdx_prefixes", [])),
            include_patterns=[re.compile(p, re.IGNORECASE) for p in spec.get("include_regex", [])],
            exclude_patterns=[re.compile(p, re.IGNORECASE) for p in spec.get("exclude_regex", [])],
        )
    return outlets

"""
loader.py — AOSML YAML Loader
Loads an AOSML system definition from YAML and exposes it as an AOSMLSystem
object with fleet, aerodromes, metadata, and target_count for the engine.
"""

from pathlib import Path
from typing import Any

import yaml


class AOSMLSystem:
    """
    In-memory representation of an AOSML system definition.
    Built from a single YAML file; provides fleet (by id), aerodromes (by id),
    metadata, target_count, and a summary string.
    """

    def __init__(self, aosml_path: str) -> None:
        path = Path(aosml_path)
        if not path.exists():
            raise FileNotFoundError(f"AOSML file not found: {aosml_path}")
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        self._raw = raw
        self.metadata = raw.get("metadata") or {}
        self.fleet = self._build_fleet(raw.get("fleet") or [])
        self.aerodromes = self._build_aerodromes(raw.get("aerodromes") or [])
        self.target_count = self._get_target_count(raw)

    @staticmethod
    def _build_fleet(fleet_list: list) -> dict[str, Any]:
        """Turn list of aircraft into id -> aircraft dict."""
        return {item["id"]: item for item in fleet_list if isinstance(item, dict) and "id" in item}

    @staticmethod
    def _build_aerodromes(aerodrome_list: list) -> dict[str, Any]:
        """Turn list of aerodromes into id -> aerodrome dict."""
        return {
            item["id"]: item
            for item in aerodrome_list
            if isinstance(item, dict) and "id" in item
        }

    @staticmethod
    def _get_target_count(raw: dict) -> int:
        """Read target_scenario_count from scenario_engine, default 5000."""
        engine = raw.get("scenario_engine") or {}
        return int(engine.get("target_scenario_count", 5000))

    def summary(self) -> str:
        """Short human-readable summary of the loaded system."""
        lines = [
            f"Operator:     {self.metadata.get('operator_name', 'N/A')}",
            f"Fleet:        {len(self.fleet)} types — {', '.join(self.fleet.keys())}",
            f"Aerodromes:   {len(self.aerodromes)} — {', '.join(self.aerodromes.keys())}",
            f"Target:       {self.target_count:,} scenarios",
        ]
        return "\n".join(lines)

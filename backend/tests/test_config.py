"""T06: Config round-trip & no-hardcoded-city grep gate (Rule A2.7)."""

from __future__ import annotations

import re
from pathlib import Path

from anvexa.config import load_assumptions, load_city_profile, save_assumptions, save_city_profile

ROOT = Path(__file__).resolve().parents[2]


def test_assumptions_round_trip(tmp_path: Path) -> None:
    cfg = load_assumptions(ROOT / "backend" / "config" / "assumptions.default.json")
    out = tmp_path / "assumptions.json"
    save_assumptions(cfg, out)
    cfg2 = load_assumptions(out)
    assert cfg2 == cfg
    assert cfg2.config_hash() == cfg.config_hash()


def test_city_profile_round_trip(tmp_path: Path) -> None:
    prof = load_city_profile(ROOT / "backend" / "config" / "cities" / "pune.yaml")
    out = tmp_path / "pune.yaml"
    save_city_profile(prof, out)
    prof2 = load_city_profile(out)
    assert prof2 == prof


def test_no_hardcoded_city_in_src() -> None:
    banned = re.compile(r"\b(Pune|Bhide|Swargate)\b|EPSG:\d+")
    hits: list[str] = []
    for py_file in (ROOT / "backend" / "src").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for m in banned.finditer(text):
            hits.append(f"{py_file.name}:{m.group(0)}")
    assert not hits, f"Hardcoded city tokens found in src/: {hits}"

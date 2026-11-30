"""Checks of the release package."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
ART_DIR = ROOT / "artifact_registry"



def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()






def test_release_package_and_cli_smoke_outputs() -> None:
    assert (P7 / "src" / "lectin_plm_cli.py").exists()
    assert (P7 / "release" / "model_card.md").exists()
    assert (P7 / "release" / "README.md").exists()
    nb = json.loads((P7 / "release" / "worked_example.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    sample_out = P7 / "release" / "sample_predictions.csv"
    assert sample_out.exists() and sample_out.stat().st_size > 30



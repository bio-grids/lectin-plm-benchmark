"""Automated verification suite for this study Wave 5 (stage PLM, LoRA, Ablations, Calibration, OOD)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_embedding_determinism() -> None:
    det = json.loads((P7 / "outputs" / "metrics" / "embedding_determinism_audit.json").read_text(encoding="utf-8"))
    assert "esm2_650m" in det["models"] and "esm2_35m" in det["models"]
    for m, info in det["models"].items():
        assert info["max_abs_diff"] < 1e-4, f"Non-deterministic {m}: {info}"


def test_probes_layerwise_and_lora_complete() -> None:
    probes = list(csv.DictReader((P7 / "outputs" / "tables" / "plm_probes_summary.csv").open("r", encoding="utf-8")))
    assert len(probes) >= 18
    for r in probes:
        assert math.isfinite(float(r["macro_f1_mean"])) and float(r["macro_f1_mean"]) > 0.0

    layers = list(csv.DictReader((P7 / "outputs" / "tables" / "layerwise_probing_summary.csv").open("r", encoding="utf-8")))
    assert len(layers) == 10

    lora = list(csv.DictReader((P7 / "outputs" / "tables" / "lora_vs_frozen_summary.csv").open("r", encoding="utf-8")))
    assert len(lora) == 8
    for r in lora:
        assert math.isfinite(float(r["macro_f1_mean"])) and float(r["macro_f1_mean"]) > 0.0


def test_ablations_calibration_and_ood() -> None:
    abl = list(csv.DictReader((P7 / "outputs" / "tables" / "ablation_suite_A1_to_A7.csv").open("r", encoding="utf-8")))
    arms = {r["ablation_arm"] for r in abl}
    assert {"A1", "A2", "A3", "A4", "A5", "A6", "A7"}.issubset(arms)
    for r in abl:
        assert math.isfinite(float(r["holm_p"]))

    cal = list(csv.DictReader((P7 / "outputs" / "tables" / "calibration_summary.csv").open("r", encoding="utf-8")))
    assert len(cal) == 4
    ood = list(csv.DictReader((P7 / "outputs" / "tables" / "ood_and_temporal_audit.csv").open("r", encoding="utf-8")))
    assert len(ood) >= 9



"""Automated verification suite for this study Wave 4 (through )."""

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


def test_zero_leakage_across_all_splits() -> None:
    leak = json.loads((P7 / "outputs" / "metrics" / "leakage_audit.json").read_text(encoding="utf-8"))
    assert leak["total_split_files_audited"] == 70
    assert leak["total_id_overlaps"] == 0
    assert leak["total_cluster_overlaps"] == 0
    assert leak["full_30pct_max_cov80_hits_above_30"] == 0
    assert leak["domain_30pct_max_cov80_hits_above_30"] == 0


def test_baseline_parameters_locked() -> None:
    bp_path = P7 / "configs" / "baseline_parameters.json"
    assert bp_path.exists()
    bp = json.loads(bp_path.read_text(encoding="utf-8"))
    assert "t12_parameters" in bp and "t13_33_parameters" in bp
    assert bp["afdb_structural_coverage"]["covered"] > 0


def test_all_cpu_baselines_complete_and_finite() -> None:
    with (P7 / "outputs" / "tables" / "baselines_t12_summary.csv").open("r", encoding="utf-8") as f:
        r12 = list(csv.DictReader(f))
    with (P7 / "outputs" / "tables" / "baselines_t13_33_summary.csv").open("r", encoding="utf-8") as f:
        r13 = list(csv.DictReader(f))

    models_12 = {r["model"] for r in r12}
    assert {"AAC", "DPC", "AAC+DPC", "MMseqs2_1NN"}.issubset(models_12)

    models_13 = {r["model"] for r in r13}
    assert {
        "HMMER3_train_only",
        "MMseqs2_iter3",
        "jackhmmer_train_only",
        "Foldseek_3Di",
        "Pfam_reference_ceiling",
    }.issubset(models_13)

    for row in r12 + r13:
        assert int(row["n_seeds"]) == 10
        assert float(row["macro_f1_mean"]) > 0.0, f"Zero Macro-F1 for {row}"
        for col in ("macro_f1_mean", "balanced_acc_mean", "mcc_mean"):
            assert math.isfinite(float(row[col]))

    # Pfam reference ceiling must carry circularity_caveat=True
    pfam_rows = [r for r in r13 if r["model"] == "Pfam_reference_ceiling"]
    assert len(pfam_rows) >= 2
    assert all(r["circularity_caveat"] == "True" for r in pfam_rows)



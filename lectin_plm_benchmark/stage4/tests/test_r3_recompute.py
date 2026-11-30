"""Recomputing tests for stage 4 (..)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R3 = P7 / "stage4"
O = R3 / "outputs"
LEG = "Legume lectin (L-type)"


def test_architecture_counts_recompute_from_domain_table() -> None:
    hit = set()
    for l in (R3 / "data/kinase_benchmark.domtbl").read_text().splitlines():
        if not l.startswith("#") and l.strip():
            hit.add(l.split()[0])
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open())}
    assert len(hit) == 109
    assert sum(1 for i in hit if master[i]["lectin_family"] == LEG) == 46
    assert not any(master[i]["lectin_family"] in ("Jacalin-related", "Hevein / chitin-binding", "Ricin-B") for i in hit)




def test_intervention_summary_recomputes_from_predictions() -> None:
    preds = list(csv.DictReader((O / "tables/s4_intervention_predictions.csv").open()))
    summ = {(r["subject"], r["arm"], r["variant"]): r for r in csv.DictReader((O / "tables/s4_intervention_summary.csv").open())}
    for (subj, arm, var), r in summ.items():
        rs = [p for p in preds if p["arm"] == arm and p["variant"] == var and p["true"] == subj]
        assert len(rs) == int(r["n"])
        assert abs(sum(p["pred"] == p["true"] for p in rs) / len(rs) - float(r["accuracy"])) < 1e-3


def test_natural_experiment_seed_pattern() -> None:
    preds = [p for p in csv.DictReader((O / "tables/s4_intervention_predictions.csv").open()) if p["variant"] == "orig" and p["true"] == LEG and p["arm"] in ("ESM2_650M", "MMseqs2_1NN", "HMMER3")]
    acc = defaultdict(lambda: [0, 0])
    for p in preds:
        k = (p["arm"], p["seed"])
        acc[k][1] += 1
        acc[k][0] += p["pred"] == p["true"]
    for arm in ("ESM2_650M", "MMseqs2_1NN", "HMMER3"):
        assert acc[(arm, "42")][0] == acc[(arm, "42")][1]  # no receptor kinase in training: all correct
        assert acc[(arm, "45")][0] <= 1 and acc[(arm, "51")][0] <= 1  # receptor kinases of the other type in training: errors


def test_e2_summary_recomputes_and_excludes_near_duplicates() -> None:
    reps = {r["id"]: r for r in csv.DictReader((O / "tables/s4_e2_representatives.csv").open())}
    preds = list(csv.DictReader((O / "tables/s4_e2_predictions.csv").open()))
    assert all(float(reps[p["id"]]["identity_to_benchmark"]) < 90.0 for p in preds)
    summ = [r for r in csv.DictReader((O / "tables/s4_e2_summary.csv").open()) if r["identity_stratum"] == "all"]
    for r in summ:
        rs = [p for p in preds if p["type"] == r["type"] and p["arm"] == r["arm"] and p["input"] == "full"]
        assert len(rs) == int(r["n_full"])
        assert abs(sum(p["pred"] == p["truth"] for p in rs) / len(rs) - float(r["acc_full"])) < 1e-3


def test_localization_fractions_are_valid_and_sum_below_one() -> None:
    for r in csv.DictReader((O / "tables/s4_alignment_localization.csv").open()):
        assert 0 <= float(r["frac_kinase"]) <= 1 and 0 <= float(r["frac_lectin"]) <= 1
        assert float(r["frac_kinase"]) + float(r["frac_lectin"]) <= 1.0001


def test_panel_rows_cover_all_40_and_split_by_architecture() -> None:
    rows = list(csv.DictReader((O / "tables/s4_panel_reaudit.csv").open()))
    assert len(rows) == 40
    assert {r["architecture"] for r in rows} == {"lectin_only", "kinase_containing"}


def test_manuscript_numbers_traceable() -> None:
    rep = json.loads((O / "metrics/s4_number_check_report.json").read_text())
    assert rep["n_untraced"] == 0, rep["untraced"]
    assert math.isfinite(rep["n_source_values"])

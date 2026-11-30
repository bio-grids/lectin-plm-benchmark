"""Recomputing tests for stage 5 (..)."""
from __future__ import annotations
import csv, hashlib, json, math, os, re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"; R4 = P7 / "stage5"; O = R4 / "outputs"
rd = lambda p: list(csv.DictReader(p.open()))


def test_e3_summary_recomputes_from_predictions():
    c = defaultdict(lambda: [0, 0])
    for r in rd(O / "tables/s5_e3_predictions.csv"):
        k = (r["train"], r["type"], r["arm"], r["input"]); c[k][1] += 1; c[k][0] += r["pred"] == r["truth"]
    for r in rd(O / "tables/s5_e3_summary.csv"):
        k = (r["train"], r["type"], r["arm"], r["input"]); assert int(r["n_clusters"]) == c[k][1]; assert abs(float(r["accuracy"]) - c[k][0] / c[k][1]) < 6e-4

def test_each_representative_is_scored_once_per_arm_and_condition():
    cnt = Counter((r["train"], r["arm"], r["input"], r["id"]) for r in rd(O / "tables/s5_e3_predictions.csv"))
    assert max(cnt.values()) == 1
    n = Counter((r["train"], r["type"], r["arm"], r["input"]) for r in rd(O / "tables/s5_e3_predictions.csv"))
    assert {v for k, v in n.items() if k[3] == "full" and k[1] == "L-type"} == {197} and {v for k, v in n.items() if k[3] == "full" and k[1] == "G-type"} == {139}


def test_training_sets_exclude_the_ablated_clade_in_search_hits():
    ids = json.loads((R4 / "data/e3/rk_ids.json").read_text()); assert len(ids["L_rk"]) == 46 and len(ids["G_rk"]) == 49
    for name, rem in (("legume_l", ids["L_rk"]), ("gna_like", ids["G_rk"])):
        fa = (R4 / f"data/e3/ref_{name}_noRK.fasta").read_text()
        assert not any(i in fa for i in rem)

def test_transmembrane_annotation_counts():
    rows = rd(O / "tables/s5_tm_annotation.csv"); assert len(rows) == 109 and sum(r["n_tm"] == "1" for r in rows) == 108 and [r["id"] for r in rows if r["n_tm"] == "0"] == ["PL_O81832"]



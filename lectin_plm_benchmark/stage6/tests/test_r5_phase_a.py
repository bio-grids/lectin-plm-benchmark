import csv, importlib.util, math
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("r5", ROOT / "src/s6_01_phase_a.py"); r5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r5)

def test_macro_f1_hand_example():
    # two classes: class A tp=2 fp=1 fn=0 -> F1 0.8; class B tp=1 fp=0 fn=1 -> F1 2/3
    f = r5.f1_from_counts(np.array([[2.0, 1.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]))
    assert math.isclose(float(f[0]), (0.8 + 2 / 3) / 2)

def test_class_with_no_support_scores_zero():
    assert float(r5.f1_from_counts(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)))[0]) == 0.0

def test_mcnemar_exact():
    assert r5.mcnemar_exact(0, 0) == 1.0 and math.isclose(r5.mcnemar_exact(5, 0), 2 / 32)

def test_reported_macro_f1_reproduced():
    rows = {r["model"]: float(r["macro_f1"]) for r in csv.DictReader((ROOT / "outputs/tables/s6_weighted_macro_f1.csv").open()) if r["weighting"] == "as_reported"}
    assert round(rows["esm2_650m_LogReg"], 3) == 0.893 and round(rows["MMseqs2_iter3"], 3) == 0.980

def test_cluster_definitions_differ_for_legume():
    rec = {r["family"]: r for r in csv.DictReader((ROOT / "outputs/tables/s6_cluster_reconciliation.csv").open())}
    assert rec["Legume lectin (L-type)"]["clusters_greedy_mmseqs"] == "7" and rec["Legume lectin (L-type)"]["clusters_single_linkage"] == "4"



def test_kinase_deleted_summary_covers_all_conditions():
    rows = list(csv.DictReader((ROOT / "outputs/tables/s6_kdel_summary.csv").open()))
    assert len(rows) == 24 and {r["train"] for r in rows} == {"none", "G", "L", "both"}
    k1 = [float(r["accuracy"]) for r in rows if r["train"] == "G" and r["type"] == "L-type"]; assert min(k1) >= 0.80



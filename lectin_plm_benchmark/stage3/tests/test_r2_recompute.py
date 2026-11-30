"""Recomputing tests for stage 3 (). Unlike the stage 2 tests these recompute results from raw inputs."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2 = P7 / "stage2", P7 / "stage3"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]

spec = importlib.util.spec_from_file_location("s2_03", R1 / "src" / "s2_03_cluster_bootstrap_stats.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)


def _rows(preds, truth, clusters):
    return [{"seed": 1, "id": f"x{i}", "cluster_id": c, "y_true": t, "y_pred": p} for i, (p, t, c) in enumerate(zip(preds, truth, clusters))]


def test_paired_bootstrap_known_verdicts() -> None:
    truth = [FAMS[i % 4] for i in range(80)]
    clusters = [f"c{i // 2}" for i in range(80)]
    perfect = _rows(truth, truth, clusters)
    wrong = _rows([FAMS[(i + 1) % 4] for i in range(80)], truth, clusters)
    res = r1._paired_cluster_bootstrap(perfect, wrong, FAMS, n_boot=300)
    assert res["verdict"] == "superior_A" and res["delta_mean"] > 0.9
    same = r1._paired_cluster_bootstrap(perfect, perfect, FAMS, n_boot=300)
    assert same["delta_mean"] == 0.0 and same["verdict"] == "non_inferior"


def test_holm_adjust_known_values() -> None:
    adj = r1._holm_adjust([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]


def test_full30_split_has_no_cross_split_hit_above_30pct() -> None:
    rows = list(csv.DictReader((P7 / "data/processed/frozen_splits/full_30pct_seed42.csv").open()))
    split = {r["id"]: r["split"] for r in rows}
    bad = 0
    for line in (P7 / "data/interim/mmseqs_allvsall_full.tsv").read_text().splitlines():
        p = line.split("\t")
        if len(p) < 6 or p[0] == p[1] or p[0] not in split or p[1] not in split:
            continue
        pid = float(p[2])
        pid = pid * 100 if pid <= 1 else pid
        if pid >= 30 and float(p[4]) >= 0.8 and float(p[5]) >= 0.8 and split[p[0]] != split[p[1]]:
            bad += 1
    assert bad == 0


def test_r2_domain_splits_cluster_disjoint_and_leakage_reported() -> None:
    for rule in ("domainJ", "domainP"):
        for seed in range(42, 52):
            rows = list(csv.DictReader((R2 / "data/frozen_splits" / f"{rule}_seed{seed}.csv").open()))
            cl_split: dict[str, set[str]] = {}
            for r in rows:
                cl_split.setdefault(r["cluster_id"], set()).add(r["split"])
            assert all(len(v) == 1 for v in cl_split.values())
    audit = list(csv.DictReader((R2 / "outputs/tables/s3_domain_split_leakage_audit.csv").open()))
    assert {a["rule"] for a in audit} == {"domainJ", "domainP"}
    assert max(float(a["max_test_train_identity"]) for a in audit if a["rule"] == "domainJ") < 50.0


def test_domain_arm_summary_recomputes_from_oof() -> None:
    oof = list(csv.DictReader((R2 / "outputs/tables/s3_domain_oof_predictions.csv").open()))
    summ = {(r["rule"], r["model"]): r for r in csv.DictReader((R2 / "outputs/tables/s3_domain_arm_summary.csv").open())}
    for (rule, model), r in summ.items():
        rs = [o for o in oof if o["rule"] == rule and o["model"] == model]
        f = f1_score([o["y_true"] for o in rs], [o["y_pred"] for o in rs], labels=FAMS, average="macro", zero_division=0)
        cov = np.mean([o["y_pred"] != "__ABSTAIN__" for o in rs])
        assert abs(f - float(r["macro_f1_abstain_as_error"])) < 1e-3
        assert abs(cov - float(r["coverage"])) < 1e-3


def test_hierarchy_family_level_has_ricin_b_as_named_class() -> None:
    """Guards the stage 2 defect: Ricin-B was silently merged into 'Other' because of a name mismatch."""
    meta = json.loads((R2 / "outputs/metrics/s3_hierarchy_label_maps.json").read_text())
    assert "Ricin-B" in meta["lectin_family"]["named"]
    assert meta["lectin_family"]["counts"].get("Ricin-B", 0) == 22


def test_atlas_overlap_counts_match_hits_file() -> None:
    best: dict[str, float] = {}
    for line in (R2 / "data/atlas_overlap/atlas_vs_own.tsv").read_text().splitlines():
        p = line.split("\t")
        pid = float(p[2])
        pid = pid * 100 if pid <= 1 else pid
        if float(p[4]) >= 0.8 and float(p[5]) >= 0.5:
            best[p[0]] = max(best.get(p[0], 0.0), pid)
    summ = json.loads((R2 / "outputs/metrics/s3_atlas_integration_summary.json").read_text())
    n90 = sum(1 for v in best.values() if v >= 90)
    assert summ["atlas_identity_bin_counts"][">=90%"] == n90




def test_foldseek_hits_to_benchmark_pdbs_are_excluded() -> None:
    train = set()
    for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open()):
        train |= {p.strip().lower() for p in r["pdb_ids"].split(";") if p.strip()}
    for r in csv.DictReader((R2 / "outputs/tables/s3_legume_foldseek_independent.csv").open()):
        if r["best_hit"]:
            assert r["best_hit"].split("_")[0].lower()[:4] not in train


def test_xai_summary_is_internally_consistent() -> None:
    xai = json.loads((R2 / "outputs/metrics/s3_xai_holo_summary.json").read_text())
    rows = list(csv.DictReader((R2 / "outputs/tables/s3_xai_holo_contacts.csv").open()))
    assert xai["n_structures"] == len(rows)
    assert abs(np.mean([float(r["occlusion_auroc"]) for r in rows]) - xai["occlusion_auroc"]["mean"]) < 1e-3
    assert xai["embedding_recompute_cosine_min"] > 0.99  # saliency pipeline reproduces the stored embeddings


def test_lora_closure_rows_match_summary() -> None:
    rows = list(csv.DictReader((R2 / "outputs/tables/s3_lora_closure_per_seed.csv").open()))
    summ = json.loads((R2 / "outputs/metrics/s3_lora_closure_summary.json").read_text())["summary"]
    for rule in ("domain_strict30", "domainJ"):
        rs = [r for r in rows if r["rule"] == rule]
        assert abs(np.mean([float(r["lora_test_macro_f1"]) for r in rs]) - summ[rule]["lora_mean_f1"]) < 1e-3


def test_hierarchy_tables_cover_all_arms_and_levels() -> None:
    rows = list(csv.DictReader((R2 / "outputs/tables/s3_hierarchy_all_arms.csv").open()))
    assert {r["level"] for r in rows} == {"lectin_fold", "lectin_class", "lectin_family"}
    assert {r["model"] for r in rows} == {"ESM2_650M_LogReg", "ESM2_35M_LogReg", "MMseqs2_1NN", "HMMER3_train_only", "AAC+DPC"}


def test_manuscript_numbers_traceable() -> None:
    rep = json.loads((R2 / "outputs/metrics/s3_number_check_report.json").read_text())
    assert rep["n_untraced"] == 0, rep["untraced"]

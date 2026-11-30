"""Cluster-bootstrap CIs, Holm multiplicity, A1-A7 ablations, calibration, OOD & temporal audits."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from safetensors.torch import load_file
from scipy.optimize import minimize_scalar
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
STUDY_CFG = yaml.safe_load((P7 / "configs" / "study.yaml").read_text(encoding="utf-8"))
LOCKED_HIER = yaml.safe_load((P7 / "configs" / "locked_hierarchy_v1.yaml").read_text(encoding="utf-8"))

PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
SPLIT_DIR = PROC_DIR / "frozen_splits"
INTERIM_DIR = P7 / "data" / "interim"
OUT_TABLES = P7 / "outputs" / "tables"

SEEDS = STUDY_CFG["splits"]["random_seeds"]
N_BOOT = STUDY_CFG["splits"]["bootstrap_resamples"]
ELIGIBLE_FAMILIES = sorted(LOCKED_HIER["eligible_families"])


def load_emb_dict(st_path: Path, ids_path: Path, key: str = "embeddings") -> dict[str, np.ndarray]:
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    mat = load_file(str(st_path))[key].numpy()
    return {sid: mat[i] for i, sid in enumerate(ids)}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[orig_idx] = val
        prev = val
    return adj


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    labels: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    uniq_cl = np.unique(clusters)
    cl_to_idx = {c: np.where(clusters == c)[0] for c in uniq_cl}
    pt = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    boots = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_cl, size=len(uniq_cl), replace=True)
        idx = np.concatenate([cl_to_idx[c] for c in sampled])
        boots.append(float(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def compute_ece_brier(probs: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true_idx).astype(float)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(conf)) * abs(acc[mask].mean() - conf[mask].mean())
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true_idx)), y_true_idx] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    return float(ece), brier


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)

    # Load per-seed results from /33, /34, 
    p12 = list(csv.DictReader((OUT_TABLES / "baselines_t12_per_seed.csv").open("r", encoding="utf-8")))
    p13 = list(csv.DictReader((OUT_TABLES / "baselines_t13_33_per_seed.csv").open("r", encoding="utf-8")))
    p16 = list(csv.DictReader((OUT_TABLES / "plm_probes_per_seed.csv").open("r", encoding="utf-8")))

    def get_series(rows: list[dict[str, str]], **filters: Any) -> dict[int, float]:
        out: dict[int, float] = {}
        for r in rows:
            if all(str(r.get(k, "")) == str(v) for k, v in filters.items()):
                out[int(r["seed"])] = float(r["test_macro_f1"])
        return out

    # Define A1-A7 ablation comparisons
    comparisons = [
        ("A1", "ESM2_650M_LogReg vs MMseqs2_1NN (full_30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p12, regime="full_30pct", model="MMseqs2_1NN")),
        ("A1", "ESM2_650M_LogReg vs HMMER3_train_only (full_30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p13, regime="full_30pct", model="HMMER3_train_only")),
        ("A1", "ESM2_650M_LogReg vs MMseqs2_iter3 (full_30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p13, regime="full_30pct", model="MMseqs2_iter3")),
        ("A1", "ESM2_650M_LogReg vs HMMER3_train_only (domain_30pct)", get_series(p16, regime="domain_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p13, regime="domain_30pct", model="HMMER3_train_only")),
        ("A2", "ESM2_650M vs ESM2_35M (full_30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p16, regime="full_30pct", plm="esm2_35m", probe="LogReg", level="lectin_family")),
        ("A2", "ESM2_650M vs ESM2_35M (domain_30pct)", get_series(p16, regime="domain_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p16, regime="domain_30pct", plm="esm2_35m", probe="LogReg", level="lectin_family")),
        ("A3", "Full-length vs Domain ESM2_650M (30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p16, regime="domain_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family")),
        ("A3", "Full-length vs LabelFree_250aa ESM2_650M (30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p16, regime="labelfree_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family")),
        ("A4", "Random vs 30pct Cluster-Disjoint ESM2_650M", get_series(p16, regime="full_random", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family")),
        ("A5", "ESM2_650M vs AAC+DPC (full_30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p12, regime="full_30pct", model="AAC+DPC")),
        ("A5", "ESM2_650M vs AAC+DPC (domain_30pct)", get_series(p16, regime="domain_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family"), get_series(p12, regime="domain_30pct", model="AAC+DPC")),
        ("A6", "Fold vs Family ESM2_650M (full_30pct)", get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_fold"), get_series(p16, regime="full_30pct", plm="esm2_650m", probe="LogReg", level="lectin_family")),
    ]

    ablation_rows: list[dict[str, Any]] = []
    by_arm: dict[str, list[int]] = defaultdict(list)
    for idx, (arm, desc, sa, sb) in enumerate(comparisons):
        common = sorted(set(sa.keys()) & set(sb.keys()))
        va = np.array([sa[s] for s in common], dtype=float)
        vb = np.array([sb[s] for s in common], dtype=float)
        diff = va - vb
        sd_d = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
        cohen_d = float(diff.mean() / sd_d) if sd_d > 1e-12 else 0.0
        _, pval = ttest_rel(va, vb) if sd_d > 1e-12 else (0.0, 1.0)
        if np.isnan(pval):
            pval = 1.0
        # 95% CI of mean difference across seeds
        ci_half = 2.262 * sd_d / np.sqrt(max(1, len(diff)))
        # MDD at 80% power, alpha=0.05 (two-sided paired t, ~2.8 * SE)
        mdd = 2.8 * sd_d / np.sqrt(max(1, len(diff)))
        ablation_rows.append(
            {
                "ablation_arm": arm,
                "comparison": desc,
                "n_seeds": len(common),
                "mean_a": round(float(va.mean()), 4),
                "mean_b": round(float(vb.mean()), 4),
                "delta_mean": round(float(diff.mean()), 4),
                "delta_ci95_lo": round(float(diff.mean() - ci_half), 4),
                "delta_ci95_hi": round(float(diff.mean() + ci_half), 4),
                "cohens_d": round(cohen_d, 3),
                "mdd_80pct_power": round(float(mdd), 4),
                "raw_p": float(f"{pval:.6e}"),
                "holm_p": 1.0,
            }
        )
        by_arm[arm].append(idx)

    # Holm-Bonferroni within each ablation arm
    for arm, idxs in by_arm.items():
        adj = holm_adjust([ablation_rows[i]["raw_p"] for i in idxs])
        for i, ap in zip(idxs, adj):
            ablation_rows[i]["holm_p"] = float(f"{ap:.6e}")

    # Add A7 (Selective Prediction: 70% coverage vs 100% coverage) from saved predictions below
    plm_preds = json.loads((INTERIM_DIR / "plm_test_predictions.json").read_text(encoding="utf-8"))
    # Pooled cluster-bootstrap & calibration for ESM2_650M LogReg on full_30pct & domain_30pct
    cal_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []

    fam_to_idx = {f: i for i, f in enumerate(ELIGIBLE_FAMILIES)}

    # Load cluster IDs for full_30pct & domain_30pct
    cl_lookup: dict[tuple[str, int, str], str] = {}
    for reg in ("full_30pct", "domain_30pct"):
        for seed in SEEDS:
            with (SPLIT_DIR / f"{reg}_seed{seed}.csv").open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    cl_lookup[(reg, seed, r["id"])] = r["cluster_id"]

    a7_full_cov100: dict[int, float] = {}
    a7_full_cov70: dict[int, float] = {}

    for reg in ("full_30pct", "domain_30pct"):
        for plm in ("esm2_650m", "esm2_35m"):
            sub = [r for r in plm_preds if r["regime"] == reg and r["plm"] == plm and r["probe"] == "LogReg" and r["y_true"] in fam_to_idx]
            if not sub:
                continue
            y_true = np.array([r["y_true"] for r in sub])
            y_pred = np.array([r["y_pred"] for r in sub])
            y_idx = np.array([fam_to_idx[r["y_true"]] for r in sub])
            probs = np.array([r["probs"] for r in sub], dtype=float)
            clusters = np.array([f"{r['seed']}_{cl_lookup[(reg, r['seed'], r['id'])]}" for r in sub])

            pt, lo, hi = cluster_bootstrap_ci(y_true, y_pred, clusters, ELIGIBLE_FAMILIES, n_boot=N_BOOT, seed=42)
            boot_rows.append({"regime": reg, "plm": plm, "macro_f1": round(pt, 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "n_clusters": int(len(np.unique(clusters)))})

            ece_raw, brier_raw = compute_ece_brier(probs, y_idx)
            # Temperature scaling fit on log-probs
            logp = np.log(np.clip(probs, 1e-8, 1.0))

            def nll_temp(t: float) -> float:
                scaled = logp / max(0.05, t)
                scaled -= scaled.max(axis=1, keepdims=True)
                p = np.exp(scaled)
                p /= p.sum(axis=1, keepdims=True)
                return float(-np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-8, 1.0))))

            opt_t = float(minimize_scalar(nll_temp, bounds=(0.1, 5.0), method="bounded").x)
            sc = logp / opt_t
            sc -= sc.max(axis=1, keepdims=True)
            probs_cal = np.exp(sc)
            probs_cal /= probs_cal.sum(axis=1, keepdims=True)
            ece_cal, brier_cal = compute_ece_brier(probs_cal, y_idx)
            cal_rows.append(
                {
                    "regime": reg,
                    "plm": plm,
                    "ece_raw": round(ece_raw, 4),
                    "brier_raw": round(brier_raw, 4),
                    "temp_opt": round(opt_t, 3),
                    "ece_temp_scaled": round(ece_cal, 4),
                    "brier_temp_scaled": round(brier_cal, 4),
                }
            )

            # Selective prediction curves
            confs = probs.max(axis=1)
            for cov_pct in (100, 90, 80, 70, 60):
                k = max(1, int(round(len(sub) * cov_pct / 100.0)))
                top_idx = np.argsort(-confs)[:k]
                mf1 = float(f1_score(y_true[top_idx], y_pred[top_idx], labels=ELIGIBLE_FAMILIES, average="macro", zero_division=0))
                acc = float(np.mean(y_true[top_idx] == y_pred[top_idx]))
                sel_rows.append({"regime": reg, "plm": plm, "coverage_pct": cov_pct, "n_kept": k, "macro_f1": round(mf1, 4), "accuracy": round(acc, 4)})

            if reg == "full_30pct" and plm == "esm2_650m":
                for s in SEEDS:
                    ssub = [r for r in sub if r["seed"] == s]
                    sy_t = np.array([r["y_true"] for r in ssub])
                    sy_p = np.array([r["y_pred"] for r in ssub])
                    sc_ = np.array([max(r["probs"]) for r in ssub])
                    a7_full_cov100[s] = float(f1_score(sy_t, sy_p, labels=ELIGIBLE_FAMILIES, average="macro", zero_division=0))
                    k70 = max(1, int(round(len(ssub) * 0.70)))
                    t70 = np.argsort(-sc_)[:k70]
                    a7_full_cov70[s] = float(f1_score(sy_t[t70], sy_p[t70], labels=ELIGIBLE_FAMILIES, average="macro", zero_division=0))

    # Add A7 row to ablation_rows
    va7 = np.array([a7_full_cov70[s] for s in SEEDS])
    vb7 = np.array([a7_full_cov100[s] for s in SEEDS])
    d7 = va7 - vb7
    sd7 = float(d7.std(ddof=1))
    _, p7 = ttest_rel(va7, vb7) if sd7 > 1e-12 else (0.0, 1.0)
    if np.isnan(p7):
        p7 = 1.0
    ablation_rows.append(
        {
            "ablation_arm": "A7",
            "comparison": "Selective 70% coverage vs 100% coverage (ESM2_650M, full_30pct)",
            "n_seeds": len(SEEDS),
            "mean_a": round(float(va7.mean()), 4),
            "mean_b": round(float(vb7.mean()), 4),
            "delta_mean": round(float(d7.mean()), 4),
            "delta_ci95_lo": round(float(d7.mean() - 2.262 * sd7 / np.sqrt(len(d7))), 4),
            "delta_ci95_hi": round(float(d7.mean() + 2.262 * sd7 / np.sqrt(len(d7))), 4),
            "cohens_d": round(float(d7.mean() / sd7) if sd7 > 1e-12 else 0.0, 3),
            "mdd_80pct_power": round(float(2.8 * sd7 / np.sqrt(len(d7))), 4),
            "raw_p": float(f"{p7:.6e}"),
            "holm_p": float(f"{p7:.6e}"),
        }
    )

    # F1 vs nearest_train_identity_cov80 on full_30pct_seed42
    near_map = {r["id"]: float(r["nearest_train_identity_cov80"]) for r in csv.DictReader((OUT_TABLES / "nearest_train_identity_30pct_seed42.csv").open("r", encoding="utf-8"))}
    s42_preds = [r for r in plm_preds if r["regime"] == "full_30pct" and r["plm"] == "esm2_650m" and r["probe"] == "LogReg" and r["seed"] == 42 and r["y_true"] in fam_to_idx]
    id_bins = [("<10% (no cov80 hit)", 0.0, 10.0), ("10-25%", 10.0, 25.0), ("25-30%", 25.0, 30.01)]
    f1_bin_rows = []
    for bname, lo_b, hi_b in id_bins:
        bsub = [r for r in s42_preds if lo_b <= near_map.get(r["id"], 0.0) < hi_b]
        if bsub:
            acc = float(np.mean([r["y_true"] == r["y_pred"] for r in bsub]))
            f1_bin_rows.append({"identity_bin": bname, "n_test": len(bsub), "accuracy": round(acc, 4)})

    # OOD & Temporal Audits using ESM-2 650M
    emb_full = load_emb_dict(EMB_DIR / "esm2_650m_full_layers.safetensors", EMB_DIR / "full_ids.json", "layer_33")
    emb_neg = load_emb_dict(EMB_DIR / "esm2_650m_negatives.safetensors", EMB_DIR / "negatives_ids.json")
    emb_ood_k = load_emb_dict(EMB_DIR / "esm2_650m_kingdom_ood.safetensors", EMB_DIR / "kingdom_ood_ids.json")

    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    ood_rows: list[dict[str, Any]] = []

    # Train reference 4-class LogReg on seed 42 full_30pct train+val for OOD rejection tests
    s42_rows = list(csv.DictReader((SPLIT_DIR / "full_30pct_seed42.csv").open("r", encoding="utf-8")))
    id_tr = [(r["id"], r["label"]) for r in s42_rows if r["split"] in ("train", "val")]
    id_te = [(r["id"], r["label"]) for r in s42_rows if r["split"] == "test"]
    sc_id = StandardScaler().fit(np.vstack([emb_full[s] for s, _ in id_tr]))
    clf_id = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42).fit(sc_id.transform(np.vstack([emb_full[s] for s, _ in id_tr])), [y for _, y in id_tr])
    id_maxp = clf_id.predict_proba(sc_id.transform(np.vstack([emb_full[s] for s, _ in id_te]))).max(axis=1)

    # Kingdom-shift OOD (an earlier curation array lectins)
    k_maxp = clf_id.predict_proba(sc_id.transform(np.vstack(list(emb_ood_k.values())))).max(axis=1)
    auroc_k = float(roc_auc_score(np.concatenate([np.ones(len(id_maxp)), np.zeros(len(k_maxp))]), np.concatenate([id_maxp, k_maxp])))
    ood_rows.append({"audit": "Kingdom_shift_OOD (an earlier curation non-plant/array)", "n_in_dist": len(id_maxp), "n_ood": len(k_maxp), "auroc_max_softmax": round(auroc_k, 4), "mean_maxp_id": round(float(id_maxp.mean()), 4), "mean_maxp_ood": round(float(k_maxp.mean()), 4)})

    # Below-floor plant lectin families OOD
    below_ids = [r["id"] for r in csv.DictReader((SPLIT_DIR / "ood_below_floor_families.csv").open("r", encoding="utf-8")) if r["id"] in emb_full]
    b_maxp = clf_id.predict_proba(sc_id.transform(np.vstack([emb_full[s] for s in below_ids]))).max(axis=1)
    auroc_b = float(roc_auc_score(np.concatenate([np.ones(len(id_maxp)), np.zeros(len(b_maxp))]), np.concatenate([id_maxp, b_maxp])))
    ood_rows.append({"audit": "Below_floor_plant_families_OOD", "n_in_dist": len(id_maxp), "n_ood": len(b_maxp), "auroc_max_softmax": round(auroc_b, 4), "mean_maxp_id": round(float(id_maxp.mean()), 4), "mean_maxp_ood": round(float(b_maxp.mean()), 4)})

    # LOFO OOD (4 held-out families)
    for lofo_path in sorted(SPLIT_DIR.glob("lofo_*.csv")):
        lrows = list(csv.DictReader(lofo_path.open("r", encoding="utf-8")))
        ltr = [(r["id"], r["label"]) for r in lrows if r["split"] == "train"]
        lva = [(r["id"], r["label"]) for r in lrows if r["split"] == "val"]
        lood = [(r["id"], r["label"]) for r in lrows if r["split"] == "ood_test"]
        sc_l = StandardScaler().fit(np.vstack([emb_full[s] for s, _ in ltr]))
        clf_l = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42).fit(sc_l.transform(np.vstack([emb_full[s] for s, _ in ltr])), [y for _, y in ltr])
        p_in = clf_l.predict_proba(sc_l.transform(np.vstack([emb_full[s] for s, _ in lva]))).max(axis=1)
        p_out = clf_l.predict_proba(sc_l.transform(np.vstack([emb_full[s] for s, _ in lood]))).max(axis=1)
        auroc_l = float(roc_auc_score(np.concatenate([np.ones(len(p_in)), np.zeros(len(p_out))]), np.concatenate([p_in, p_out])))
        ood_rows.append({"audit": f"LOFO_{lofo_path.stem.replace('lofo_', '')}", "n_in_dist": len(p_in), "n_ood": len(p_out), "auroc_max_softmax": round(auroc_l, 4), "mean_maxp_id": round(float(p_in.mean()), 4), "mean_maxp_ood": round(float(p_out.mean()), 4)})

    # Task 0 hard-negative decoy stratification (seed 42)
    neg_meta = {r["neg_id"]: r["neg_type"] for r in csv.DictReader((PROC_DIR / "hard_negatives.csv").open("r", encoding="utf-8"))}
    t0_rows = list(csv.DictReader((SPLIT_DIR / "gate_30pct_seed42.csv").open("r", encoding="utf-8")))
    emb_t0 = {**emb_full, **emb_neg}
    t0_tr = [(r["id"], r["label"]) for r in t0_rows if r["split"] in ("train", "val")]
    t0_te = [(r["id"], r["label"]) for r in t0_rows if r["split"] == "test"]
    sc_t0 = StandardScaler().fit(np.vstack([emb_t0[s] for s, _ in t0_tr]))
    clf_t0 = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42).fit(sc_t0.transform(np.vstack([emb_t0[s] for s, _ in t0_tr])), [y for _, y in t0_tr])
    for ntype in ("arcelin_amylase_inh", "lecrk_kinase_dom", "viridiplantae_nonlectin"):
        sub_n = [s for s, y in t0_te if y == "0" and neg_meta.get(s) == ntype]
        if sub_n:
            preds_n = clf_t0.predict(sc_t0.transform(np.vstack([emb_t0[s] for s in sub_n])))
            rej_rate = float(np.mean(preds_n == "0"))
            ood_rows.append({"audit": f"Task0_decoy_rejection_{ntype}", "n_in_dist": 0, "n_ood": len(sub_n), "auroc_max_softmax": round(rej_rate, 4), "mean_maxp_id": 0.0, "mean_maxp_ood": round(rej_rate, 4)})

    # Temporal hold-out evaluation (train on pre-cutoff eligible records, test on post-cutoff eligible records)
    temp_ids = {r["record_id"] for r in csv.DictReader((PROC_DIR / "temporal_holdout.csv").open("r", encoding="utf-8"))}
    pre_tr = [(rid, master[rid]["lectin_family"]) for rid in emb_full if rid not in temp_ids and master[rid]["lectin_family"] in ELIGIBLE_FAMILIES]
    post_te = [(rid, master[rid]["lectin_family"]) for rid in emb_full if rid in temp_ids and master[rid]["lectin_family"] in ELIGIBLE_FAMILIES]
    if post_te:
        sc_tp = StandardScaler().fit(np.vstack([emb_full[s] for s, _ in pre_tr]))
        clf_tp = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42).fit(sc_tp.transform(np.vstack([emb_full[s] for s, _ in pre_tr])), [y for _, y in pre_tr])
        p_tp = clf_tp.predict(sc_tp.transform(np.vstack([emb_full[s] for s, _ in post_te])))
        y_tp = [y for _, y in post_te]
        acc_tp = float(np.mean(p_tp == np.array(y_tp)))
        mf1_tp = float(f1_score(y_tp, p_tp, labels=sorted(set(y_tp)), average="macro", zero_division=0))
        ood_rows.append({"audit": "Temporal_holdout_post_2021_04_30", "n_in_dist": len(pre_tr), "n_ood": len(post_te), "auroc_max_softmax": round(mf1_tp, 4), "mean_maxp_id": round(acc_tp, 4), "mean_maxp_ood": round(mf1_tp, 4)})

    for name, rows in (
        ("ablation_suite_A1_to_A7.csv", ablation_rows),
        ("cluster_bootstrap_ci_summary.csv", boot_rows),
        ("calibration_summary.csv", cal_rows),
        ("selective_prediction_curves.csv", sel_rows),
        ("f1_vs_nearest_identity.csv", f1_bin_rows),
        ("ood_and_temporal_audit.csv", ood_rows),
    ):
        with (OUT_TABLES / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(json.dumps({"ablations": len(ablation_rows), "boot_rows": len(boot_rows), "cal_rows": len(cal_rows), "ood_rows": len(ood_rows)}, indent=2))


if __name__ == "__main__":
    main()

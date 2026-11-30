"""Classical AAC/DPC baselines and MMseqs2 1-NN baseline across 10 seeds and regimes."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
STUDY_CFG = yaml.safe_load((P7 / "configs" / "study.yaml").read_text(encoding="utf-8"))
LOCKED_HIER = yaml.safe_load((P7 / "configs" / "locked_hierarchy_v1.yaml").read_text(encoding="utf-8"))

PROC_DIR = P7 / "data" / "processed"
INTERIM_DIR = P7 / "data" / "interim"
SPLIT_DIR = PROC_DIR / "frozen_splits"
OUT_TABLES = P7 / "outputs" / "tables"

AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AAS)}
DIPEPTIDES = [a + b for a in AAS for b in AAS]
DP_IDX = {dp: i for i, dp in enumerate(DIPEPTIDES)}
SEEDS = STUDY_CFG["splits"]["random_seeds"]
ELIGIBLE_FAMILIES = sorted(LOCKED_HIER["eligible_families"])


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur = ""
    buf: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                seqs[cur] = "".join(buf)
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        seqs[cur] = "".join(buf)
    return seqs


def compute_aac_dpc(seqs: dict[str, str]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sid, seq in seqs.items():
        n = len(seq)
        aac = np.zeros(20, dtype=np.float32)
        for ch in seq:
            idx = AA_IDX.get(ch)
            if idx is not None:
                aac[idx] += 1.0
        if n > 0:
            aac /= n

        dpc = np.zeros(400, dtype=np.float32)
        for i in range(n - 1):
            idx = DP_IDX.get(seq[i : i + 2])
            if idx is not None:
                dpc[idx] += 1.0
        if n > 1:
            dpc /= (n - 1)
        feats[sid] = (aac, dpc, np.concatenate([aac, dpc]))
    return feats


def load_mmseqs_hits(tsv_path: Path) -> dict[str, list[tuple[str, float, float]]]:
    hits: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            q, t = parts[0], parts[1]
            if q == t:
                continue
            evalue = float(parts[6])
            bits = float(parts[7])
            hits[q].append((t, evalue, bits))
    return hits


def eval_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    full_seqs = read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    dom_seqs = read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")
    neg_seqs = read_fasta(PROC_DIR / "hard_negatives.fasta")

    all_seqs = {**full_seqs, **dom_seqs, **neg_seqs}
    feats = compute_aac_dpc(all_seqs)

    full_hits = load_mmseqs_hits(INTERIM_DIR / "mmseqs_allvsall_full.tsv")
    dom_hits = load_mmseqs_hits(INTERIM_DIR / "mmseqs_allvsall_domain.tsv")

    regimes = ["full_30pct", "full_50pct", "full_70pct", "full_90pct", "full_random", "domain_30pct", "gate_30pct"]
    per_seed_rows: list[dict[str, Any]] = []

    for regime in regimes:
        labels = ["0", "1"] if regime == "gate_30pct" else ELIGIBLE_FAMILIES
        for seed in SEEDS:
            split_path = SPLIT_DIR / f"{regime}_seed{seed}.csv"
            with split_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"]) for r in rows if r["split"] == "test"]
            if not va or not te:
                continue

            y_tr = [y for _, y in tr]
            y_va = [y for _, y in va]
            y_te = [y for _, y in te]

            # 1. Classical AAC, DPC, AAC+DPC
            for fname, fidx in (("AAC", 0), ("DPC", 1), ("AAC+DPC", 2)):
                X_tr = np.vstack([feats[sid][fidx] for sid, _ in tr])
                X_va = np.vstack([feats[sid][fidx] for sid, _ in va])
                X_te = np.vstack([feats[sid][fidx] for sid, _ in te])

                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                X_va_s = scaler.transform(X_va)
                X_te_s = scaler.transform(X_te)

                best_c = 1.0
                best_val_f1 = -1.0
                for c in (0.01, 0.1, 1.0, 10.0):
                    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed)
                    clf.fit(X_tr_s, y_tr)
                    p_va = clf.predict(X_va_s).tolist()
                    vf1 = float(f1_score(y_va, p_va, labels=labels, average="macro", zero_division=0))
                    if vf1 > best_val_f1:
                        best_val_f1 = vf1
                        best_c = c

                clf = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced", random_state=seed)
                clf.fit(X_tr_s, y_tr)
                p_te = clf.predict(X_te_s).tolist()
                m = eval_metrics(y_te, p_te, labels)
                per_seed_rows.append(
                    {
                        "regime": regime,
                        "seed": seed,
                        "model": fname,
                        "tuned_param": f"C={best_c}",
                        "val_macro_f1": round(best_val_f1, 4),
                        "test_macro_f1": round(m["macro_f1"], 4),
                        "test_weighted_f1": round(m["weighted_f1"], 4),
                        "test_balanced_acc": round(m["balanced_acc"], 4),
                        "test_mcc": round(m["mcc"], 4),
                        "coverage": 1.0,
                        "covered_macro_f1": round(m["macro_f1"], 4),
                    }
                )

            # 2. MMseqs2 1-NN (skip gate since negatives aren't in allvsall_full)
            if regime != "gate_30pct":
                hits_db = dom_hits if regime == "domain_30pct" else full_hits
                tr_map = {sid: lbl for sid, lbl in tr}

                def predict_mmseqs(items: list[tuple[str, str]], ethr: float) -> tuple[list[str], list[int]]:
                    preds: list[str] = []
                    cov_idx: list[int] = []
                    for i, (q, _) in enumerate(items):
                        cand = [h for h in hits_db.get(q, []) if h[0] in tr_map and h[1] <= ethr]
                        if cand:
                            best_t = max(cand, key=lambda h: (h[2], -h[1]))[0]
                            preds.append(tr_map[best_t])
                            cov_idx.append(i)
                        else:
                            preds.append("__ABSTAIN__")
                    return preds, cov_idx

                best_e = 1e-3
                best_val_f1 = -1.0
                for ethr in (1e-1, 1e-3, 1e-5, 1e-10):
                    p_va, _ = predict_mmseqs(va, ethr)
                    vf1 = float(f1_score(y_va, p_va, labels=labels, average="macro", zero_division=0))
                    if vf1 > best_val_f1:
                        best_val_f1 = vf1
                        best_e = ethr

                p_te, cov_idx = predict_mmseqs(te, best_e)
                m = eval_metrics(y_te, p_te, labels)
                cov_frac = len(cov_idx) / max(1, len(te))
                cov_f1 = (
                    float(
                        f1_score(
                            [y_te[i] for i in cov_idx],
                            [p_te[i] for i in cov_idx],
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        )
                    )
                    if cov_idx
                    else 0.0
                )
                per_seed_rows.append(
                    {
                        "regime": regime,
                        "seed": seed,
                        "model": "MMseqs2_1NN",
                        "tuned_param": f"evalue<={best_e}",
                        "val_macro_f1": round(best_val_f1, 4),
                        "test_macro_f1": round(m["macro_f1"], 4),
                        "test_weighted_f1": round(m["weighted_f1"], 4),
                        "test_balanced_acc": round(m["balanced_acc"], 4),
                        "test_mcc": round(m["mcc"], 4),
                        "coverage": round(cov_frac, 4),
                        "covered_macro_f1": round(cov_f1, 4),
                    }
                )

    with (OUT_TABLES / "baselines_t12_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    # Summary across 10 seeds
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in per_seed_rows:
        grouped[(r["regime"], r["model"])].append(r)

    summary_rows: list[dict[str, Any]] = []
    for (regime, model), grp in sorted(grouped.items()):
        f1s = np.array([g["test_macro_f1"] for g in grp], dtype=float)
        wf1s = np.array([g["test_weighted_f1"] for g in grp], dtype=float)
        baccs = np.array([g["test_balanced_acc"] for g in grp], dtype=float)
        mccs = np.array([g["test_mcc"] for g in grp], dtype=float)
        covs = np.array([g["coverage"] for g in grp], dtype=float)
        summary_rows.append(
            {
                "regime": regime,
                "model": model,
                "n_seeds": len(grp),
                "macro_f1_mean": round(float(f1s.mean()), 4),
                "macro_f1_sd": round(float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0, 4),
                "weighted_f1_mean": round(float(wf1s.mean()), 4),
                "balanced_acc_mean": round(float(baccs.mean()), 4),
                "mcc_mean": round(float(mccs.mean()), 4),
                "coverage_mean": round(float(covs.mean()), 4),
            }
        )

    with (OUT_TABLES / "baselines_t12_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(json.dumps({"per_seed_rows": len(per_seed_rows), "summary_rows": len(summary_rows)}, indent=2))


if __name__ == "__main__":
    main()

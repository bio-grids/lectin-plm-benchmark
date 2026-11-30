"""Reconstruct pooled OOF predictions & run paired 30%-ID cluster bootstrap (2,000 resamples) + Holm."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
PROC_DIR = P7 / "data" / "processed"
SPLIT_DIR = PROC_DIR / "frozen_splits"
INTERIM_DIR = P7 / "data" / "interim"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA20)}


def _read_fasta(path: Path) -> dict[str, str]:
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


def _featurize_aac_dpc(seq: str) -> np.ndarray:
    s = [c for c in seq if c in AA_IDX]
    n = max(1, len(s))
    aac = np.zeros(20, dtype=float)
    for c in s:
        aac[AA_IDX[c]] += 1.0
    aac /= n
    dpc = np.zeros(400, dtype=float)
    nd = max(1, len(s) - 1)
    for i in range(len(s) - 1):
        dpc[AA_IDX[s[i]] * 20 + AA_IDX[s[i + 1]]] += 1.0
    dpc /= nd
    return np.concatenate([aac, dpc])


def _load_mmseqs_hits(tsv_path: Path) -> dict[str, list[tuple[str, float, float]]]:
    hits: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4:
            q, t, ident, bits = p[0], p[1], float(p[2]), float(p[3])
            if q != t:
                hits[q].append((t, ident, bits))
    return hits


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[orig_idx] = val
        prev = val
    return adj


def _paired_cluster_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    labels: list[str],
    n_boot: int = 2000,
    seed: int = 42,
    margin: float = 0.02,
) -> dict[str, Any]:
    map_a = {(int(r["seed"]), r["id"]): r for r in rows_a}
    map_b = {(int(r["seed"]), r["id"]): r for r in rows_b}
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)

    if len(common_keys) > 0:
        by_cluster: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        yt_all, ya_all, yb_all = [], [], []
        for k in common_keys:
            ra, rb = map_a[k], map_b[k]
            cl = ra["cluster_id"]
            by_cluster[cl].append((ra["y_true"], ra["y_pred"], rb["y_pred"]))
            yt_all.append(ra["y_true"])
            ya_all.append(ra["y_pred"])
            yb_all.append(rb["y_pred"])

        pt_a = float(f1_score(yt_all, ya_all, labels=labels, average="macro", zero_division=0))
        pt_b = float(f1_score(yt_all, yb_all, labels=labels, average="macro", zero_division=0))
        pt_delta = pt_a - pt_b

        clusters = sorted(by_cluster.keys())
        for b in range(n_boot):
            sampled = rng.choice(clusters, size=len(clusters), replace=True)
            yt_b, ya_b, yb_b = [], [], []
            for cl in sampled:
                for yt, pa, pb in by_cluster[str(cl)]:
                    yt_b.append(yt)
                    ya_b.append(pa)
                    yb_b.append(pb)
            fa = float(f1_score(yt_b, ya_b, labels=labels, average="macro", zero_division=0))
            fb = float(f1_score(yt_b, yb_b, labels=labels, average="macro", zero_division=0))
            deltas[b] = fa - fb
        n_pairs = len(common_keys)
        n_clusters = len(clusters)
    else:
        # Unpaired two-sample cluster bootstrap (for cross-regime comparisons A3/A4)
        by_cl_a: dict[str, list[tuple[str, str]]] = defaultdict(list)
        by_cl_b: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for r in rows_a:
            by_cl_a[r["cluster_id"]].append((r["y_true"], r["y_pred"]))
        for r in rows_b:
            by_cl_b[r["cluster_id"]].append((r["y_true"], r["y_pred"]))

        pt_a = float(f1_score([r["y_true"] for r in rows_a], [r["y_pred"] for r in rows_a], labels=labels, average="macro", zero_division=0))
        pt_b = float(f1_score([r["y_true"] for r in rows_b], [r["y_pred"] for r in rows_b], labels=labels, average="macro", zero_division=0))
        pt_delta = pt_a - pt_b

        cl_a = sorted(by_cl_a.keys())
        cl_b = sorted(by_cl_b.keys())
        for b in range(n_boot):
            samp_a = rng.choice(cl_a, size=len(cl_a), replace=True)
            samp_b = rng.choice(cl_b, size=len(cl_b), replace=True)
            yt_a, yp_a = zip(*[pair for cl in samp_a for pair in by_cl_a[str(cl)]])
            yt_b, yp_b = zip(*[pair for cl in samp_b for pair in by_cl_b[str(cl)]])
            fa = float(f1_score(yt_a, yp_a, labels=labels, average="macro", zero_division=0))
            fb = float(f1_score(yt_b, yp_b, labels=labels, average="macro", zero_division=0))
            deltas[b] = fa - fb
        n_pairs = min(len(rows_a), len(rows_b))
        n_clusters = len(cl_a) + len(cl_b)

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    se = float(deltas.std(ddof=1))
    mdd = round(2.8 * se, 4)
    # Two-sided bootstrap p-value
    p_val = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    p_val = min(1.0, max(1.0 / (n_boot + 1), p_val))

    if lo > 0.0:
        verdict = "superior_A"
    elif hi < 0.0:
        verdict = "superior_B"
    elif lo >= -margin and hi <= margin:
        verdict = "non_inferior"
    else:
        verdict = "inconclusive_at_this_power"

    return {
        "n_oof_pairs": n_pairs,
        "n_clusters": n_clusters,
        "macro_f1_a": round(pt_a, 4),
        "macro_f1_b": round(pt_b, 4),
        "delta_mean": round(pt_delta, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "boot_se": round(se, 4),
        "mdd_80pct_power": mdd,
        "raw_p": float(f"{p_val:.6e}"),
        "verdict": verdict,
    }


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    # Load cluster IDs from splits
    cluster_lookup: dict[tuple[str, int, str], str] = {}
    for regime in ("full_30pct", "domain_30pct", "labelfree_30pct", "full_random"):
        for seed in SEEDS:
            sp_path = SPLIT_DIR / f"{regime}_seed{seed}.csv"
            if not sp_path.exists():
                continue
            for r in csv.DictReader(sp_path.open("r", encoding="utf-8")):
                cluster_lookup[(regime, seed, r["id"])] = r.get("cluster_id", r["id"])

    oof_rows: list[dict[str, Any]] = []

    # 1. Load PLM predictions (ESM-2 650M, ESM-2 35M, lectin_family level only)
    fam_labels = {"GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"}
    plm_preds = json.loads((INTERIM_DIR / "plm_test_predictions.json").read_text(encoding="utf-8"))
    for r in plm_preds:
        if (
            r["regime"] in ("full_30pct", "domain_30pct", "labelfree_30pct", "full_random")
            and r["probe"] == "LogReg"
            and r.get("level", "lectin_family") == "lectin_family"
            and r["y_true"] in fam_labels
        ):
            max_p = max(r["probs"]) if r.get("probs") else 1.0
            oof_rows.append(
                {
                    "regime": r["regime"],
                    "model": f"{r['plm']}_LogReg",
                    "seed": int(r["seed"]),
                    "id": r["id"],
                    "cluster_id": cluster_lookup.get((r["regime"], int(r["seed"]), r["id"]), r["id"]),
                    "y_true": r["y_true"],
                    "y_pred": r["y_pred"],
                    "max_prob": round(float(max_p), 6),
                }
            )

    # 2. Load HMMER3, MMseqs2_iter3, jackhmmer, Foldseek, Pfam from all_preds.json
    all_preds = json.loads((INTERIM_DIR / "t13_33_work" / "all_preds.json").read_text(encoding="utf-8"))
    for r in all_preds:
        oof_rows.append(
            {
                "regime": r["regime"],
                "model": r["model"],
                "seed": int(r["seed"]),
                "id": r["id"],
                "cluster_id": cluster_lookup.get((r["regime"], int(r["seed"]), r["id"]), r["id"]),
                "y_true": r["y_true"],
                "y_pred": r["y_pred"],
                "max_prob": 0.0 if r["y_pred"] == "__ABSTAIN__" else 1.0,
            }
        )

    # 3. Reconstruct MMseqs2_1NN and AAC+DPC for full_30pct and domain_30pct
    full_seqs = _read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    dom_seqs = _read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")
    mm_full = _load_mmseqs_hits(INTERIM_DIR / "mmseqs_allvsall_full.tsv")
    mm_dom = _load_mmseqs_hits(INTERIM_DIR / "mmseqs_allvsall_domain.tsv")
    labels = sorted({r["y_true"] for r in oof_rows if r["regime"] == "full_30pct"})

    for regime, seq_db, mm_hits in (("full_30pct", full_seqs, mm_full), ("domain_30pct", dom_seqs, mm_dom)):
        feat_cache = {sid: _featurize_aac_dpc(seq) for sid, seq in seq_db.items()}
        for seed in SEEDS:
            sp_rows = list(csv.DictReader((SPLIT_DIR / f"{regime}_seed{seed}.csv").open("r", encoding="utf-8")))
            tr = [(r["id"], r["label"]) for r in sp_rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in sp_rows if r["split"] == "val"]
            te = [(r["id"], r["label"]) for r in sp_rows if r["split"] == "test"]
            tr_map = dict(tr)

            # MMseqs2_1NN
            for qid, yt in te:
                cand = [h for h in mm_hits.get(qid, []) if h[0] in tr_map]
                yp = tr_map[max(cand, key=lambda h: h[2])[0]] if cand else "__ABSTAIN__"
                oof_rows.append(
                    {
                        "regime": regime,
                        "model": "MMseqs2_1NN",
                        "seed": seed,
                        "id": qid,
                        "cluster_id": cluster_lookup.get((regime, seed, qid), qid),
                        "y_true": yt,
                        "y_pred": yp,
                        "max_prob": 0.0 if yp == "__ABSTAIN__" else 1.0,
                    }
                )

            # AAC+DPC LogReg
            X_tr = np.vstack([feat_cache[x] for x, _ in tr])
            X_va = np.vstack([feat_cache[x] for x, _ in va])
            X_te = np.vstack([feat_cache[x] for x, _ in te])
            y_tr = [y for _, y in tr]
            y_va = [y for _, y in va]
            sc_tr = StandardScaler().fit(X_tr)
            best_c, best_vf1, best_clf = 1.0, -1.0, None
            for c in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=seed)
                clf.fit(sc_tr.transform(X_tr), y_tr)
                vf1 = float(f1_score(y_va, clf.predict(sc_tr.transform(X_va)), labels=labels, average="macro", zero_division=0))
                if vf1 > best_vf1:
                    best_c, best_vf1, best_clf = c, vf1, clf
            preds_te = best_clf.predict(sc_tr.transform(X_te))
            probs_te = best_clf.predict_proba(sc_tr.transform(X_te)).max(axis=1)
            for (qid, yt), yp, mp in zip(te, preds_te, probs_te):
                oof_rows.append(
                    {
                        "regime": regime,
                        "model": "AAC+DPC",
                        "seed": seed,
                        "id": qid,
                        "cluster_id": cluster_lookup.get((regime, seed, qid), qid),
                        "y_true": yt,
                        "y_pred": str(yp),
                        "max_prob": round(float(mp), 6),
                    }
                )

    oof_path = OUT_TABLES / "s2_oof_predictions.csv"
    with oof_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
        w.writeheader()
        w.writerows(oof_rows)

    def _get(reg: str, mod: str) -> list[dict[str, Any]]:
        return [r for r in oof_rows if r["regime"] == reg and r["model"] == mod]

    comparisons = [
        ("A1", "ESM2_650M_LogReg vs MMseqs2_1NN (full_30pct)", _get("full_30pct", "esm2_650m_LogReg"), _get("full_30pct", "MMseqs2_1NN")),
        ("A1", "ESM2_650M_LogReg vs HMMER3_train_only (full_30pct)", _get("full_30pct", "esm2_650m_LogReg"), _get("full_30pct", "HMMER3_train_only")),
        ("A1", "ESM2_650M_LogReg vs MMseqs2_iter3 (full_30pct)", _get("full_30pct", "esm2_650m_LogReg"), _get("full_30pct", "MMseqs2_iter3")),
        ("A1", "ESM2_650M_LogReg vs HMMER3_train_only (domain_30pct)", _get("domain_30pct", "esm2_650m_LogReg"), _get("domain_30pct", "HMMER3_train_only")),
        ("A2", "ESM2_650M vs ESM2_35M (full_30pct)", _get("full_30pct", "esm2_650m_LogReg"), _get("full_30pct", "esm2_35m_LogReg")),
        ("A2", "ESM2_650M vs ESM2_35M (domain_30pct)", _get("domain_30pct", "esm2_650m_LogReg"), _get("domain_30pct", "esm2_35m_LogReg")),
        ("A3", "Full-length vs Domain ESM2_650M (30pct)", _get("full_30pct", "esm2_650m_LogReg"), _get("domain_30pct", "esm2_650m_LogReg")),
        ("A3", "Full-length vs LabelFree_250aa ESM2_650M (30pct)", _get("full_30pct", "esm2_650m_LogReg"), _get("labelfree_30pct", "esm2_650m_LogReg")),
        ("A4", "Random vs 30pct Cluster-Disjoint ESM2_650M", _get("full_random", "esm2_650m_LogReg"), _get("full_30pct", "esm2_650m_LogReg")),
        ("A5", "ESM2_650M vs AAC+DPC (full_30pct)", _get("full_30pct", "esm2_650m_LogReg"), _get("full_30pct", "AAC+DPC")),
        ("A5", "ESM2_650M vs AAC+DPC (domain_30pct)", _get("domain_30pct", "esm2_650m_LogReg"), _get("domain_30pct", "AAC+DPC")),
    ]

    # Note: for A3 Full vs Domain, cluster IDs match on the underlying protein record_id (strip _D1 suffix if needed)
    results: list[dict[str, Any]] = []
    by_arm: dict[str, list[int]] = defaultdict(list)
    for idx, (arm, desc, ra, rb) in enumerate(comparisons):
        res = _paired_cluster_bootstrap(ra, rb, labels=labels)
        results.append({"ablation_arm": arm, "comparison": desc, **res, "holm_p": 1.0})
        by_arm[arm].append(idx)

    for arm, idxs in by_arm.items():
        adj = _holm_adjust([results[i]["raw_p"] for i in idxs])
        for i, ap in zip(idxs, adj):
            results[i]["holm_p"] = float(f"{ap:.6e}")

    with (OUT_TABLES / "s2_ablation_cluster_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    (OUT_METRICS / "s2_bootstrap_verdicts.json").write_text(json.dumps({"comparisons": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(oof_rows)} OOF predictions and {len(results)} paired cluster-bootstrap verdicts.")


if __name__ == "__main__":
    main()

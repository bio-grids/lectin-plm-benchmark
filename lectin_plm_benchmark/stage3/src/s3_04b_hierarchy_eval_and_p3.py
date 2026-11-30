"""all arms at every hierarchy level (corrected labels) + identity-stratified external check on the the earlier curation atlas.

Part A: ESM-2 650M/35M LogReg, MMseqs2 1-NN, AAC+DPC, HMMER3 train-only at fold/class/family level on the corrected splits,
        pooled out-of-fold, 2,000-resample cluster bootstrap, paired verdicts ESM-2 650M vs every other arm.
Part B: final ESM-2 650M models (fold / class / family) trained on all 411 sequences with an open-set rule whose thresholds come from
        cluster-grouped cross-validation. Applied to the 720 the earlier curation atlas sequences, scored per group and per identity-to-P7 bin.
        Added after review: 280/720 atlas sequences are >=90% identical to a P7 sequence, so only the low-identity strata are external.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
R2 = P7 / "stage3"
SPL = R2 / "data" / "frozen_splits"
OUT_T = R2 / "outputs" / "tables"
OUT_M = R2 / "outputs" / "metrics"
EMB = P7 / "data" / "processed" / "embeddings"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
LEVELS = ["lectin_fold", "lectin_class", "lectin_family"]

spec = importlib.util.spec_from_file_location("s2_03", R1 / "src" / "s2_03_cluster_bootstrap_stats.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)

P3_MAP = {
    "Hevein/Chitin-binding": {"lectin_family": "Hevein / chitin-binding", "lectin_fold": "small protein / Knottin", "lectin_class": "hevein-like"},
    "Jacalin-related": {"lectin_family": "Jacalin-related", "lectin_fold": "b-prism I", "lectin_class": "Jacalin-like"},
    "Legume L-type": {"lectin_family": "Legume lectin (L-type)", "lectin_fold": "b-sandwich / ConA-like", "lectin_class": "L-type (legume lectin)"},
    "Monocot GNA-like": {"lectin_family": "GNA-like (monocot)", "lectin_fold": "b-prism II", "lectin_class": "Monocot-lectin like"},
    "Ricin-B": {"lectin_family": "Ricin-B", "lectin_fold": "b-trefoil", "lectin_class": "Ricin-like"},
}


def bin_id(x: float) -> str:
    return "<30%" if x < 30 else ("30-90%" if x < 90 else ">=90%")


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_M.mkdir(parents=True, exist_ok=True)
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8"))}
    full_ids = json.loads((EMB / "full_ids.json").read_text(encoding="utf-8"))
    idx = {s: i for i, s in enumerate(full_ids)}
    e650 = load_file(str(EMB / "esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    e35 = load_file(str(EMB / "esm2_35m_full_layers.safetensors"))["layer_12"].numpy()
    seqs = r1._read_fasta(P7 / "data/processed/lectin_full_dedup.fasta")
    feats = {k: r1._featurize_aac_dpc(v) for k, v in seqs.items()}
    mm = r1._load_mmseqs_hits(P7 / "data/interim/mmseqs_allvsall_full.tsv")
    hm = defaultdict(dict)
    for r in json.loads((R2 / "data/hmmer_hier_preds.json").read_text(encoding="utf-8")):
        hm[(r["level"], int(r["seed"]))][r["id"]] = r["y_pred"]

    def fit_predict(Xtr, ytr, Xva, yva, Xte, labels, seed, c_grid, max_iter):
        sc = StandardScaler().fit(Xtr)
        best, bf = None, -1.0
        for c in c_grid:
            clf = LogisticRegression(C=c, max_iter=max_iter, class_weight="balanced", random_state=seed).fit(sc.transform(Xtr), ytr)
            f = float(f1_score(yva, clf.predict(sc.transform(Xva)), labels=labels, average="macro", zero_division=0))
            if f > bf:
                bf, best = f, clf
        pr = best.predict_proba(sc.transform(Xte))
        return best.classes_[pr.argmax(1)], pr.max(1)

    arm_rows, ver_rows = [], []
    level_labels = {}
    for lvl in LEVELS:
        oof: list[dict[str, Any]] = []
        for seed in SEEDS:
            rows = list(csv.DictReader((SPL / f"hier_{lvl}_seed{seed}.csv").open(encoding="utf-8")))
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"] or tr[: min(20, len(tr))]
            te = [(r["id"], r["label"], r["cluster_id"]) for r in rows if r["split"] == "test"]
            labels = sorted({r["label"] for r in rows})
            level_labels[lvl] = labels
            trm = dict(tr)
            ytr, yva = [y for _, y in tr], [y for _, y in va]

            def add(model: str, qid: str, yt: str, cl: str, yp: str) -> None:
                oof.append({"level": lvl, "model": model, "seed": seed, "id": qid, "cluster_id": cl, "y_true": yt, "y_pred": str(yp)})

            for name, mat in (("ESM2_650M_LogReg", e650), ("ESM2_35M_LogReg", e35)):
                pr, _ = fit_predict(mat[[idx[i] for i, _ in tr]], ytr, mat[[idx[i] for i, _ in va]], yva, mat[[idx[i] for i, *_ in te]], labels, seed, (0.01, 0.1, 1.0, 10.0), 2000)
                for (q, yt, cl), yp in zip(te, pr):
                    add(name, q, yt, cl, yp)
            ft = lambda g: np.vstack([feats[i] for i, *_ in g])
            pr, _ = fit_predict(ft(tr), ytr, ft(va), yva, ft(te), labels, seed, (0.01, 0.1, 1.0, 10.0), 1000)
            for (q, yt, cl), yp in zip(te, pr):
                add("AAC+DPC", q, yt, cl, yp)
            for q, yt, cl in te:
                cand = [h for h in mm.get(q, []) if h[0] in trm]
                add("MMseqs2_1NN", q, yt, cl, trm[max(cand, key=lambda h: h[2])[0]] if cand else "__ABSTAIN__")
                add("HMMER3_train_only", q, yt, cl, hm[(lvl, seed)].get(q, "__ABSTAIN__"))
        rng = np.random.default_rng(42)
        for model in ("ESM2_650M_LogReg", "ESM2_35M_LogReg", "MMseqs2_1NN", "HMMER3_train_only", "AAC+DPC"):
            rs = [r for r in oof if r["model"] == model]
            by = defaultdict(list)
            for r in rs:
                by[r["cluster_id"]].append((r["y_true"], r["y_pred"]))
            cl = sorted(by)
            boots = []
            for _ in range(2000):
                a, b = zip(*[p for c in rng.choice(cl, size=len(cl), replace=True) for p in by[str(c)]])
                boots.append(float(f1_score(list(a), list(b), labels=level_labels[lvl], average="macro", zero_division=0)))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            cov = np.mean([r["y_pred"] != "__ABSTAIN__" for r in rs])
            arm_rows.append({"level": lvl, "n_classes": len(level_labels[lvl]), "model": model, "n_oof": len(rs), "n_clusters": len(cl), "coverage": round(float(cov), 4),
                             "macro_f1": round(float(f1_score([r["y_true"] for r in rs], [r["y_pred"] for r in rs], labels=level_labels[lvl], average="macro", zero_division=0)), 4),
                             "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)})
        for other in ("MMseqs2_1NN", "HMMER3_train_only", "AAC+DPC", "ESM2_35M_LogReg"):
            res = r1._paired_cluster_bootstrap([r for r in oof if r["model"] == "ESM2_650M_LogReg"], [r for r in oof if r["model"] == other], level_labels[lvl])
            ver_rows.append({"level": lvl, "comparison": f"ESM2_650M vs {other}", **res})
    for h, v in zip(r1._holm_adjust([v["raw_p"] for v in ver_rows]), ver_rows):
        v["holm_p"] = round(float(h), 6)
    for name, rows_ in (("s3_hierarchy_all_arms.csv", arm_rows), ("s3_hierarchy_bootstrap_verdicts.csv", ver_rows)):
        with (OUT_T / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
            w.writeheader()
            w.writerows(rows_)

    # ---------------- Part B: P3 atlas, identity-stratified
    atlas_items = s2_08_items = r1._read_fasta(ROOT / "prior_curation/sequences/blinded_ref_atlas_v1.fasta")
    atlas_ids = list(atlas_items.keys())
    atlas_emb = np.load(R1 / "data/embeddings/atlas_atlas_720_esm650.npz")["embeddings"]
    atlas_group = {r["seq_id"]: r["atlas_fold_family"] for r in csv.DictReader((P7 / "outputs/tables/atlas_atlas_external_validation.csv").open(encoding="utf-8"))}
    best_id: dict[str, float] = {}
    for line in (R2 / "data/atlas_overlap/atlas_vs_own.tsv").read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        pid = float(p[2])
        pid = pid * 100 if pid <= 1 else pid
        if float(p[4]) >= 0.8 and float(p[5]) >= 0.5:
            best_id[p[0]] = max(best_id.get(p[0], 0.0), pid)

    maps = json.loads((OUT_M / "s3_hierarchy_label_maps.json").read_text(encoding="utf-8"))
    # cluster ids from any family-level split file (same clusters for all levels)
    clus = {r["id"]: r["cluster_id"] for r in csv.DictReader((SPL / "hier_lectin_family_seed42.csv").open(encoding="utf-8"))}
    cl_list = sorted(set(clus.values()))
    ids_all = list(full_ids)
    X_all = e650
    atlas_rows: list[dict[str, Any]] = []
    thr_meta = {}
    for lvl in LEVELS:
        named = maps[lvl]["named"]
        y_all = np.array([master[i][lvl] if master[i][lvl] in named else f"Other_{lvl.split('_')[1]}" for i in ids_all])
        # grouped 5-fold CV over clusters for OOF max-prob and Mahalanobis (thresholds that retain 90% in-distribution)
        rng = np.random.default_rng(7)
        perm = list(rng.permutation(cl_list))
        folds = {c: k % 5 for k, c in enumerate(perm)}
        fold_of = np.array([folds[clus[i]] for i in ids_all])
        oof_p, oof_d = np.zeros(len(ids_all)), np.zeros(len(ids_all))
        for k in range(5):
            tr_m, te_m = fold_of != k, fold_of == k
            sc = StandardScaler().fit(X_all[tr_m])
            Xtr, Xte = sc.transform(X_all[tr_m]), sc.transform(X_all[te_m])
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=k).fit(Xtr, y_all[tr_m])
            oof_p[te_m] = clf.predict_proba(Xte).max(1)
            labs = [l for l in clf.classes_ if not l.startswith("Other_")]
            inv = np.linalg.inv(np.cov(Xtr, rowvar=False) + np.eye(Xtr.shape[1]) * 0.1)
            d = []
            for l in labs:
                diff = Xte - Xtr[y_all[tr_m] == l].mean(0)
                d.append(np.sqrt(np.maximum(0, np.sum((diff @ inv) * diff, 1))))
            oof_d[te_m] = np.min(np.vstack(d), 0)
        p_thr, d_thr = float(np.quantile(oof_p, 0.10)), float(np.quantile(oof_d, 0.90))
        thr_meta[lvl] = {"prob_threshold": round(p_thr, 4), "mahalanobis_threshold": round(d_thr, 3)}
        sc = StandardScaler().fit(X_all)
        Xs = sc.transform(X_all)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=0).fit(Xs, y_all)
        labs = [l for l in clf.classes_ if not l.startswith("Other_")]
        inv = np.linalg.inv(np.cov(Xs, rowvar=False) + np.eye(Xs.shape[1]) * 0.1)
        P = sc.transform(atlas_emb)
        pr = clf.predict_proba(P)
        pred, mp = clf.classes_[pr.argmax(1)], pr.max(1)
        dd = np.min(np.vstack([np.sqrt(np.maximum(0, np.sum(((P - Xs[y_all == l].mean(0)) @ inv) * (P - Xs[y_all == l].mean(0)), 1))) for l in labs]), 0)
        for sid, yp, p_, d_ in zip(atlas_ids, pred, mp, dd):
            g = atlas_group.get(sid, "unknown")
            truth = P3_MAP.get(g, {}).get(lvl, "(unscored other)")
            abst = (p_ < p_thr) or (d_ > d_thr)
            out = "abstained" if abst else ("assigned_Other" if str(yp).startswith("Other_") else ("correct" if yp == truth else "wrong_label"))
            atlas_rows.append({"level": lvl, "atlas_group": g, "identity_bin": bin_id(best_id.get(sid, 0.0)), "outcome": out})

    cnt = Counter((r["level"], r["atlas_group"], r["identity_bin"], r["outcome"]) for r in atlas_rows)
    out_rows = [{"level": k[0], "atlas_group": k[1], "identity_to_benchmark": k[2], "outcome": k[3], "count": v} for k, v in sorted(cnt.items())]
    with (OUT_T / "s3_atlas_identity_stratified_outcomes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    summ = {}
    for lvl in LEVELS:
        summ[lvl] = {}
        for b in ("<30%", "30-90%", ">=90%"):
            rs = [r for r in atlas_rows if r["level"] == lvl and r["identity_bin"] == b and r["atlas_group"] in P3_MAP]
            n = len(rs)
            c = Counter(r["outcome"] for r in rs)
            summ[lvl][b] = {"n_scored": n, **{k: c.get(k, 0) for k in ("correct", "wrong_label", "assigned_Other", "abstained")},
                            "accuracy_among_covered": round(c.get("correct", 0) / max(1, n - c.get("abstained", 0)), 4),
                            "coverage": round((n - c.get("abstained", 0)) / max(1, n), 4)}
    n_id = Counter(bin_id(best_id.get(s, 0.0)) for s in atlas_ids)
    (OUT_M / "s3_atlas_integration_summary.json").write_text(json.dumps({"thresholds": thr_meta, "atlas_identity_bin_counts": dict(n_id), "summary": summ}, indent=2) + "\n", encoding="utf-8")
    for r in arm_rows:
        print(r)
    for r in ver_rows:
        print(r)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

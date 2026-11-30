"""evaluate all arms on the repaired domain splits; paired cluster bootstrap; identity strata; coverage matching.

Arms: ESM-2 650M / 35M LogReg (frozen), MMseqs2 1-NN, AAC+DPC LogReg, train-only HMMER3 (from s3_03a).
Reporting rule (fixed): every arm, both abstention treatments, all strata.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import defaultdict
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
SPLITS = R2 / "data" / "frozen_splits"
OUT_T = R2 / "outputs" / "tables"
OUT_M = R2 / "outputs" / "metrics"
EMB = P7 / "data" / "processed" / "embeddings"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]

spec = importlib.util.spec_from_file_location("s2_03", R1 / "src" / "s2_03_cluster_bootstrap_stats.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)


def mf1(yt: list[str], yp: list[str]) -> float:
    return float(f1_score(yt, yp, labels=FAMS, average="macro", zero_division=0))


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_M.mkdir(parents=True, exist_ok=True)
    ids = json.loads((EMB / "domain_ids.json").read_text(encoding="utf-8"))
    emb = {
        "ESM2_650M_LogReg": dict(zip(ids, load_file(str(EMB / "esm2_650m_domain.safetensors"))["embeddings"].numpy())),
        "ESM2_35M_LogReg": dict(zip(ids, load_file(str(EMB / "esm2_35m_domain.safetensors"))["embeddings"].numpy())),
    }
    seqs = r1._read_fasta(P7 / "data" / "processed" / "lectin_domain_dedup.fasta")
    feats = {k: r1._featurize_aac_dpc(v) for k, v in seqs.items()}
    mm = r1._load_mmseqs_hits(P7 / "data" / "interim" / "mmseqs_allvsall_domain.tsv")
    hm = defaultdict(dict)
    for r in json.loads((R2 / "data" / "hmmer_domain_preds.json").read_text(encoding="utf-8")):
        hm[(r["rule"], int(r["seed"]))][r["id"]] = r["y_pred"]
    idn = {}
    for r in csv.DictReader((OUT_T / "s3_domain_nearest_train_identity.csv").open(encoding="utf-8")):
        idn[(r["rule"], int(r["seed"]), r["id"])] = r["identity_bin"]

    oof: list[dict[str, Any]] = []
    for rule in ("domainJ", "domainP"):
        for seed in SEEDS:
            rows = list(csv.DictReader((SPLITS / f"{rule}_seed{seed}.csv").open(encoding="utf-8")))
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"], r["cluster_id"]) for r in rows if r["split"] == "test"]
            if not te or not va:
                continue
            trm = dict(tr)

            def add(model: str, qid: str, yt: str, cl: str, yp: str, mp: float) -> None:
                oof.append({"rule": rule, "model": model, "seed": seed, "id": qid, "cluster_id": cl, "y_true": yt, "y_pred": yp,
                            "max_prob": round(float(mp), 6), "identity_bin": idn.get((rule, seed, qid), "NA")})

            for name, d in emb.items():
                Xtr, Xva, Xte = (np.vstack([d[i] for i, *_ in grp]) for grp in (tr, va, te))
                sc = StandardScaler().fit(Xtr)
                best, bf = None, -1.0
                for c in (0.01, 0.1, 1.0, 10.0):
                    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(Xtr), [y for _, y in tr])
                    f = mf1([y for _, y in va], list(clf.predict(sc.transform(Xva))))
                    if f > bf:
                        bf, best = f, clf
                pr = best.predict_proba(sc.transform(Xte))
                pd_ = best.classes_[pr.argmax(1)]
                for (qid, yt, cl), yp, p in zip(te, pd_, pr.max(1)):
                    add(name, qid, yt, cl, str(yp), p)

            Xtr = np.vstack([feats[i] for i, _ in tr])
            Xva = np.vstack([feats[i] for i, _ in va])
            Xte = np.vstack([feats[i] for i, *_ in te])
            sc = StandardScaler().fit(Xtr)
            best, bf = None, -1.0
            for c in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=seed).fit(sc.transform(Xtr), [y for _, y in tr])
                f = mf1([y for _, y in va], list(clf.predict(sc.transform(Xva))))
                if f > bf:
                    bf, best = f, clf
            pr = best.predict_proba(sc.transform(Xte))
            for (qid, yt, cl), yp, p in zip(te, best.classes_[pr.argmax(1)], pr.max(1)):
                add("AAC+DPC", qid, yt, cl, str(yp), p)

            for qid, yt, cl in te:
                cand = [h for h in mm.get(qid, []) if h[0] in trm]
                yp = trm[max(cand, key=lambda h: h[2])[0]] if cand else "__ABSTAIN__"
                add("MMseqs2_1NN", qid, yt, cl, yp, 0.0 if yp == "__ABSTAIN__" else 1.0)
                yh = hm[(rule, seed)].get(qid, "__ABSTAIN__")
                add("HMMER3_train_only", qid, yt, cl, yh, 0.0 if yh == "__ABSTAIN__" else 1.0)

    with (OUT_T / "s3_domain_oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oof[0].keys()))
        w.writeheader()
        w.writerows(oof)

    def get(rule: str, model: str, bin_: str | None = None) -> list[dict[str, Any]]:
        return [r for r in oof if r["rule"] == rule and r["model"] == model and (bin_ is None or r["identity_bin"] == bin_)]

    # ---- per-arm summary with cluster bootstrap CI and both abstention treatments
    rng = np.random.default_rng(42)
    summ = []
    for rule in ("domainJ", "domainP"):
        for model in ("ESM2_650M_LogReg", "ESM2_35M_LogReg", "HMMER3_train_only", "MMseqs2_1NN", "AAC+DPC"):
            rs = get(rule, model)
            yt = [r["y_true"] for r in rs]
            yp = [r["y_pred"] for r in rs]
            cov_idx = [i for i, r in enumerate(rs) if r["y_pred"] != "__ABSTAIN__"]
            f_err = mf1(yt, yp)
            f_cov = mf1([yt[i] for i in cov_idx], [yp[i] for i in cov_idx]) if cov_idx else 0.0
            by: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for r in rs:
                by[r["cluster_id"]].append((r["y_true"], r["y_pred"]))
            cl = sorted(by)
            boots = []
            for _ in range(2000):
                samp = rng.choice(cl, size=len(cl), replace=True)
                a, b = zip(*[p for c in samp for p in by[str(c)]])
                boots.append(mf1(list(a), list(b)))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            summ.append({"rule": rule, "model": model, "n_oof": len(rs), "n_clusters": len(cl), "coverage": round(len(cov_idx) / len(rs), 4),
                         "macro_f1_abstain_as_error": round(f_err, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4),
                         "macro_f1_covered_only": round(f_cov, 4)})
    with (OUT_T / "s3_domain_arm_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)

    # ---- paired cluster bootstrap comparisons (verdicts)
    comps = []
    for rule in ("domainJ", "domainP"):
        for other in ("HMMER3_train_only", "MMseqs2_1NN", "AAC+DPC", "ESM2_35M_LogReg"):
            a, b = get(rule, "ESM2_650M_LogReg"), get(rule, other)
            res = r1._paired_cluster_bootstrap(a, b, FAMS)
            comps.append({"rule": rule, "stratum": "all", "comparison": f"ESM2_650M vs {other}", **res})
        for bin_ in ("0-30%", "30-40%", "40-50%", "50-70%", "70-100%"):
            a, b = get(rule, "ESM2_650M_LogReg", bin_), get(rule, "HMMER3_train_only", bin_)
            if len({r["y_true"] for r in a}) >= 2 and len(a) >= 20:
                res = r1._paired_cluster_bootstrap(a, b, FAMS)
                comps.append({"rule": rule, "stratum": f"identity {bin_}", "comparison": "ESM2_650M vs HMMER3_train_only", **res})
    raw = [c["raw_p"] for c in comps]
    for c, h in zip(comps, r1._holm_adjust(raw)):
        c["holm_p"] = round(float(h), 6)
    with (OUT_T / "s3_domain_bootstrap_verdicts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comps[0].keys()))
        w.writeheader()
        w.writerows(comps)

    # ---- identity-stratified Macro-F1 per arm (identity curve)
    strata = []
    for rule in ("domainJ", "domainP"):
        for model in ("ESM2_650M_LogReg", "HMMER3_train_only", "MMseqs2_1NN", "AAC+DPC"):
            for bin_ in ("0-30%", "30-40%", "40-50%", "50-70%", "70-100%"):
                rs = get(rule, model, bin_)
                if len(rs) < 10:
                    continue
                yt = [r["y_true"] for r in rs]
                yp = [r["y_pred"] for r in rs]
                cov = sum(1 for r in rs if r["y_pred"] != "__ABSTAIN__") / len(rs)
                acc = float(np.mean([a == b for a, b in zip(yt, yp)]))
                strata.append({"rule": rule, "model": model, "identity_bin": bin_, "n": len(rs), "coverage": round(cov, 4),
                               "accuracy_abstain_as_error": round(acc, 4)})  # per-bin macro-F1 dropped: it is computed over 4 labels even when a bin lacks classes
    with (OUT_T / "s3_domain_identity_strata.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(strata[0].keys()))
        w.writeheader()
        w.writerows(strata)

    # ---- coverage matching: threshold ESM-2 650M max-prob so its coverage equals each abstaining arm's coverage
    cov_rows = []
    for rule in ("domainJ", "domainP"):
        es = get(rule, "ESM2_650M_LogReg")
        for other in ("HMMER3_train_only", "MMseqs2_1NN"):
            ot = get(rule, other)
            target = sum(1 for r in ot if r["y_pred"] != "__ABSTAIN__") / len(ot)
            thr = float(np.quantile([r["max_prob"] for r in es], 1.0 - target))
            kept = [r for r in es if r["max_prob"] >= thr]
            yt = [r["y_true"] for r in es]
            yp = [r["y_pred"] if r["max_prob"] >= thr else "__ABSTAIN__" for r in es]
            cov_rows.append({"rule": rule, "matched_to": other, "target_coverage": round(target, 4), "esm_coverage": round(len(kept) / len(es), 4),
                             "esm_f1_abstain_as_error": round(mf1(yt, yp), 4),
                             "esm_f1_covered_only": round(mf1([r["y_true"] for r in kept], [r["y_pred"] for r in kept]), 4),
                             "other_f1_abstain_as_error": round(mf1([r["y_true"] for r in ot], [r["y_pred"] for r in ot]), 4),
                             "other_f1_covered_only": round(mf1([r["y_true"] for r in ot if r["y_pred"] != "__ABSTAIN__"], [r["y_pred"] for r in ot if r["y_pred"] != "__ABSTAIN__"]), 4)})
    with (OUT_T / "s3_domain_coverage_matched.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys()))
        w.writeheader()
        w.writerows(cov_rows)
    for t in (summ, comps, strata, cov_rows):
        for r in t:
            print(r)


if __name__ == "__main__":
    main()

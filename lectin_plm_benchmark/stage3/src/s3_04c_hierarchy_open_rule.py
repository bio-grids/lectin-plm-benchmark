"""fairness check: the hierarchy comparison in s3_04b is asymmetric.

HMMER3 maps "no profile hit" to the residual class (Other_*), whereas the ESM-2 probe has no way to say "Other" and MMseqs2 1-NN counted a
no-hit as an abstention error. Here every arm gets an equivalent open-set rule:
  * ESM-2 650M probe: predict Other when the maximum class probability is below a threshold chosen on validation (quantile grid 0 to 0.5);
  * MMseqs2 1-NN: predict Other when there is no hit to a training sequence.
Same splits and seeds as s3_04b; paired cluster bootstrap against HMMER3 and against the plain probe.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2 = P7 / "stage2", P7 / "stage3"
SPL, OUT_T = R2 / "data/frozen_splits", R2 / "outputs/tables"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
LEVELS = ["lectin_fold", "lectin_class", "lectin_family"]
spec = importlib.util.spec_from_file_location("s2_03", R1 / "src" / "s2_03_cluster_bootstrap_stats.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)


def main() -> None:
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text())
    idx = {s: i for i, s in enumerate(ids)}
    E = load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    mm = r1._load_mmseqs_hits(P7 / "data/interim/mmseqs_allvsall_full.tsv")
    hm = defaultdict(dict)
    for r in json.loads((R2 / "data/hmmer_hier_preds.json").read_text()):
        hm[(r["level"], int(r["seed"]))][r["id"]] = r["y_pred"]
    arms: dict[str, list] = defaultdict(list)
    labels_of = {}
    for lvl in LEVELS:
        for seed in SEEDS:
            rows = list(csv.DictReader((SPL / f"hier_{lvl}_seed{seed}.csv").open()))
            labels = sorted({r["label"] for r in rows})
            labels_of[lvl] = labels
            other = [l for l in labels if l.startswith("Other_")][0]
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"] or tr[: min(20, len(tr))]
            te = [(r["id"], r["label"], r["cluster_id"]) for r in rows if r["split"] == "test"]
            trm = dict(tr)
            X = lambda g: E[[idx[i] for i, *_ in g]]
            sc = StandardScaler().fit(X(tr))
            best, bf = None, -1.0
            for c in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(X(tr)), [y for _, y in tr])
                f = float(f1_score([y for _, y in va], clf.predict(sc.transform(X(va))), labels=labels, average="macro", zero_division=0))
                if f > bf:
                    bf, best = f, clf
            pv = best.predict_proba(sc.transform(X(va)))
            pred_v, mp_v = best.classes_[pv.argmax(1)], pv.max(1)
            bt, btf = 0.0, -1.0
            for q in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
                t = float(np.quantile(mp_v, q)) if q > 0 else 0.0
                yp = [other if m < t else p for p, m in zip(pred_v, mp_v)]
                f = float(f1_score([y for _, y in va], yp, labels=labels, average="macro", zero_division=0))
                if f > btf:
                    btf, bt = f, t
            pt = best.predict_proba(sc.transform(X(te)))
            for (q, y, c), p, m in zip(te, best.classes_[pt.argmax(1)], pt.max(1)):
                base = {"level": lvl, "seed": seed, "id": q, "cluster_id": c, "y_true": y}
                arms["ESM2_650M_plain"].append({**base, "y_pred": str(p)})
                arms["ESM2_650M_open"].append({**base, "y_pred": other if m < bt else str(p)})
                cand = [h for h in mm.get(q, []) if h[0] in trm]
                arms["MMseqs2_1NN_open"].append({**base, "y_pred": trm[max(cand, key=lambda h: h[2])[0]] if cand else other})
                arms["HMMER3_open"].append({**base, "y_pred": hm[(lvl, seed)].get(q, other)})
    out, ver = [], []
    rng = np.random.default_rng(42)
    for lvl in LEVELS:
        labs = labels_of[lvl]
        for m, recs in arms.items():
            rs = [r for r in recs if r["level"] == lvl]
            by = defaultdict(list)
            for r in rs:
                by[r["cluster_id"]].append((r["y_true"], r["y_pred"]))
            cl = sorted(by)
            boots = []
            for _ in range(1000):
                a, b = zip(*[p for c in rng.choice(cl, size=len(cl), replace=True) for p in by[str(c)]])
                boots.append(float(f1_score(list(a), list(b), labels=labs, average="macro", zero_division=0)))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out.append({"level": lvl, "arm": m, "n_oof": len(rs), "macro_f1": round(float(f1_score([r["y_true"] for r in rs], [r["y_pred"] for r in rs], labels=labs, average="macro", zero_division=0)), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)})
        for other in ("HMMER3_open", "MMseqs2_1NN_open", "ESM2_650M_plain"):
            a = [r for r in arms["ESM2_650M_open"] if r["level"] == lvl]
            b = [r for r in arms[other] if r["level"] == lvl]
            ver.append({"level": lvl, "comparison": f"ESM2_650M_open vs {other}", **r1._paired_cluster_bootstrap(a, b, labs, n_boot=1000)})
    for h, v in zip(r1._holm_adjust([v["raw_p"] for v in ver]), ver):
        v["holm_p"] = round(float(h), 6)
    for name, rows_ in (("s3_hierarchy_open_rule_arms.csv", out), ("s3_hierarchy_open_rule_verdicts.csv", ver)):
        with (OUT_T / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
            w.writeheader()
            w.writerows(rows_)
    for r in out + ver:
        print(r)


if __name__ == "__main__":
    main()

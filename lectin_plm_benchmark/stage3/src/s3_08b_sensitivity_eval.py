"""headline full-length comparison at 40% and 50% single-linkage identity (ESM-2 650M vs HMMER3 / MMseqs2 1-NN / AAC+DPC)."""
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
OUT_T = R2 / "outputs" / "tables"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
spec = importlib.util.spec_from_file_location("s2_03", R1 / "src" / "s2_03_cluster_bootstrap_stats.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)


def main() -> None:
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text())
    idx = {s: i for i, s in enumerate(ids)}
    E = {"ESM2_650M_LogReg": load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy(),
         "ESM2_35M_LogReg": load_file(str(P7 / "data/processed/embeddings/esm2_35m_full_layers.safetensors"))["layer_12"].numpy()}
    seqs = r1._read_fasta(P7 / "data/processed/lectin_full_dedup.fasta")
    feats = {k: r1._featurize_aac_dpc(v) for k, v in seqs.items()}
    mm = r1._load_mmseqs_hits(P7 / "data/interim/mmseqs_allvsall_full.tsv")
    hm = defaultdict(dict)
    for r in json.loads((R2 / "data/hmmer_sens_preds.json").read_text()):
        hm[(r["thr"], int(r["seed"]))][r["id"]] = r["y_pred"]
    oof = []
    for thr in (40, 50):
        for seed in SEEDS:
            p = R2 / "data/frozen_splits" / f"sens{thr}_seed{seed}.csv"
            rows = list(csv.DictReader(p.open()))
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"], r["cluster_id"]) for r in rows if r["split"] == "test"]
            if not va or not te:
                continue
            trm = dict(tr)

            def add(m, q, y, c, yp):
                oof.append({"regime": f"sens{thr}", "model": m, "seed": seed, "id": q, "cluster_id": c, "y_true": y, "y_pred": str(yp)})

            def fit(X, grp_tr, grp_va, grp_te, c_grid):
                sc = StandardScaler().fit(X(grp_tr))
                best, bf = None, -1.0
                for c in c_grid:
                    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(X(grp_tr)), [y for _, y in grp_tr])
                    f = float(f1_score([y for _, y in grp_va], clf.predict(sc.transform(X(grp_va))), labels=FAMS, average="macro", zero_division=0))
                    if f > bf:
                        bf, best = f, clf
                return best.predict(sc.transform(X(grp_te)))

            for m, mat in E.items():
                for (q, y, c), yp in zip(te, fit(lambda g, mat=mat: mat[[idx[i] for i, *_ in g]], tr, va, te, (0.01, 0.1, 1.0, 10.0))):
                    add(m, q, y, c, yp)
            for (q, y, c), yp in zip(te, fit(lambda g: np.vstack([feats[i] for i, *_ in g]), tr, va, te, (0.01, 0.1, 1.0, 10.0))):
                add("AAC+DPC", q, y, c, yp)
            for q, y, c in te:
                cand = [h for h in mm.get(q, []) if h[0] in trm]
                add("MMseqs2_1NN", q, y, c, trm[max(cand, key=lambda h: h[2])[0]] if cand else "__ABSTAIN__")
                add("HMMER3_train_only", q, y, c, hm[(thr, seed)].get(q, "__ABSTAIN__"))
    with (OUT_T / "s3_sensitivity_oof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oof[0].keys()))
        w.writeheader()
        w.writerows(oof)
    out = []
    for reg in ("sens40", "sens50"):
        a = [r for r in oof if r["regime"] == reg and r["model"] == "ESM2_650M_LogReg"]
        for m in ("HMMER3_train_only", "MMseqs2_1NN", "AAC+DPC", "ESM2_35M_LogReg"):
            b = [r for r in oof if r["regime"] == reg and r["model"] == m]
            res = r1._paired_cluster_bootstrap(a, b, FAMS)
            cov = float(np.mean([r["y_pred"] != "__ABSTAIN__" for r in b]))
            out.append({"regime": reg, "comparison": f"ESM2_650M vs {m}", "other_coverage": round(cov, 4), **res})
    for h, r in zip(r1._holm_adjust([o["raw_p"] for o in out]), out):
        r["holm_p"] = round(float(h), 6)
    with (OUT_T / "s3_sensitivity_verdicts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()

"""E1 shuffle controls: accuracy on the 46 L-type receptor kinases with the kinase region (d) or lectin region (e) shuffled."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R3 = P7 / "stage4"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
SLUG = {"gna_like": FAMS[0], "hevein": FAMS[1], "jacalin": FAMS[2], "legume_l": FAMS[3]}
LEG, GNA = FAMS[3], FAMS[0]


def wilson(k, n):
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0, c - h), 3), round(min(1, c + h), 3)


def main() -> None:
    seqs = {}
    cur = ""
    for l in (R3 / "data/variants_shuffle.fasta").read_text().splitlines():
        if l.startswith(">"):
            cur = l[1:].split()[0]
            seqs[cur] = ""
        else:
            seqs[cur] += l.strip()
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text())
    idx = {s: i for i, s in enumerate(ids)}
    E = load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    esm = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", dtype=torch.float16).to(dev).eval()
    emb = {}
    for k, s in seqs.items():
        with torch.no_grad():
            emb[k] = esm(**tok(s[:1022], return_tensors="pt").to(dev)).last_hidden_state[0].float().mean(0).cpu().numpy()
    all_preds = json.loads((P7 / "data/interim/t13_33_work/all_preds.json").read_text())
    tuned = {(r["model"], int(r["seed"])): float(r["tuned_param"].split("<=")[1]) for r in all_preds if r["regime"] == "full_30pct"}
    preds = []
    for seed in (42, 45, 51):
        sd = R3 / "data" / f"shuf_s{seed}"
        rows = list(csv.DictReader((P7 / f"data/processed/frozen_splits/full_30pct_seed{seed}.csv").open()))
        tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
        va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
        te = {r["id"]: r["label"] for r in rows if r["split"] == "test"}
        trm = dict(tr)
        sc = StandardScaler().fit(E[[idx[i] for i, _ in tr]])
        best, bf = None, -1.0
        for c in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(E[[idx[i] for i, _ in tr]]), [y for _, y in tr])
            f = float(f1_score([y for _, y in va], clf.predict(sc.transform(E[[idx[i] for i, _ in va]])), labels=FAMS, average="macro", zero_division=0))
            if f > bf:
                bf, best = f, clf
        mm1, mmi, hm = defaultdict(list), defaultdict(list), defaultdict(list)
        for l in (sd / "mm1.tsv").read_text().splitlines():
            p = l.split("\t")
            mm1[p[0]].append((float(p[3]), p[1]))
        for l in (sd / "mmiter.tsv").read_text().splitlines():
            p = l.split("\t")
            mmi[p[0]].append((float(p[3]), float(p[2]), p[1]))
        for l in (sd / "hmm.domtbl").read_text().splitlines():
            if l.startswith("#") or not l.strip():
                continue
            p = l.split()
            hm[p[0]].append((float(p[7]), float(p[6]), p[3]))
        e_h, e_i = tuned.get(("HMMER3_train_only", seed), 1e-3), tuned.get(("MMseqs2_iter3", seed), 1e-3)
        for k in seqs:
            i, v = k.split("|")
            if i not in te:
                continue
            vn = v[0]
            yt = te[i]
            h1 = max(mm1[k], default=None)
            hi = [h for h in mmi[k] if h[1] <= e_i]
            hh = [h for h in hm[k] if h[1] <= e_h and h[2] in SLUG]
            for arm, p in (("ESM2_650M", str(best.predict(sc.transform(emb[k][None, :]))[0])), ("MMseqs2_1NN", trm[h1[1]] if h1 else "__ABSTAIN__"),
                           ("iterative_MMseqs2", trm[max(hi)[2]] if hi else "__ABSTAIN__"), ("HMMER3", SLUG[max(hh)[2]] if hh else "__ABSTAIN__")):
                preds.append({"seed": seed, "id": i, "true": yt, "variant": vn, "shuffle": v, "arm": arm, "pred": p})
    with (R3 / "outputs/tables/s4_shuffle_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
        w.writeheader()
        w.writerows(preds)
    rows_ = []
    for arm in ("ESM2_650M", "MMseqs2_1NN", "HMMER3", "iterative_MMseqs2"):
        for vn in ("d", "e"):
            rs = [p for p in preds if p["arm"] == arm and p["variant"] == vn]
            k = sum(p["pred"] == p["true"] for p in rs)
            lo, hi = wilson(k, len(rs))
            rows_.append({"arm": arm, "variant": vn, "n": len(rs), "n_sequences": len({p['id'] for p in rs}), "n_clusters": 1, "accuracy": round(k / len(rs), 3), "wilson_lo": lo, "wilson_hi": hi,
                          "abstain": sum(p["pred"] == "__ABSTAIN__" for p in rs)})
    with (R3 / "outputs/tables/s4_shuffle_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
        w.writeheader()
        w.writerows(rows_)
    A = {(r["arm"], r["variant"]): r for r in rows_}
    core = ("ESM2_650M", "MMseqs2_1NN", "HMMER3")
    out = {"d_ge_0.80": all(A[(m, "d")]["accuracy"] >= 0.80 for m in core), "e_le_0.50": all(A[(m, "e")]["accuracy"] <= 0.50 for m in core), "rows": rows_}
    (R3 / "outputs/metrics/s4_shuffle_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in rows_:
        print(r)
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()

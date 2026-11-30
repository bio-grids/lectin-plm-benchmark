"""E2: ESM-2 650M probe, MMseqs2 1-NN and HMMER3 trained on ALL benchmark sequences, applied to cluster
representatives of unreviewed receptor kinases (Pfam-defined labels, evidence tier 'predicted'), from the full-length sequence and from the
lectin-region crop. Each representative is one 30%-identity cluster, so counts are counts of independent clusters.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R3 = P7 / "stage4"
D = R3 / "data" / "e2"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
SLUG = {"gna_like": FAMS[0], "hevein": FAMS[1], "jacalin": FAMS[2], "legume_l": FAMS[3]}
FAM = {"L-type": FAMS[3], "G-type": FAMS[0]}


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0, c - h), 3), round(min(1, c + h), 3)


def main() -> None:
    seqs, cur = {}, ""
    for l in (D / "inputs.fasta").read_text().splitlines():
        if l.startswith(">"):
            cur = l[1:].split()[0]
            seqs[cur] = ""
        else:
            seqs[cur] += l.strip()
    reps = {r["id"]: r for r in csv.DictReader((R3 / "outputs/tables/s4_e2_representatives.csv").open())}
    labels = json.loads((D / "ref_labels.json").read_text())
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text())
    idx = {s: i for i, s in enumerate(ids)}
    E = load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    train_ids = [i for i in ids if i in labels]
    sc = StandardScaler().fit(E[[idx[i] for i in train_ids]])
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=0).fit(sc.transform(E[[idx[i] for i in train_ids]]), [labels[i] for i in train_ids])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    esm = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", dtype=torch.float16).to(dev).eval()
    emb = {}
    for k, s in seqs.items():
        if len(s) <= 1022:
            with torch.no_grad():
                emb[k] = esm(**tok(s, return_tensors="pt").to(dev)).last_hidden_state[0].float().mean(0).cpu().numpy()
    mm = defaultdict(list)
    for l in (D / "mm1.tsv").read_text().splitlines():
        p = l.split("\t")
        mm[p[0]].append((float(p[3]), p[1]))
    hm = defaultdict(list)
    for l in (D / "hmm.domtbl").read_text().splitlines():
        if not l.startswith("#") and l.strip():
            p = l.split()
            hm[p[0]].append((float(p[7]), float(p[6]), p[3]))
    rows = []
    for k in seqs:
        base, kind = k.rsplit("|", 1)
        t = base.split("|")[0]
        if k not in emb:
            continue
        pe = str(clf.predict(sc.transform(emb[k][None, :]))[0])
        h1 = max(mm[k], default=None)
        pm = labels[h1[1]] if h1 else "__ABSTAIN__"
        hh = [h for h in hm[k] if h[2] in SLUG and h[1] <= 10.0]
        ph = SLUG[max(hh)[2]] if hh else "__ABSTAIN__"
        for arm, p in (("ESM2_650M", pe), ("MMseqs2_1NN", pm), ("HMMER3", ph)):
            rows.append({"id": base, "type": t, "truth": FAM[t], "input": kind, "arm": arm, "pred": p, "identity_to_benchmark": reps[base]["identity_to_benchmark"]})
    with (R3 / "outputs/tables/s4_e2_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out = []
    for t in ("L-type", "G-type"):
        for stratum, lo_, hi_ in (("all", 0, 100), ("<30%", 0, 30), ("30-90%", 30, 90)):
            for arm in ("ESM2_650M", "MMseqs2_1NN", "HMMER3"):
                row = {"type": t, "identity_stratum": stratum, "arm": arm}
                for kind in ("full", "region"):
                    rs = [r for r in rows if r["type"] == t and r["arm"] == arm and r["input"] == kind and lo_ <= float(r["identity_to_benchmark"]) < hi_ + (1 if hi_ == 100 else 0)]
                    k = sum(r["pred"] == r["truth"] for r in rs)
                    lo, hi = wilson(k, len(rs))
                    row.update({f"n_{kind}": len(rs), f"acc_{kind}": round(k / len(rs), 3) if rs else "", f"{kind}_lo": lo, f"{kind}_hi": hi,
                                f"{kind}_abstain": sum(r["pred"] == "__ABSTAIN__" for r in rs)})
                if row["n_full"]:
                    row["diff_region_minus_full"] = round(row["acc_region"] - row["acc_full"], 3)
                out.append(row)
    with (R3 / "outputs/tables/s4_e2_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    S = {(r["type"], r["identity_stratum"], r["arm"]): r for r in out}
    chk = {"L_type_region_minus_full_ge_0.10_for_at_least_one_arm": any(S[("L-type", "all", a)].get("diff_region_minus_full", -9) >= 0.10 for a in ("ESM2_650M", "MMseqs2_1NN", "HMMER3")),
           "ESM_region_acc_ge_0.80_L": S[("L-type", "all", "ESM2_650M")]["acc_region"] >= 0.80, "ESM_region_acc_ge_0.80_G": S[("G-type", "all", "ESM2_650M")]["acc_region"] >= 0.80,
           "n_representatives": Counter(r["type"] for r in rows if r["arm"] == "ESM2_650M" and r["input"] == "full")}
    (R3 / "outputs/metrics/s4_e2_summary.json").write_text(json.dumps({"checks": {k: (v if not isinstance(v, Counter) else dict(v)) for k, v in chk.items()}}, indent=2, default=str) + "\n")
    for r in out:
        print(r)
    print(chk)


if __name__ == "__main__":
    main()

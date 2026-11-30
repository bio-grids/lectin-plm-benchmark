"""Scores the kinase-deleted external panel (inputs of s6_05a) under the four training compositions of the clade ablation, with the same probe, nearest-neighbour and profile rules as the full-length and lectin-region
scoring. Run in the ESM container (GPU) from the project root."""
from __future__ import annotations
import csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]; P7 = ROOT / "lectin_plm_benchmark"
E2, E3, D, OUT = P7 / "stage4/data/e2", P7 / "stage5/data/e3", P7 / "stage6/data/kdel", P7 / "stage6/outputs"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
SLUG = {"gna_like": FAMS[0], "hevein": FAMS[1], "jacalin": FAMS[2], "legume_l": FAMS[3]}; TRUTH = {"L-type": FAMS[3], "G-type": FAMS[0]}

def wilson(k, n):
    z, p = 1.96, k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0, c - h), 3), round(min(1, c + h), 3)

def fasta(p):
    d, cur = {}, None
    for l in p.read_text().splitlines():
        if l.startswith(">"): cur = l[1:].split()[0]; d[cur] = ""
        elif cur: d[cur] += l.strip()
    return d

def hm_tbl(f):
    h = defaultdict(list)
    for l in f.read_text().splitlines():
        if not l.startswith("#") and l.strip(): p = l.split(); h[p[0]].append((float(p[7]), float(p[6]), p[3]))
    return h

def main():
    seqs = fasta(D / "inputs_kdel.fasta"); labels = json.loads((E2 / "ref_labels.json").read_text()); rk = json.loads((E3 / "rk_ids.json").read_text())
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text()); idx = {s: i for i, s in enumerate(ids)}
    E = load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D"); esm = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", dtype=torch.float16).to("cuda").eval()
    emb = {}
    for k, s in seqs.items():
        if len(s) <= 1022:
            with torch.no_grad(): emb[k] = esm(**tok(s, return_tensors="pt").to("cuda")).last_hidden_state[0].float().mean(0).cpu().numpy()
    cond_remove = {"none": set(rk["L_rk"]) | set(rk["G_rk"]), "G": set(rk["L_rk"]), "L": set(rk["G_rk"]), "both": set()}
    mm = defaultdict(list)
    for l in (D / "mm1_kdel.tsv").read_text().splitlines(): p = l.split("\t"); mm[p[0]].append((float(p[3]), p[1]))
    hmm = {c: hm_tbl(D / f"hmm_{c}_kdel.domtbl") for c in cond_remove}; rows = []
    for c, rem in cond_remove.items():
        tr = [i for i in ids if i in labels and i not in rem]; sc = StandardScaler().fit(E[[idx[i] for i in tr]])
        clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=0).fit(sc.transform(E[[idx[i] for i in tr]]), [labels[i] for i in tr]); allow = set(tr)
        for k in seqs:
            base, kind = k.rsplit("|", 1); t = base.split("|")[0]
            if k not in emb: continue
            pe = str(clf.predict(sc.transform(emb[k][None, :]))[0]); h1 = max(((b, tg) for b, tg in mm[k] if tg in allow), default=None)
            pm = labels[h1[1]] if h1 else "__ABSTAIN__"; hh = [h for h in hmm[c][k] if h[2] in SLUG and h[1] <= 10.0]; ph = SLUG[max(hh)[2]] if hh else "__ABSTAIN__"
            for arm, p in (("ESM2_650M", pe), ("MMseqs2_1NN", pm), ("HMMER3", ph)): rows.append({"train": c, "id": base, "type": t, "input": "kdel", "arm": arm, "pred": p, "truth": TRUTH[t]})
    with (OUT / "tables/s6_kdel_predictions.csv").open("w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = []
    for c in cond_remove:
        for t in ("L-type", "G-type"):
            for arm in ("ESM2_650M", "MMseqs2_1NN", "HMMER3"):
                rs = [r for r in rows if r["train"] == c and r["type"] == t and r["arm"] == arm]; k = sum(r["pred"] == r["truth"] for r in rs); n = len(rs); lo, hi = wilson(k, n)
                summ.append({"train": c, "type": t, "arm": arm, "input": "kdel", "n_clusters": n, "accuracy": round(k / n, 3), "lo": lo, "hi": hi})
    with (OUT / "tables/s6_kdel_summary.csv").open("w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    for r in summ: print(r["train"], r["type"], r["arm"], r["n_clusters"], r["accuracy"])

if __name__ == "__main__": main()

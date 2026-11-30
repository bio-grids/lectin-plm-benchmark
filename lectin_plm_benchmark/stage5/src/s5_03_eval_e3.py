"""E3 () container step: clade ablation on independent receptor-kinase clusters + dosage curve. Run with stage3/run.sh (ESM image, GPU)."""
from __future__ import annotations
import csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
E2, D, OUT = P7 / "stage4/data/e2", P7 / "stage5/data/e3", P7 / "stage5/outputs"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
SLUG = {"gna_like": FAMS[0], "hevein": FAMS[1], "jacalin": FAMS[2], "legume_l": FAMS[3]}
TRUTH = {"L-type": FAMS[3], "G-type": FAMS[0]}

def wilson(k, n):
    if n == 0: return (float("nan"),) * 2
    z, p = 1.96, k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0, c - h), 3), round(min(1, c + h), 3)

def fasta(p):
    d, cur = {}, None
    for l in p.read_text().splitlines():
        if l.startswith(">"): cur = l[1:].split()[0]; d[cur] = ""
        elif cur: d[cur] += l.strip()
    return d

def main():
    seqs = fasta(E2 / "inputs.fasta")
    labels = json.loads((E2 / "ref_labels.json").read_text()); rk = json.loads((D / "rk_ids.json").read_text())
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text()); idx = {s: i for i, s in enumerate(ids)}
    E = load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    esm = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", dtype=torch.float16).to(dev).eval()
    cache = D / "rep_embeddings.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); emb = {k: v for k, v in zip(z["keys"], z["vals"])}
    else:
        emb = {}
        for k, s in seqs.items():
            if len(s) <= 1022:
                with torch.no_grad(): emb[k] = esm(**tok(s, return_tensors="pt").to(dev)).last_hidden_state[0].float().mean(0).cpu().numpy()
        np.savez(cache, keys=np.array(list(emb)), vals=np.stack(list(emb.values())))
    cond_remove = {"none": set(rk["L_rk"]) | set(rk["G_rk"]), "G": set(rk["L_rk"]), "L": set(rk["G_rk"]), "both": set()}
    # search tables
    mm = defaultdict(list)
    for l in (E2 / "mm1.tsv").read_text().splitlines():
        p = l.split("\t"); mm[p[0]].append((float(p[3]), p[1]))
    def hm_tbl(f):
        h = defaultdict(list)
        for l in f.read_text().splitlines():
            if not l.startswith("#") and l.strip():
                p = l.split(); h[p[0]].append((float(p[7]), float(p[6]), p[3]))
        return h
    hmm = {"none": hm_tbl(D / "hmm_none.domtbl"), "G": hm_tbl(D / "hmm_G.domtbl"), "L": hm_tbl(D / "hmm_L.domtbl"), "both": hm_tbl(E2 / "hmm.domtbl")}
    rows = []
    for c, rem in cond_remove.items():
        tr = [i for i in ids if i in labels and i not in rem]
        sc = StandardScaler().fit(E[[idx[i] for i in tr]])
        clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=0).fit(sc.transform(E[[idx[i] for i in tr]]), [labels[i] for i in tr])
        allow = set(tr)
        for k in seqs:
            base, kind = k.rsplit("|", 1); t = base.split("|")[0]
            if k not in emb: continue
            pe = str(clf.predict(sc.transform(emb[k][None, :]))[0])
            h1 = max(((b, tg) for b, tg in mm[k] if tg in allow), default=None)
            pm = labels[h1[1]] if h1 else "__ABSTAIN__"
            hh = [h for h in hmm[c][k] if h[2] in SLUG and h[1] <= 10.0]
            ph = SLUG[max(hh)[2]] if hh else "__ABSTAIN__"
            for arm, p in (("ESM2_650M", pe), ("MMseqs2_1NN", pm), ("HMMER3", ph)):
                rows.append({"train": c, "id": base, "type": t, "input": kind, "arm": arm, "pred": p, "truth": TRUTH[t]})
    with (OUT / "tables/s5_e3_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = []
    for c in cond_remove:
        for t in ("L-type", "G-type"):
            for arm in ("ESM2_650M", "MMseqs2_1NN", "HMMER3"):
                for kind in ("full", "region"):
                    rs = [r for r in rows if r["train"] == c and r["type"] == t and r["arm"] == arm and r["input"] == kind]
                    k = sum(r["pred"] == r["truth"] for r in rs); n = len(rs); lo, hi = wilson(k, n)
                    other = FAMS[0] if t == "L-type" else FAMS[3]
                    summ.append({"train": c, "type": t, "arm": arm, "input": kind, "n_clusters": n, "accuracy": round(k / n, 3) if n else "", "lo": lo, "hi": hi,
                                 "other_RK_family_calls": round(sum(r["pred"] == other for r in rs) / n, 3) if n else "", "abstain": sum(r["pred"] == "__ABSTAIN__" for r in rs)})
    with (OUT / "tables/s5_e3_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    # dosage: T_G + k L-type RK reps
    rng = np.random.default_rng(20261129)
    Lreps = sorted({k for k in emb if k.startswith("L-type|") and k.endswith("|full")})
    tr = [i for i in ids if i in labels and i not in cond_remove["G"]]
    Xb = E[[idx[i] for i in tr]]; yb = [labels[i] for i in tr]
    Xl = np.stack([emb[k] for k in Lreps])
    rv = defaultdict(dict)
    for l in (D / "reps_vs_reps.tsv").read_text().splitlines():
        p = l.split("\t")
        if p[0] != p[1] and p[0] in set(Lreps) and p[1] in set(Lreps): rv[p[0]][p[1]] = float(p[3])
    allowb = set(tr)
    dose = []
    for kk in (0, 1, 2, 3, 5, 10, 20, 50, 100):
        for d in range(30):
            sel = rng.choice(len(Lreps), size=kk, replace=False) if kk else np.array([], dtype=int)
            test = [i for i in range(len(Lreps)) if i not in set(sel.tolist())]
            X = np.vstack([Xb] + ([Xl[sel]] if kk else [])); y = yb + [FAMS[3]] * kk
            sc = StandardScaler().fit(X)
            clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=0).fit(sc.transform(X), y)
            pe = clf.predict(sc.transform(Xl[test])); acc_e = float(np.mean(pe == FAMS[3]))
            ok = 0
            for ti in test:
                q = Lreps[ti]; cands = [(b, tg) for b, tg in mm[q] if tg in allowb]
                best = max(cands, default=(-1, None))
                for si in sel:
                    b = rv[q].get(Lreps[si], -1)
                    if b > best[0]: best = (b, Lreps[si])
                lab = labels.get(best[1]) if best[1] in labels else (FAMS[3] if best[1] else None)
                ok += lab == FAMS[3]
            dose.append({"k": kk, "draw": d, "n_test": len(test), "acc_ESM2_650M": round(acc_e, 4), "acc_MMseqs2_1NN": round(ok / len(test), 4)})
    with (OUT / "tables/s5_e3_dosage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dose[0])); w.writeheader(); w.writerows(dose)
    for r in summ: print(r)
    agg = defaultdict(list)
    for r in dose: agg[r["k"]].append(r["acc_ESM2_650M"])
    print({k: round(float(np.mean(v)), 3) for k, v in agg.items()})

if __name__ == "__main__":
    main()

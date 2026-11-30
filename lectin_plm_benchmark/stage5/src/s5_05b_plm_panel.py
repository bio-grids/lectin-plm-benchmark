"""extend the PLM panel with Ankh-base (T5 encoder, different pretraining) and ESM-2 3B. Same protocol as s3_06 (ProtT5): frozen mean-pooled
embedding, standardized multinomial LogReg, C tuned on validation, same 10 seeds and splits (full_30pct, domainJ); paired cluster bootstrap against ESM-2 650M.
Usage: run_r4.sh s5_05b_plm_panel.py ankh_base|esm2_3b"""
from __future__ import annotations
import csv, importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"; R1, R2, R4 = P7 / "stage2", P7 / "stage3", P7 / "stage5"
OUT_T, OUT_M, EMB = R4 / "outputs/tables", R4 / "outputs/metrics", R4 / "data/embeddings"
SEEDS = list(range(42, 52))
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
spec = importlib.util.spec_from_file_location("s2_03", R1 / "src/s2_03_cluster_bootstrap_stats.py"); r1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r1)

def load(name, dev):
    path = f"/work/lectin_plm_benchmark/stage5/data/models/{name}"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if name == "ankh_base":
        m = T5EncoderModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32)  # fp16 overflows to NaN for Ankh
    else:
        m = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.float16)
    return tok, m.to(dev).eval()

def embed_one(name, tok, m, s, dev):
    W, STR = (1000, 500) if name == "ankh_base" else (1022, 512)
    wins = [s[a:a + W] for a in range(0, max(1, len(s) - STR), STR)] if len(s) > W else [s]
    vs = []
    for w in wins:
        if name == "ankh_base":
            enc = tok([list(w)], is_split_into_words=True, add_special_tokens=True, return_tensors="pt").to(dev)
            with torch.no_grad(): h = m(**enc).last_hidden_state[0, :-1]
        else:
            enc = tok(w, return_tensors="pt").to(dev)
            with torch.no_grad(): h = m(**enc).last_hidden_state[0, 1:-1]
        vs.append(h.float().mean(0).cpu().numpy())
    return np.mean(vs, 0)

def embed(name, seqs, cache, tok, m, dev):
    if cache.exists():
        z = np.load(cache, allow_pickle=True); return dict(zip(z["ids"].tolist(), z["emb"]))
    out = {}
    for k, i in enumerate(sorted(seqs, key=lambda x: len(seqs[x]))):
        out[i] = embed_one(name, tok, m, seqs[i], dev)
        if k % 100 == 0: print("embed", name, k, len(seqs), flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.array(list(out)), emb=np.vstack(list(out.values()))); return out

def main(name):
    OUT_T.mkdir(parents=True, exist_ok=True); dev = "cuda"
    tok, m = load(name, dev)
    full = r1._read_fasta(P7 / "data/processed/lectin_full_dedup.fasta"); dom = r1._read_fasta(P7 / "data/processed/lectin_domain_dedup.fasta")
    ef = embed(name, full, EMB / f"{name}_full.npz", tok, m, dev); ed = embed(name, dom, EMB / f"{name}_domain.npz", tok, m, dev)
    del m; torch.cuda.empty_cache()
    ref = []
    for r in csv.DictReader((R1 / "outputs/tables/s2_oof_predictions.csv").open(encoding="utf-8")):
        if r["regime"] == "full_30pct" and r["model"] == "esm2_650m_LogReg": ref.append({"regime": "full_30pct", **r})
    for r in csv.DictReader((R2 / "outputs/tables/s3_domain_oof_predictions.csv").open(encoding="utf-8")):
        if r["rule"] == "domainJ" and r["model"] == "ESM2_650M_LogReg": ref.append({"regime": "domainJ", **r})
    oof = []
    for regime, fmt, emb in (("full_30pct", P7 / "data/processed/frozen_splits/full_30pct_seed{s}.csv", ef), ("domainJ", R2 / "data/frozen_splits/domainJ_seed{s}.csv", ed)):
        for seed in SEEDS:
            rows = list(csv.DictReader(open(str(fmt).format(s=seed), encoding="utf-8")))
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]; va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"], r["cluster_id"]) for r in rows if r["split"] == "test"]
            if not va or not te: continue
            X = lambda g: np.vstack([emb[i] for i, *_ in g]); sc = StandardScaler().fit(X(tr)); best, bf = None, -1.0
            for c in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(X(tr)), [y for _, y in tr])
                f = float(f1_score([y for _, y in va], clf.predict(sc.transform(X(va))), labels=FAMS, average="macro", zero_division=0))
                if f > bf: bf, best = f, clf
            for (i, y, cl), p in zip(te, best.predict(sc.transform(X(te)))):
                oof.append({"regime": regime, "model": name, "seed": seed, "id": i, "cluster_id": cl, "y_true": y, "y_pred": str(p)})
    with (OUT_T / f"r4_{name}_oof_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oof[0])); w.writeheader(); w.writerows(oof)
    ver = []
    for regime in ("full_30pct", "domainJ"):
        a = [r for r in ref if r["regime"] == regime]; b = [r for r in oof if r["regime"] == regime]
        fb = float(f1_score([r["y_true"] for r in b], [r["y_pred"] for r in b], labels=FAMS, average="macro", zero_division=0))
        ver.append({"regime": regime, "comparison": f"ESM2_650M vs {name}", "macro_f1_model": round(fb, 4), **r1._paired_cluster_bootstrap(a, b, FAMS)}); print(ver[-1], flush=True)
    with (OUT_T / f"r4_{name}_verdicts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ver[0])); w.writeheader(); w.writerows(ver)

if __name__ == "__main__":
    main(sys.argv[1])

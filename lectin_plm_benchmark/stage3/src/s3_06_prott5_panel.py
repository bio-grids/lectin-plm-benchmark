"""add ProtT5-XL (a different architecture and pretraining corpus from ESM-2) to the panel.

Embeddings: Rostlab/prot_t5_xl_half_uniref50-enc, mean-pooled last hidden state, windows of 1000 aa (stride 500) averaged for longer
sequences. Probe: frozen LogReg with the same C grid as ESM-2. Splits: stage 1 full_30pct (comparable with the stage 2 headline) and the
repaired domainJ. Paired cluster bootstrap against ESM-2 650M on the same OOF rows.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import sentencepiece as spm
from transformers import T5EncoderModel

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
R2 = P7 / "stage3"
OUT_T = R2 / "outputs" / "tables"
OUT_M = R2 / "outputs" / "metrics"
EMB_DIR = R2 / "data" / "embeddings"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
MODEL_ID = "/work/lectin_plm_benchmark/stage3/data/models/prott5"  # downloaded on the host (container is offline)

spec = importlib.util.spec_from_file_location("s2_03", R1 / "src" / "s2_03_cluster_bootstrap_stats.py")
r1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1)


def embed(seqs: dict[str, str], cache: Path, tok, model, device: str) -> dict[str, np.ndarray]:
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return dict(zip(z["ids"].tolist(), z["emb"]))
    out = {}
    ids = sorted(seqs, key=lambda k: len(seqs[k]))
    for k, i in enumerate(ids):
        s = re.sub(r"[UZOB]", "X", seqs[i])
        wins = [s[a : a + 1000] for a in range(0, max(1, len(s) - 500), 500)] if len(s) > 1000 else [s]
        vecs = []
        for w in wins:
            ids_ = tok.encode(" ".join(w)) + [1]  # </s>
            enc = {"input_ids": torch.tensor([ids_], device=device), "attention_mask": torch.ones((1, len(ids_)), dtype=torch.long, device=device)}
            with torch.no_grad():
                h = model(**enc).last_hidden_state[0, :-1]
            vecs.append(h.float().mean(0).cpu().numpy())
        out[i] = np.mean(vecs, 0)
        if k % 100 == 0:
            print("embed", k, len(ids), flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.array(list(out.keys())), emb=np.vstack(list(out.values())))
    return out


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = spm.SentencePieceProcessor(model_file=MODEL_ID + "/spiece.model")  # transformers 5 cannot parse spiece.model for T5Tokenizer
    model = T5EncoderModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16, local_files_only=True).to(device).eval()
    full = r1._read_fasta(P7 / "data/processed/lectin_full_dedup.fasta")
    dom = r1._read_fasta(P7 / "data/processed/lectin_domain_dedup.fasta")
    ef = embed(full, EMB_DIR / "prott5_full.npz", tok, model, device)
    ed = embed(dom, EMB_DIR / "prott5_domain.npz", tok, model, device)
    del model
    torch.cuda.empty_cache()

    # reference OOF for ESM-2 650M on identical rows
    ref = []
    for r in csv.DictReader((R1 / "outputs/tables/s2_oof_predictions.csv").open(encoding="utf-8")):
        if r["regime"] == "full_30pct" and r["model"] == "esm2_650m_LogReg":
            ref.append({"regime": "full_30pct", **r})
    for r in csv.DictReader((OUT_T / "s3_domain_oof_predictions.csv").open(encoding="utf-8")):
        if r["rule"] == "domainJ" and r["model"] == "ESM2_650M_LogReg":
            ref.append({"regime": "domainJ", **r})

    oof, summ = [], []
    for regime, path_fmt, emb in (("full_30pct", P7 / "data/processed/frozen_splits/full_30pct_seed{s}.csv", ef), ("domainJ", R2 / "data/frozen_splits/domainJ_seed{s}.csv", ed)):
        for seed in SEEDS:
            rows = list(csv.DictReader(open(str(path_fmt).format(s=seed), encoding="utf-8")))
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"], r["cluster_id"]) for r in rows if r["split"] == "test"]
            if not va or not te:
                continue
            X = lambda g: np.vstack([emb[i] for i, *_ in g])
            sc = StandardScaler().fit(X(tr))
            best, bf = None, -1.0
            for c in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(X(tr)), [y for _, y in tr])
                f = float(f1_score([y for _, y in va], clf.predict(sc.transform(X(va))), labels=FAMS, average="macro", zero_division=0))
                if f > bf:
                    bf, best = f, clf
            for (i, y, cl), p in zip(te, best.predict(sc.transform(X(te)))):
                oof.append({"regime": regime, "model": "ProtT5_XL_LogReg", "seed": seed, "id": i, "cluster_id": cl, "y_true": y, "y_pred": str(p)})
    with (OUT_T / "s3_prott5_oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oof[0].keys()))
        w.writeheader()
        w.writerows(oof)

    verdicts = []
    for regime in ("full_30pct", "domainJ"):
        a = [r for r in ref if r["regime"] == regime]
        b = [r for r in oof if r["regime"] == regime]
        fb = float(f1_score([r["y_true"] for r in b], [r["y_pred"] for r in b], labels=FAMS, average="macro", zero_division=0))
        res = r1._paired_cluster_bootstrap(a, b, FAMS)
        verdicts.append({"regime": regime, "comparison": "ESM2_650M vs ProtT5_XL", "prott5_macro_f1": round(fb, 4), **res})
        print(verdicts[-1], flush=True)
    with (OUT_T / "s3_prott5_verdicts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(verdicts[0].keys()))
        w.writeheader()
        w.writerows(verdicts)
    (OUT_M / "s3_prott5_manifest.json").write_text(json.dumps({"model": MODEL_ID, "licence": "MIT (per model card; verify)", "pooling": "mean of last hidden state, 1000-aa windows stride 500", "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

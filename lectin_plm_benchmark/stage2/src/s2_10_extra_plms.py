"""Extra PLMs panel (ESM-2 8M, 35M, 150M, 650M + ProtBert 420M across 2 PLM families)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
SPLIT_DIR = PROC_DIR / "frozen_splits"
R1_EMB = R1 / "data" / "embeddings"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
LABELS = sorted(["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"])


def _read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur = ""
    buf: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                seqs[cur] = "".join(buf)
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        seqs[cur] = "".join(buf)
    return seqs


def _extract_hf_embeddings(
    model_id: str,
    ids: list[str],
    seqs: dict[str, str],
    cache_npz: Path,
    space_sep: bool = False,
) -> np.ndarray:
    if cache_npz.exists():
        return np.load(cache_npz)["embeddings"]
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if space_sep:
        tok = BertTokenizer.from_pretrained(model_id, do_lower_case=False)
        mod = BertModel.from_pretrained(model_id, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    else:
        tok = AutoTokenizer.from_pretrained(model_id, do_lower_case=False)
        mod = AutoModel.from_pretrained(model_id, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    mod.eval()
    embs: list[np.ndarray] = []
    for i in range(0, len(ids), 24):
        batch_seqs = []
        for sid in ids[i : i + 24]:
            s = seqs[sid][:1000]
            if space_sep:
                s = " ".join(list(s))
            batch_seqs.append(s)
        enc = tok(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        embs.append(pooled.cpu().numpy())
    mat = np.vstack(embs)
    np.savez_compressed(cache_npz, embeddings=mat)
    return mat


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    full_ids = json.loads((EMB_DIR / "full_ids.json").read_text(encoding="utf-8"))
    dom_ids = json.loads((EMB_DIR / "domain_ids.json").read_text(encoding="utf-8"))
    full_seqs = _read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    dom_seqs = _read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")

    # Load existing ESM-2 650M and 35M + extract 3 new models (ESM-2 8M, ESM-2 150M, ProtBert 420M)
    models_spec = [
        ("ESM2_8M", "facebook/esm2_t6_8M_UR50D", "ESM-2", "MIT", 8_000_000, False),
        ("ESM2_35M", "facebook/esm2_t12_35M_UR50D", "ESM-2", "MIT", 35_000_000, False),
        ("ESM2_150M", "facebook/esm2_t30_150M_UR50D", "ESM-2", "MIT", 150_000_000, False),
        ("ESM2_650M", "facebook/esm2_t33_650M_UR50D", "ESM-2", "MIT", 650_000_000, False),
        ("ProtBert_420M", "Rostlab/prot_bert", "ProtTrans-BERT", "MIT", 420_000_000, True),
    ]

    emb_store: dict[tuple[str, str], np.ndarray] = {}
    emb_store[("full_30pct", "ESM2_650M")] = load_file(str(EMB_DIR / "esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    emb_store[("domain_30pct", "ESM2_650M")] = load_file(str(EMB_DIR / "esm2_650m_domain.safetensors"))["embeddings"].numpy()
    emb_store[("full_30pct", "ESM2_35M")] = load_file(str(EMB_DIR / "esm2_35m_full_layers.safetensors"))["layer_12"].numpy()
    emb_store[("domain_30pct", "ESM2_35M")] = load_file(str(EMB_DIR / "esm2_35m_domain.safetensors"))["embeddings"].numpy()

    for slug, hf_id, _, _, _, space_sep in models_spec:
        if slug in ("ESM2_650M", "ESM2_35M"):
            continue
        emb_store[("full_30pct", slug)] = _extract_hf_embeddings(hf_id, full_ids, full_seqs, R1_EMB / f"{slug}_full.npz", space_sep=space_sep)
        emb_store[("domain_30pct", slug)] = _extract_hf_embeddings(hf_id, dom_ids, dom_seqs, R1_EMB / f"{slug}_dom.npz", space_sep=space_sep)

    idx_full = {sid: i for i, sid in enumerate(full_ids)}
    idx_dom = {sid: i for i, sid in enumerate(dom_ids)}

    summary_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)

    for regime, idx_map in (("full_30pct", idx_full), ("domain_30pct", idx_dom)):
        for slug, hf_id, fam_name, lic, params, _ in models_spec:
            mat = emb_store[(regime, slug)]
            by_cl: dict[str, list[tuple[str, str]]] = defaultdict(list)
            yt_all, yp_all = [], []
            for seed in SEEDS:
                sp_rows = list(csv.DictReader((SPLIT_DIR / f"{regime}_seed{seed}.csv").open("r", encoding="utf-8")))
                tr = [(r["id"], r["label"]) for r in sp_rows if r["split"] == "train"]
                va = [(r["id"], r["label"]) for r in sp_rows if r["split"] == "val"]
                te = [(r["id"], r["label"], r.get("cluster_id", r["id"])) for r in sp_rows if r["split"] == "test"]

                X_tr = mat[[idx_map[x] for x, _ in tr]]
                X_va = mat[[idx_map[x] for x, _ in va]]
                X_te = mat[[idx_map[x] for x, _, _ in te]]
                y_tr = [y for _, y in tr]
                y_va = [y for _, y in va]

                sc = StandardScaler().fit(X_tr)
                best_clf, best_vf1 = None, -1.0
                for c in (0.1, 1.0, 10.0):
                    clf = LogisticRegression(C=c, max_iter=1500, class_weight="balanced", random_state=seed)
                    clf.fit(sc.transform(X_tr), y_tr)
                    vf1 = float(f1_score(y_va, clf.predict(sc.transform(X_va)), labels=LABELS, average="macro", zero_division=0))
                    if vf1 > best_vf1:
                        best_vf1, best_clf = vf1, clf
                preds = best_clf.predict(sc.transform(X_te))
                for (_, yt, cl), yp in zip(te, preds):
                    by_cl[cl].append((yt, str(yp)))
                    yt_all.append(yt)
                    yp_all.append(str(yp))

            pt = float(f1_score(yt_all, yp_all, labels=LABELS, average="macro", zero_division=0))
            clusters = sorted(by_cl.keys())
            boots = []
            for _ in range(2000):
                samp = rng.choice(clusters, size=len(clusters), replace=True)
                yt_b, yp_b = zip(*[p for cl in samp for p in by_cl[str(cl)]])
                boots.append(float(f1_score(yt_b, yp_b, labels=LABELS, average="macro", zero_division=0)))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            summary_rows.append(
                {
                    "regime": regime,
                    "model": slug,
                    "hf_id": hf_id,
                    "plm_family": fam_name,
                    "license": lic,
                    "parameters": params,
                    "n_oof": len(yt_all),
                    "n_clusters": len(clusters),
                    "macro_f1": round(pt, 4),
                    "ci95_lo": round(float(lo), 4),
                    "ci95_hi": round(float(hi), 4),
                }
            )

    with (OUT_TABLES / "s2_extra_plms_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    manifest = {
        "evaluated_plms": 5,
        "plm_families": ["ESM-2", "ProtTrans-BERT"],
        "exclusions": [
            {"model": "ProtT5-XL / Ankh", "reason": "Requires sentencepiece package absent in pinned container"},
            {"model": "ESM C 300M", "reason": "Requires esm package / non-MIT licence check"},
        ],
        "results": summary_rows,
    }
    (OUT_METRICS / "s2_plm_panel_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

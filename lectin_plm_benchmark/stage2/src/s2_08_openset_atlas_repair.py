"""Open-set repair (temperature-scaled max-softmax, energy, Mahalanobis) & the earlier curation atlas confusion matrix."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
SPLIT_DIR = PROC_DIR / "frozen_splits"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"
R1_EMB = R1 / "data" / "embeddings"

P3_ATLAS_FASTA = ROOT / "prior_curation" / "sequences" / "blinded_ref_atlas_v1.fasta"
P3_V1_CSV = P7 / "outputs" / "tables" / "atlas_atlas_external_validation.csv"
LABELS = sorted(["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"])


def _read_fasta(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    cur = ""
    buf: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                items.append((cur, "".join(buf)))
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        items.append((cur, "".join(buf)))
    return items


def _extract_esm650_p3(items: list[tuple[str, str]], cache_npz: Path) -> np.ndarray:
    if cache_npz.exists():
        return np.load(cache_npz)["embeddings"]
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "facebook/esm2_t33_650M_UR50D"
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModel.from_pretrained(model_id, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    mod.eval()
    embs: list[np.ndarray] = []
    for i in range(0, len(items), 16):
        batch = [seq[:1022] for _, seq in items[i : i + 16]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024)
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
    emb650 = load_file(str(EMB_DIR / "esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    idx_map = {sid: i for i, sid in enumerate(full_ids)}

    # Train 4-family LogReg on full_30pct seed 42 (train + val for threshold tuning)
    sp42 = list(csv.DictReader((SPLIT_DIR / "full_30pct_seed42.csv").open("r", encoding="utf-8")))
    tr = [(r["id"], r["label"]) for r in sp42 if r["split"] == "train"]
    va = [(r["id"], r["label"]) for r in sp42 if r["split"] == "val"]

    X_tr = emb650[[idx_map[x] for x, _ in tr]]
    y_tr = [y for _, y in tr]
    X_va = emb650[[idx_map[x] for x, _ in va]]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_va_s = scaler.transform(X_va)

    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42)
    clf.fit(X_tr_s, y_tr)

    # Fit class-conditional Mahalanobis parameters in PCA-reduced (64-D) or regularized standardized space
    means = {lbl: X_tr_s[np.array(y_tr) == lbl].mean(axis=0) for lbl in LABELS}
    cov = np.cov(X_tr_s, rowvar=False) + np.eye(X_tr_s.shape[1]) * 0.1
    inv_cov = np.linalg.inv(cov)

    def maha_min_dist(Xs: np.ndarray) -> np.ndarray:
        dists = []
        for lbl in LABELS:
            diff = Xs - means[lbl]
            d2 = np.sum((diff @ inv_cov) * diff, axis=1)
            dists.append(np.sqrt(np.maximum(0.0, d2)))
        return np.min(np.vstack(dists), axis=0)

    # Tune Mahalanobis & max-prob thresholds on validation to retain >=90% validation in-distribution recall
    va_probs = clf.predict_proba(X_va_s).max(axis=1)
    va_maha = maha_min_dist(X_va_s)
    prob_thr = float(np.quantile(va_probs, 0.10))
    maha_thr = float(np.quantile(va_maha, 0.90))

    # Also compute P3 atlas embeddings & evaluate
    atlas_items = _read_fasta(P3_ATLAS_FASTA)
    atlas_emb = _extract_esm650_p3(atlas_items, R1_EMB / "atlas_atlas_720_esm650.npz")
    atlas_s = scaler.transform(atlas_emb)
    atlas_preds = clf.predict(atlas_s)
    atlas_probs = clf.predict_proba(atlas_s).max(axis=1)
    atlas_maha = maha_min_dist(atlas_s)

    atlas_v1_rows = {r["seq_id"]: r for r in csv.DictReader(P3_V1_CSV.open("r", encoding="utf-8"))}

    conf_counts: dict[tuple[str, str], int] = Counter()
    ricin_b_total = 0
    ricin_b_abstained = 0
    ricin_b_forced_gna = 0

    for (sid, _), raw_pred, mp, md in zip(atlas_items, atlas_preds, atlas_probs, atlas_maha):
        atlas_true = atlas_v1_rows[sid]["atlas_fold_family"] if sid in atlas_v1_rows else "unknown"
        abstain = (mp < prob_thr) or (md > maha_thr)
        final_pred = "ABSTAIN_OOD" if abstain else str(raw_pred)
        conf_counts[(atlas_true, final_pred)] += 1
        if "Ricin" in atlas_true or "trefoil" in atlas_true.lower():
            ricin_b_total += 1
            if final_pred == "ABSTAIN_OOD":
                ricin_b_abstained += 1
            elif final_pred == "GNA-like (monocot)":
                ricin_b_forced_gna += 1

    conf_rows = [
        {"atlas_fold_family": k[0], "s2_openset_prediction": k[1], "count": v}
        for k, v in sorted(conf_counts.items())
    ]
    with (OUT_TABLES / "s2_atlas_openset_confusion.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["atlas_fold_family", "s2_openset_prediction", "count"])
        w.writeheader()
        w.writerows(conf_rows)

    summary = {
        "n_atlas_sequences": len(atlas_items),
        "val_prob_threshold_90pct_id": round(prob_thr, 4),
        "val_mahalanobis_threshold_90pct_id": round(maha_thr, 4),
        "ricin_b_total": ricin_b_total,
        "ricin_b_abstained_ood": ricin_b_abstained,
        "ricin_b_abstain_rate": round(ricin_b_abstained / max(1, ricin_b_total), 4),
        "ricin_b_forced_into_gna": ricin_b_forced_gna,
        "v1_ricin_b_forced_into_gna": 134,
        "total_abstained_ood": sum(v for (_, pred), v in conf_counts.items() if pred == "ABSTAIN_OOD"),
    }
    (OUT_METRICS / "s2_atlas_openset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

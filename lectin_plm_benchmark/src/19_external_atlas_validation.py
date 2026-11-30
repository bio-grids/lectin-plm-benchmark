"""External validation of frozen this study classifiers on the earlier curation 745-lectin atlas and 15 sequenced dossier candidates."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
P3_SEQ = ROOT / "prior_curation" / "sequences"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
MODELS_DIR = P7 / "models"
OUT_TABLES = P7 / "outputs" / "tables"
OUT_METRICS = P7 / "outputs" / "metrics"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ELIGIBLE = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]


def read_fasta(path: Path) -> tuple[list[str], list[str]]:
    ids, seqs = [], []
    cur, buf = "", []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                ids.append(cur)
                seqs.append("".join(buf))
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        ids.append(cur)
        seqs.append("".join(buf))
    return ids, seqs


def extract_650m(seqs: list[str], batch_size: int = 8) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    mod = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True).to(DEVICE).eval()
    vecs = []
    with torch.no_grad():
        for seq in seqs:
            if len(seq) <= 1022:
                t = tok(seq, return_tensors="pt", add_special_tokens=True)
                t = {k: v.to(DEVICE) for k, v in t.items()}
                h = mod(**t).last_hidden_state[0, 1 : len(seq) + 1].mean(dim=0).cpu().numpy()
                vecs.append(h)
            else:
                chunks = [seq[s : s + 1022] for s in range(0, len(seq) - 1022 + 1, 512)]
                if len(seq) - (len(chunks) - 1) * 512 > 1022:
                    chunks.append(seq[-1022:])
                cvecs = []
                for ch in chunks:
                    t = tok(ch, return_tensors="pt", add_special_tokens=True)
                    t = {k: v.to(DEVICE) for k, v in t.items()}
                    cvecs.append(mod(**t).last_hidden_state[0, 1 : len(ch) + 1].mean(dim=0).cpu().numpy())
                vecs.append(np.mean(cvecs, axis=0))
    return np.vstack(vecs)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    # 1. Fit and archiving this study Task 0 and 4-family classifiers on this study training data ONLY
    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    f_ids = json.loads((EMB_DIR / "full_ids.json").read_text(encoding="utf-8"))
    f_mat = load_file(str(EMB_DIR / "esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    emb_full = {sid: f_mat[i] for i, sid in enumerate(f_ids)}

    n_ids = json.loads((EMB_DIR / "negatives_ids.json").read_text(encoding="utf-8"))
    n_mat = load_file(str(EMB_DIR / "esm2_650m_negatives.safetensors"))["embeddings"].numpy()
    emb_neg = {sid: n_mat[i] for i, sid in enumerate(n_ids)}

    # Task 0 pipeline
    X_t0 = np.vstack([f_mat, n_mat])
    y_t0 = np.array(["1"] * len(f_mat) + ["0"] * len(n_mat))
    gate_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42))])
    gate_pipe.fit(X_t0, y_t0)
    joblib.dump(gate_pipe, MODELS_DIR / "own_gate_esm2_650m_logreg.joblib")

    # 4-family pipeline
    elig_ids = [sid for sid in f_ids if master[sid]["lectin_family"] in ELIGIBLE]
    X_fam = np.vstack([emb_full[sid] for sid in elig_ids])
    y_fam = np.array([master[sid]["lectin_family"] for sid in elig_ids])
    fam_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42))])
    fam_pipe.fit(X_fam, y_fam)
    joblib.dump(fam_pipe, MODELS_DIR / "own_family_esm2_650m_logreg.joblib")

    # 2. Apply to the earlier curation 745-lectin atlas (zero retraining)
    atlas_meta = {r["seq_id"]: r for r in csv.DictReader((P3_SEQ / "blinded_ref_atlas_v1.csv").open("r", encoding="utf-8"))}
    a_ids, a_seqs = read_fasta(P3_SEQ / "blinded_ref_atlas_v1.fasta")
    X_atlas = extract_650m(a_seqs)

    t0_probs = gate_pipe.predict_proba(X_atlas)[:, list(gate_pipe.classes_).index("1")]
    fam_probs = fam_pipe.predict_proba(X_atlas)
    fam_preds = fam_pipe.classes_[fam_probs.argmax(axis=1)]
    fam_maxp = fam_probs.max(axis=1)

    atlas_rows = []
    for sid, t0p, fp, mp in zip(a_ids, t0_probs, fam_preds, fam_maxp):
        atlas_fam = atlas_meta.get(sid, {}).get("fold_family", "")
        gated_pred = str(fp) if (t0p >= 0.50 and mp >= 0.70) else "ABSTAIN_OOD"
        atlas_rows.append(
            {
                "seq_id": sid,
                "atlas_fold_family": atlas_fam,
                "own_gate_lectin_prob": round(float(t0p), 4),
                "own_pred_family_raw": str(fp),
                "own_max_family_prob": round(float(mp), 4),
                "own_gated_prediction": gated_pred,
            }
        )

    with (OUT_TABLES / "atlas_atlas_external_validation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(atlas_rows[0].keys()))
        w.writeheader()
        w.writerows(atlas_rows)

    # 3. Apply to the earlier curation 15 sequenced dossier candidates
    c_ids, c_seqs = read_fasta(P3_SEQ / "candidate_lectins_v1.fasta")
    X_cand = extract_650m(c_seqs)
    c_t0 = gate_pipe.predict_proba(X_cand)[:, list(gate_pipe.classes_).index("1")]
    c_fp = fam_pipe.predict_proba(X_cand)
    c_preds = fam_pipe.classes_[c_fp.argmax(axis=1)]
    c_maxp = c_fp.max(axis=1)

    cand_rows = []
    for sid, t0p, fp, mp in zip(c_ids, c_t0, c_preds, c_maxp):
        cand_rows.append(
            {
                "candidate_header": sid,
                "own_gate_lectin_prob": round(float(t0p), 4),
                "own_pred_family_raw": str(fp),
                "own_max_family_prob": round(float(mp), 4),
                "own_gated_prediction": str(fp) if (t0p >= 0.50 and mp >= 0.70) else "ABSTAIN_OOD",
            }
        )

    with (OUT_TABLES / "atlas_dossier_external_validation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cand_rows[0].keys()))
        w.writeheader()
        w.writerows(cand_rows)

    summary = {
        "atlas_total": len(atlas_rows),
        "atlas_gate_lectin_rate": round(float(np.mean([r["own_gate_lectin_prob"] >= 0.50 for r in atlas_rows])), 4),
        "atlas_gated_pred_counts": dict(Counter(r["own_gated_prediction"] for r in atlas_rows)),
        "dossier_total": len(cand_rows),
        "dossier_gate_lectin_count": sum(1 for r in cand_rows if r["own_gate_lectin_prob"] >= 0.50),
        "dossier_gated_pred_counts": dict(Counter(r["own_gated_prediction"] for r in cand_rows)),
    }
    (OUT_METRICS / "atlas_external_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

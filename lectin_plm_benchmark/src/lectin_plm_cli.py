"""Standalone Plant Lectin PLM Classifier CLI (ESM-2 650M + frozen Task 0 & 4-family LogReg)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "lectin_plm_benchmark" / "models"


def read_fasta(path: Path) -> tuple[list[str], list[str]]:
    ids, seqs = [], []
    cur, buf = "", []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                ids.append(cur)
                seqs.append("".join(buf).upper())
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        ids.append(cur)
        seqs.append("".join(buf).upper())
    return ids, seqs


def embed_sequences(seqs: list[str], device: str) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    mod = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True).to(device).eval()
    vecs = []
    with torch.no_grad():
        for seq in seqs:
            if len(seq) <= 1022:
                t = {k: v.to(device) for k, v in tok(seq, return_tensors="pt", add_special_tokens=True).items()}
                vecs.append(mod(**t).last_hidden_state[0, 1 : len(seq) + 1].mean(dim=0).cpu().numpy())
            else:
                chunks = [seq[s : s + 1022] for s in range(0, len(seq) - 1022 + 1, 512)]
                if len(seq) - (len(chunks) - 1) * 512 > 1022:
                    chunks.append(seq[-1022:])
                cvecs = []
                for ch in chunks:
                    t = {k: v.to(device) for k, v in tok(ch, return_tensors="pt", add_special_tokens=True).items()}
                    cvecs.append(mod(**t).last_hidden_state[0, 1 : len(ch) + 1].mean(dim=0).cpu().numpy())
                vecs.append(np.mean(cvecs, axis=0))
    return np.vstack(vecs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Homology-aware plant lectin PLM classifier CLI.")
    parser.add_argument("--fasta", type=Path, required=True, help="Input protein FASTA file")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--abstain-threshold", type=float, default=0.70, help="Confidence threshold for family assignment")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids, seqs = read_fasta(args.fasta)
    X = embed_sequences(seqs, device)

    gate_pipe = joblib.load(MODELS_DIR / "own_gate_esm2_650m_logreg.joblib")
    fam_pipe = joblib.load(MODELS_DIR / "own_family_esm2_650m_logreg.joblib")

    t0_probs = gate_pipe.predict_proba(X)[:, list(gate_pipe.classes_).index("1")]
    fam_probs = fam_pipe.predict_proba(X)
    fam_preds = fam_pipe.classes_[fam_probs.argmax(axis=1)]
    fam_maxp = fam_probs.max(axis=1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seq_id", "seq_len", "gate_lectin_prob", "pred_family", "max_family_prob", "decision"])
        for sid, seq, t0p, fp, mp in zip(ids, seqs, t0_probs, fam_preds, fam_maxp):
            if t0p < 0.50:
                dec = "NON_LECTIN"
            elif mp < args.abstain_threshold:
                dec = "ABSTAIN_OOD"
            else:
                dec = str(fp)
            w.writerow([sid, len(seq), round(float(t0p), 4), str(fp), round(float(mp), 4), dec])


if __name__ == "__main__":
    main()

"""Cluster-bootstrap Macro-F1 intervals for the language-model panel from the held-out predictions (full-length 30% design and domainJ).
Run with python inside the analysis container (firesimulations/md-analysis:2.11.0-r1), project root as working directory."""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "stage6/outputs/tables"
AF = ROOT / "submission/Additional_file_3_held_out_predictions.csv"
MODELS = {"esm2_35m_LogReg": "ESM-2 35M", "ESM2_35M_LogReg": "ESM-2 35M", "esm2_650m_LogReg": "ESM-2 650M", "ESM2_650M_LogReg": "ESM-2 650M", "esm2_3b": "ESM-2 3B", "ProtT5_XL_LogReg": "ProtT5-XL", "ankh_base": "Ankh-base"}
NBOOT = 2000

def macro_f1(M: np.ndarray) -> np.ndarray:
    tp, fp, fn = M[..., 0, :], M[..., 1, :], M[..., 2, :]; d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0).mean(axis=-1)

def main() -> None:
    rows = list(csv.DictReader(AF.open(encoding="utf-8"))); out = []
    for design in ("full_30pct", "domainJ"):
        sel = [r for r in rows if r["split_design"] == design and r["model"] in MODELS]
        labels = sorted({r["true_label"] for r in sel}); clusters = sorted({r["cluster_id"] for r in sel}); ci = {c: i for i, c in enumerate(clusters)}
        rng = np.random.default_rng(42); draws = rng.multinomial(len(clusters), [1 / len(clusters)] * len(clusters), size=NBOOT).astype(float)
        for m in sorted({r["model"] for r in sel}):
            M = np.zeros((len(clusters), 3, len(labels)))
            for r in (x for x in sel if x["model"] == m):
                c = ci[r["cluster_id"]]
                for j, fam in enumerate(labels):
                    t, p = r["true_label"] == fam, r["predicted_label"] == fam
                    M[c, 0, j] += t and p; M[c, 1, j] += p and not t; M[c, 2, j] += t and not p
            f = float(macro_f1(M.sum(axis=0))); d = macro_f1(np.tensordot(draws, M, axes=(1, 0))); lo, hi = np.percentile(d, [2.5, 97.5])
            out.append({"design": design, "model": MODELS[m], "macro_f1": round(f, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "n_clusters": len(clusters), "n_predictions": sum(1 for x in sel if x["model"] == m)})
    with (OUT / "s6_plm_panel_ci.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for r in out: print(r)

if __name__ == "__main__": main()

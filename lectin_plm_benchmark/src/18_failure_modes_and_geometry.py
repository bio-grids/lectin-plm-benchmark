"""Failure-mode stratification, HMMER3 vs ESM-2 per-family breakdown, linear CKA & embedding geometry."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
INTERIM_DIR = P7 / "data" / "interim"
OUT_TABLES = P7 / "outputs" / "tables"

FAMILIES = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    hsic_xx = np.linalg.norm(Xc.T @ Xc, ord="fro") ** 2
    hsic_yy = np.linalg.norm(Yc.T @ Yc, ord="fro") ** 2
    return float(hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12))


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}
    dom_multi = {}
    with (PROC_DIR / "domain_instances.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dom_multi[r["record_id"]] = r["multidomain_flag"]

    plm_preds = json.loads((INTERIM_DIR / "plm_test_predictions.json").read_text(encoding="utf-8"))
    sub_full = [r for r in plm_preds if r["regime"] == "full_30pct" and r["plm"] == "esm2_650m" and r["probe"] == "LogReg" and r["y_true"] in FAMILIES]

    # 1. Stratify errors by family, length bin, multidomain, evidence_tier, lineage_order
    strat_rows: list[dict[str, Any]] = []
    strata_defs = [
        ("lectin_family", lambda r: r["y_true"]),
        ("seq_len_bin", lambda r: "<200" if int(master[r["id"]]["seq_len"]) < 200 else ("200-500" if int(master[r["id"]]["seq_len"]) <= 500 else ">500")),
        ("multidomain_flag", lambda r: dom_multi.get(r["id"], "False")),
        ("evidence_tier", lambda r: master[r["id"]]["evidence_tier"]),
    ]
    for axis, fn in strata_defs:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sub_full:
            groups[fn(r)].append(r)
        for grp_val, items in sorted(groups.items()):
            acc = float(np.mean([it["y_true"] == it["y_pred"] for it in items]))
            n_err = sum(1 for it in items if it["y_true"] != it["y_pred"])
            strat_rows.append(
                {
                    "axis": axis,
                    "stratum": grp_val,
                    "n_eval": len(items),
                    "n_errors": n_err,
                    "error_rate": round(1.0 - acc, 4),
                    "accuracy": round(acc, 4),
                }
            )

    with (OUT_TABLES / "failure_mode_stratification.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(strat_rows[0].keys()))
        w.writeheader()
        w.writerows(strat_rows)

    # 2. Per-family HMMER3 vs ESM-2 650M breakdown (full_30pct & domain_30pct)
    hmmer_preds = [r for r in json.loads((INTERIM_DIR / "t13_33_work" / "all_preds.json").read_text(encoding="utf-8")) if r["model"] == "HMMER3_train_only"]
    pf_rows: list[dict[str, Any]] = []
    for reg in ("full_30pct", "domain_30pct"):
        esm_sub = [r for r in plm_preds if r["regime"] == reg and r["plm"] == "esm2_650m" and r["probe"] == "LogReg" and r["y_true"] in FAMILIES]
        hmm_sub = [r for r in hmmer_preds if r["regime"] == reg]
        for fam in FAMILIES:
            ef1 = float(f1_score([r["y_true"] == fam for r in esm_sub], [r["y_pred"] == fam for r in esm_sub], zero_division=0))
            hf1 = float(f1_score([r["y_true"] == fam for r in hmm_sub], [r["y_pred"] == fam for r in hmm_sub], zero_division=0))
            winner = "ESM-2 650M" if ef1 > hf1 + 0.01 else ("HMMER3" if hf1 > ef1 + 0.01 else "Tie")
            pf_rows.append({"regime": reg, "lectin_family": fam, "esm2_650m_f1": round(ef1, 4), "hmmer3_f1": round(hf1, 4), "delta_esm_minus_hmmer": round(ef1 - hf1, 4), "winner": winner})

    with (OUT_TABLES / "hmmer_vs_esm_per_family.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pf_rows[0].keys()))
        w.writeheader()
        w.writerows(pf_rows)

    # 3. Linear CKA across ESM-2 650M layers & PCA 2D geometry
    f_ids = json.loads((EMB_DIR / "full_ids.json").read_text(encoding="utf-8"))
    st_650 = load_file(str(EMB_DIR / "esm2_650m_full_layers.safetensors"))
    layers = [6, 12, 18, 24, 30, 33]
    mats = {l: st_650[f"layer_{l}"].numpy() for l in layers}

    cka_rows = []
    for l1 in layers:
        row = {"layer": f"L{l1}"}
        for l2 in layers:
            row[f"L{l2}"] = round(linear_cka(mats[l1], mats[l2]), 4)
        cka_rows.append(row)

    with (OUT_TABLES / "layer_cka_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["layer"] + [f"L{l}" for l in layers])
        w.writeheader()
        w.writerows(cka_rows)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(mats[33])
    geom_rows = [
        {
            "record_id": sid,
            "lectin_family": master[sid]["lectin_family"],
            "lectin_fold": master[sid]["lectin_fold"],
            "pc1": round(float(coords[i, 0]), 4),
            "pc2": round(float(coords[i, 1]), 4),
        }
        for i, sid in enumerate(f_ids)
    ]
    with (OUT_TABLES / "embedding_geometry_coords.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(geom_rows[0].keys()))
        w.writeheader()
        w.writerows(geom_rows)

    print(json.dumps({"strat_rows": len(strat_rows), "per_family_rows": len(pf_rows), "pca_var_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_]}, indent=2))


if __name__ == "__main__":
    main()

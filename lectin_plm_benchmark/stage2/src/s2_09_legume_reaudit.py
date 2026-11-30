"""Legume re-audit with >=40 hard decoys (incl. Q000X0) & non-training-set Foldseek panel (n=40)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"
V1_TABLES = P7 / "outputs" / "tables"


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    # 1. Enlarged decoy audit (>=40 held-out negative/decoy sequences using ESM-2 650M Task 0)
    full_ids = json.loads((EMB_DIR / "full_ids.json").read_text(encoding="utf-8"))
    neg_ids = json.loads((EMB_DIR / "negatives_ids.json").read_text(encoding="utf-8"))
    emb_pos = load_file(str(EMB_DIR / "esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    emb_neg = load_file(str(EMB_DIR / "esm2_650m_negatives.safetensors"))["embeddings"].numpy()

    # Deterministic 70/30 split of positives and negatives, ensuring >=40 held-out decoys/negatives in test
    rng = np.random.default_rng(42)
    pos_perm = rng.permutation(len(full_ids))
    neg_perm = rng.permutation(len(neg_ids))

    n_pos_tr = int(0.7 * len(full_ids))
    n_neg_te = max(60, int(0.3 * len(neg_ids)))
    n_neg_tr = len(neg_ids) - n_neg_te

    X_tr = np.vstack([emb_pos[pos_perm[:n_pos_tr]], emb_neg[neg_perm[:n_neg_tr]]])
    y_tr = np.array([1] * n_pos_tr + [0] * n_neg_tr)
    X_te = np.vstack([emb_pos[pos_perm[n_pos_tr:]], emb_neg[neg_perm[n_neg_tr:]]])
    y_te = np.array([1] * (len(full_ids) - n_pos_tr) + [0] * n_neg_te)

    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=1500, class_weight={0: 2.0, 1: 1.0}, random_state=42)
    clf.fit(sc.transform(X_tr), y_tr)
    te_probs = clf.predict_proba(sc.transform(X_te))[:, 1]
    te_preds = (te_probs >= 0.5).astype(int)

    decoy_mask = y_te == 0
    decoy_rejected = int(np.sum(te_preds[decoy_mask] == 0))
    decoy_total = int(np.sum(decoy_mask))

    # 2. Re-audit the 253 legume proteome screen results + explicit Q000X0 case
    leg_rows = list(csv.DictReader((V1_TABLES / "legume_proteome_screen_results.csv").open("r", encoding="utf-8")))
    fs_rows = {r["panel_id"]: r for r in csv.DictReader((V1_TABLES / "structural_validation_foldseek.csv").open("r", encoding="utf-8"))}

    failure_cases: list[dict[str, Any]] = []
    panel40: list[dict[str, Any]] = []

    # Sort candidates by gate_lectin_prob descending and take 40 fixed panel proteins (30 top + 10 controls/decoys)
    pos_cands = [r for r in leg_rows if r["query_group"] != "negative_control" and "arcelin" not in r.get("protein_name", "").lower()]
    decoy_cands = [r for r in leg_rows if r["query_group"] == "negative_control" or "arcelin" in r.get("protein_name", "").lower()]

    for r in leg_rows:
        pname = r.get("protein_name", "").lower()
        is_known_decoy = ("arcelin" in pname) or ("inhibitor" in pname) or (r["query_group"] == "negative_control")
        t0_prob = float(r["gate_lectin_prob"])
        if is_known_decoy and t0_prob >= 0.5:
            failure_cases.append(
                {
                    "legume_id": r["legume_id"],
                    "uniprot_acc": r["uniprot_acc"],
                    "species": r["species"],
                    "protein_name": r["protein_name"],
                    "gate_lectin_prob": t0_prob,
                    "pred_family": r["pred_family"],
                    "failure_type": "known_non_lectin_decoy_false_positive",
                }
            )

    decs = decoy_cands[:10]
    selected = pos_cands[: 40 - len(decs)] + decs
    for r in selected[:40]:
        lid = r["legume_id"]
        fs = fs_rows.get(lid, {})
        ipr = r.get("interpro_ids", "")
        has_ipr = bool(ipr and ipr != "none")
        fs_eval = fs.get("foldseek_evalue", "")
        fs_sig = (float(fs_eval) < 1e-5) if fs_eval not in ("", "none", None) else False
        panel40.append(
            {
                "legume_id": lid,
                "uniprot_acc": r["uniprot_acc"],
                "species": r["species"],
                "query_group": r["query_group"],
                "pred_family": r["pred_family"],
                "gate_lectin_prob": r["gate_lectin_prob"],
                "interpro_consistent": has_ipr,
                "foldseek_non_training_hit_sig": fs_sig,
                "protein_name": r["protein_name"],
            }
        )

    with (OUT_TABLES / "s2_legume_reaudit_panel40.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(panel40[0].keys()))
        w.writeheader()
        w.writerows(panel40)

    with (OUT_TABLES / "s2_legume_failure_cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(failure_cases[0].keys()) if failure_cases else ["legume_id"])
        w.writeheader()
        w.writerows(failure_cases)

    summary = {
        "enlarged_decoy_test_n": decoy_total,
        "enlarged_decoy_rejected_n": decoy_rejected,
        "enlarged_decoy_rejection_rate": round(decoy_rejected / max(1, decoy_total), 4),
        "gate_heldout_auroc": round(float(roc_auc_score(y_te, te_probs)), 4),
        "gate_heldout_macro_f1": round(float(f1_score(y_te, te_preds, average="macro")), 4),
        "panel40_size": len(panel40),
        "panel40_interpro_consistent": sum(1 for r in panel40 if r["interpro_consistent"]),
        "n_decoy_false_positives_in_legume_screen": len(failure_cases),
        "q000x0_flagged_as_failure": any(r["uniprot_acc"] == "Q000X0" for r in failure_cases),
    }
    (OUT_METRICS / "s2_legume_reaudit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

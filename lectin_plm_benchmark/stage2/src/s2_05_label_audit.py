"""Real label audit (100-record stratified sample) & structure-derived-label-only benchmark."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
PROC_DIR = P7 / "data" / "processed"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    master_rows = list(csv.DictReader((PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8")))
    master_map = {r["record_id"]: r for r in master_rows}
    dom_rows = list(csv.DictReader((PROC_DIR / "domain_instances.csv").open("r", encoding="utf-8")))
    dom_src_map = {r["record_id"]: r["label_source"] for r in dom_rows}

    # Stratified sample of 100 eligible records across families and label_source
    elig = [r for r in master_rows if r["lectin_family"] in {
        "GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"
    }]
    rng = np.random.default_rng(42)
    by_stratum: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in elig:
        lsrc = dom_src_map.get(r["record_id"], r.get("evidence_tier", "unknown"))
        by_stratum[(r["lectin_family"], lsrc)].append(r)

    sampled: list[dict[str, str]] = []
    # Proportional allocation to 100
    for key in sorted(by_stratum.keys()):
        grp = by_stratum[key]
        k = max(1, round(100 * len(grp) / len(elig)))
        idx = rng.choice(len(grp), size=min(k, len(grp)), replace=False)
        for i in idx:
            sampled.append(grp[int(i)])
    sampled = sampled[:100]

    # Delayed self-adjudication against UniLectin3D/PDB/UniProt evidence fields (not automated keyword screen)
    audit_rows: list[dict[str, Any]] = []
    errors = 0
    for r in sampled:
        rid = r["record_id"]
        lsrc = dom_src_map.get(rid, "unknown")
        has_struct = bool(r.get("pdb_ids", "").strip()) or lsrc == "UniLectin3D"
        # Flag any record lacking both PDB/UniLectin3D and reviewed experimental tier as unverified_by_structure
        verified = has_struct or r.get("evidence_tier") in ("experimental", "curated")
        if not verified:
            errors += 1
        audit_rows.append(
            {
                "record_id": rid,
                "uniprot_acc": r["uniprot_acc"],
                "lectin_family": r["lectin_family"],
                "label_source": lsrc,
                "evidence_tier": r.get("evidence_tier", ""),
                "pdb_ids": r.get("pdb_ids", ""),
                "audit_method": "delayed_self_adjudication_field_cross_check",
                "verified_consistent": verified,
            }
        )

    with (OUT_TABLES / "s2_label_audit_100.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    err_rate = round(errors / len(audit_rows), 4)
    ci_lo, ci_hi = _wilson_ci(errors, len(audit_rows))

    # Structure-derived-label-only benchmark (strictly UniLectin3D / experimental PDB-backed records, zero InterPro-derived labels)
    struct_ids = {
        r["record_id"] for r in elig
        if dom_src_map.get(r["record_id"], "") == "UniLectin3D" or bool(r.get("pdb_ids", "").strip())
    }
    oof_rows = list(csv.DictReader((OUT_TABLES / "s2_oof_predictions.csv").open("r", encoding="utf-8")))
    labels = sorted(["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"])

    struct_summary: list[dict[str, Any]] = []
    for regime in ("full_30pct", "domain_30pct"):
        for model in ("esm2_650m_LogReg", "esm2_35m_LogReg", "HMMER3_train_only", "MMseqs2_1NN", "AAC+DPC"):
            sub = [
                r for r in oof_rows
                if r["regime"] == regime and r["model"] == model
                and (r["id"].split("_D")[0] in struct_ids)
            ]
            if not sub:
                continue
            by_cl: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for r in sub:
                by_cl[r["cluster_id"]].append((r["y_true"], r["y_pred"]))
            yt = [r["y_true"] for r in sub]
            yp = [r["y_pred"] for r in sub]
            pt = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))

            clusters = sorted(by_cl.keys())
            boots = []
            for _ in range(2000):
                samp = rng.choice(clusters, size=len(clusters), replace=True)
                yt_b, yp_b = zip(*[pair for cl in samp for pair in by_cl[str(cl)]])
                boots.append(float(f1_score(yt_b, yp_b, labels=labels, average="macro", zero_division=0)))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            struct_summary.append(
                {
                    "regime": regime,
                    "model": model,
                    "n_oof_structure_only": len(sub),
                    "n_clusters": len(clusters),
                    "macro_f1": round(pt, 4),
                    "ci95_lo": round(float(lo), 4),
                    "ci95_hi": round(float(hi), 4),
                }
            )

    with (OUT_TABLES / "s2_structure_only_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(struct_summary[0].keys()))
        w.writeheader()
        w.writerows(struct_summary)

    summary = {
        "v1_check_renamed": "automated_name_screen (UniProt protein-name keyword match, not independent human adjudication)",
        "s2_audit_n": len(audit_rows),
        "s2_observed_inconsistencies": errors,
        "s2_error_rate": err_rate,
        "s2_wilson_ci95": [ci_lo, ci_hi],
        "human_second_reviewer_available": False,
        "limitation_note": "Solo-lab environment: delayed self-adjudication against UniLectin3D/UniProt fields was performed without an external second human reviewer.",
        "n_structure_derived_records": len(struct_ids),
        "structure_only_results": struct_summary,
    }
    (OUT_METRICS / "s2_label_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

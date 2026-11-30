"""Mandatory all-vs-all mmseqs easy-search cross-split leakage audit and nearest_train_identity."""

from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
PROC_DIR = P7 / "data" / "processed"
INTERIM_DIR = P7 / "data" / "interim"
SPLIT_DIR = PROC_DIR / "frozen_splits"
OUT_TABLES = P7 / "outputs" / "tables"
OUT_METRICS = P7 / "outputs" / "metrics"

PHYLO_IMAGE = "firesimulations/phylo:1.0-hmmer-r1"


def run_allvsall(fasta_rel: str, out_rel: str, tmp_rel: str) -> None:
    uid = subprocess.check_output(["id", "-u"]).decode().strip()
    gid = subprocess.check_output(["id", "-g"]).decode().strip()
    cmd = [
        "docker",
        "run",
        "--rm",
        "-u",
        f"{uid}:{gid}",
        "-v",
        f"{ROOT}:/workspace",
        "-w",
        "/workspace",
        PHYLO_IMAGE,
        "sh",
        "-c",
        (
            f"mkdir -p {tmp_rel} && "
            f"mmseqs easy-search {fasta_rel} {fasta_rel} {out_rel} {tmp_rel} "
            f"-s 7.5 --max-seqs 1000 --threads 4 "
            f"--format-output query,target,pident,alnlen,qcov,tcov,evalue,bits >/dev/null && "
            f"rm -rf {tmp_rel}"
        ),
    ]
    subprocess.run(cmd, check=True)


def load_hits(tsv_path: Path) -> dict[str, list[tuple[str, float, float, float, float, float]]]:
    hits: dict[str, list[tuple[str, float, float, float, float, float]]] = defaultdict(list)
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            q, t = parts[0], parts[1]
            if q == t:
                continue
            pident = float(parts[2])
            # mmseqs pident can be 0-1 or 0-100 depending on version; normalize to 0-100
            if pident <= 1.0:
                pident *= 100.0
            qcov = float(parts[4])
            tcov = float(parts[5])
            evalue = float(parts[6])
            bits = float(parts[7])
            hits[q].append((t, pident, qcov, tcov, evalue, bits))
    return hits


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    full_tsv = INTERIM_DIR / "mmseqs_allvsall_full.tsv"
    dom_tsv = INTERIM_DIR / "mmseqs_allvsall_domain.tsv"
    if not full_tsv.exists():
        run_allvsall(
            "lectin_plm_benchmark/data/processed/lectin_full_dedup.fasta",
            "lectin_plm_benchmark/data/interim/mmseqs_allvsall_full.tsv",
            "lectin_plm_benchmark/data/interim/tmp_ava_full",
        )
    if not dom_tsv.exists():
        run_allvsall(
            "lectin_plm_benchmark/data/processed/lectin_domain_dedup.fasta",
            "lectin_plm_benchmark/data/interim/mmseqs_allvsall_domain.tsv",
            "lectin_plm_benchmark/data/interim/tmp_ava_dom",
        )

    full_hits = load_hits(full_tsv)
    dom_hits = load_hits(dom_tsv)

    audit_rows: list[dict[str, Any]] = []
    seed42_nearest: list[dict[str, Any]] = []

    for split_path in sorted(SPLIT_DIR.glob("*.csv")):
        if split_path.name.startswith("lofo_") or split_path.name == "ood_below_floor_families.csv":
            continue
        with split_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        by_split: dict[str, set[str]] = defaultdict(set)
        cl_by_split: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            by_split[r["split"]].add(r["id"])
            cl_by_split[r["split"]].add(r["cluster_id"])

        id_overlap = len(by_split["train"] & by_split["test"]) + len(by_split["train"] & by_split["val"]) + len(by_split["val"] & by_split["test"])
        cl_overlap = len(cl_by_split["train"] & cl_by_split["test"]) + len(cl_by_split["train"] & cl_by_split["val"]) + len(cl_by_split["val"] & cl_by_split["test"])

        hits_db = dom_hits if split_path.name.startswith("domain_") else full_hits
        train_ids = by_split["train"]
        eval_ids = by_split["val"] | by_split["test"]

        cov_idents: list[float] = []
        raw_idents: list[float] = []
        for q in sorted(eval_ids):
            q_hits = [h for h in hits_db.get(q, []) if h[0] in train_ids]
            max_raw = max((h[1] for h in q_hits), default=0.0)
            max_cov = max((h[1] for h in q_hits if h[2] >= 0.80 and h[3] >= 0.80), default=0.0)
            raw_idents.append(max_raw)
            cov_idents.append(max_cov)
            if split_path.name == "full_30pct_seed42.csv":
                sp = "test" if q in by_split["test"] else "val"
                seed42_nearest.append(
                    {
                        "id": q,
                        "split": sp,
                        "nearest_train_identity_cov80": round(max_cov, 2),
                        "nearest_train_identity_anycov": round(max_raw, 2),
                    }
                )

        # Parse expected threshold
        thr_expected = 100.0
        for pct in (30, 50, 70, 90):
            if f"_{pct}pct_" in split_path.name:
                thr_expected = float(pct)
                break

        leak_cov80_count = sum(1 for x in cov_idents if x >= thr_expected) if thr_expected < 100.0 and "gate" not in split_path.name else 0
        audit_rows.append(
            {
                "split_file": split_path.name,
                "n_train": len(by_split["train"]),
                "n_val": len(by_split["val"]),
                "n_test": len(by_split["test"]),
                "id_overlap": id_overlap,
                "cluster_overlap": cl_overlap,
                "max_nearest_train_id_cov80": round(max(cov_idents, default=0.0), 2),
                "median_nearest_train_id_cov80": round(sorted(cov_idents)[len(cov_idents) // 2], 2) if cov_idents else 0.0,
                "hits_above_threshold_cov80": leak_cov80_count,
            }
        )

    with (OUT_TABLES / "leakage_audit_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    with (OUT_TABLES / "nearest_train_identity_30pct_seed42.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(seed42_nearest[0].keys()))
        w.writeheader()
        w.writerows(seed42_nearest)

    summary = {
        "total_split_files_audited": len(audit_rows),
        "total_id_overlaps": sum(r["id_overlap"] for r in audit_rows),
        "total_cluster_overlaps": sum(r["cluster_overlap"] for r in audit_rows),
        "full_30pct_max_cov80_hits_above_30": max(
            (r["hits_above_threshold_cov80"] for r in audit_rows if r["split_file"].startswith("full_30pct_")),
            default=0,
        ),
        "domain_30pct_max_cov80_hits_above_30": max(
            (r["hits_above_threshold_cov80"] for r in audit_rows if r["split_file"].startswith("domain_30pct_")),
            default=0,
        ),
    }
    (OUT_METRICS / "leakage_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

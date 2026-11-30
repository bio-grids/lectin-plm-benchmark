"""& Run MMseqs2 homology clustering (30/50/70/90%) and family-by-cluster adequacy audit."""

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
CLUSTER_DIR = PROC_DIR / "clusters"
OUT_TABLES = P7 / "outputs" / "tables"
OUT_METRICS = P7 / "outputs" / "metrics"

THRESHOLDS = [0.30, 0.50, 0.70, 0.90]
COV = 0.80
COV_MODE = 0
THREADS = 4
MIN_FAMILY_SEQUENCES = 20
MIN_FAMILY_CLUSTERS_30 = 5
PHYLO_IMAGE = "firesimulations/phylo:1.0-hmmer-r1"


def run_mmseqs_cluster(fasta_rel: str, prefix: str, seq_id: float) -> Path:
    pct = int(round(seq_id * 100))
    out_prefix = f"lectin_plm_benchmark/data/processed/clusters/{prefix}_{pct}"
    tmp_dir = f"lectin_plm_benchmark/data/interim/mmseqs_tmp_{prefix}_{pct}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "-u",
        f"{subprocess.check_output(['id', '-u']).decode().strip()}:{subprocess.check_output(['id', '-g']).decode().strip()}",
        "-v",
        f"{ROOT}:/workspace",
        "-w",
        "/workspace",
        PHYLO_IMAGE,
        "sh",
        "-c",
        f"mkdir -p {tmp_dir} && mmseqs easy-cluster {fasta_rel} {out_prefix} {tmp_dir} --min-seq-id {seq_id:.2f} -c {COV:.2f} --cov-mode {COV_MODE} --threads {THREADS} >/dev/null && rm -rf {tmp_dir}",
    ]
    subprocess.run(cmd, check=True)
    return ROOT / f"{out_prefix}_cluster.tsv"


def parse_clusters(tsv_path: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    mem_to_rep: dict[str, str] = {}
    rep_to_mems: dict[str, list[str]] = defaultdict(list)
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                rep, mem = parts[0], parts[1]
                mem_to_rep[mem] = rep
                rep_to_mems[rep].append(mem)
    return mem_to_rep, rep_to_mems


def main() -> None:
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    # Combine full_dedup + hard_negatives for Task 0 clustering
    gate_fasta = PROC_DIR / "gate_combined.fasta"
    gate_fasta.write_text(
        (PROC_DIR / "lectin_full_dedup.fasta").read_text(encoding="utf-8")
        + (PROC_DIR / "hard_negatives.fasta").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    cluster_counts: dict[str, dict[str, int]] = {"full": {}, "domain": {}, "gate": {}}
    full_30_mem_to_rep: dict[str, str] = {}
    full_30_rep_to_mems: dict[str, list[str]] = {}

    for thr in THRESHOLDS:
        pct = str(int(round(thr * 100)))
        f_tsv = run_mmseqs_cluster("lectin_plm_benchmark/data/processed/lectin_full_dedup.fasta", "clusters_full", thr)
        m2r, r2m = parse_clusters(f_tsv)
        cluster_counts["full"][pct] = len(r2m)
        if pct == "30":
            full_30_mem_to_rep, full_30_rep_to_mems = m2r, r2m

        d_tsv = run_mmseqs_cluster("lectin_plm_benchmark/data/processed/lectin_domain_dedup.fasta", "clusters_domain", thr)
        _, d_r2m = parse_clusters(d_tsv)
        cluster_counts["domain"][pct] = len(d_r2m)

        t_tsv = run_mmseqs_cluster("lectin_plm_benchmark/data/processed/gate_combined.fasta", "clusters_task0", thr)
        _, t_r2m = parse_clusters(t_tsv)
        cluster_counts["gate"][pct] = len(t_r2m)

    # Adequacy audit on full_dedup records
    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    dedup_ids = set(full_30_mem_to_rep.keys())
    min_seqs = MIN_FAMILY_SEQUENCES
    min_cl = MIN_FAMILY_CLUSTERS_30

    audit_rows: list[dict[str, Any]] = []
    for level in ("lectin_fold", "lectin_class", "lectin_family"):
        seqs_by_label: dict[str, int] = defaultdict(int)
        cl_by_label: dict[str, set[str]] = defaultdict(set)
        for rid in dedup_ids:
            lbl = master[rid][level]
            seqs_by_label[lbl] += 1
            cl_by_label[lbl].add(full_30_mem_to_rep[rid])
        for lbl in sorted(seqs_by_label.keys()):
            n_seq = seqs_by_label[lbl]
            n_cl = len(cl_by_label[lbl])
            adequate = (n_seq >= min_seqs) and (n_cl >= min_cl)
            audit_rows.append(
                {
                    "hierarchy_level": level,
                    "label": lbl,
                    "dedup_sequences": n_seq,
                    "clusters_30": n_cl,
                    "meets_adequacy_floor": adequate,
                }
            )

    with (OUT_TABLES / "cluster_adequacy_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["hierarchy_level", "label", "dedup_sequences", "clusters_30", "meets_adequacy_floor"])
        w.writeheader()
        w.writerows(audit_rows)

    # Cross-family cluster conflicts at 30% ID
    conflicts: list[dict[str, Any]] = []
    for rep, mems in sorted(full_30_rep_to_mems.items()):
        fams = sorted({master[m]["lectin_family"] for m in mems})
        if len(fams) > 1:
            conflicts.append({"cluster_rep": rep, "size": len(mems), "families": ";".join(fams)})

    with (OUT_TABLES / "cross_family_conflicts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cluster_rep", "size", "families"])
        w.writeheader()
        w.writerows(conflicts)

    adequate_families = [r["label"] for r in audit_rows if r["hierarchy_level"] == "lectin_family" and r["meets_adequacy_floor"]]
    summary = {
        "cluster_counts": cluster_counts,
        "adequate_families_count": len(adequate_families),
        "adequate_families": adequate_families,
        "cross_family_30pct_conflicts": len(conflicts),
    }
    (OUT_METRICS / "adequacy_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

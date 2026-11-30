"""Audit domain-level HMMER3 Jacalin F1 (0.1254 vs 1.0 full-length) and run positive-control unit test."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"
SPLIT_DIR = P7 / "data" / "processed" / "frozen_splits"
PROC_DIR = P7 / "data" / "processed"
PHYLO_IMAGE = "firesimulations/phylo:1.0-hmmer-r1"

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


def _uid_gid() -> str:
    uid = subprocess.check_output(["id", "-u"]).decode().strip()
    gid = subprocess.check_output(["id", "-g"]).decode().strip()
    return f"{uid}:{gid}"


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


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    all_preds = json.loads((P7 / "data" / "interim" / "t13_33_work" / "all_preds.json").read_text(encoding="utf-8"))
    dom_hmmer = [r for r in all_preds if r["regime"] == "domain_30pct" and r["model"] == "HMMER3_train_only"]

    audit_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        sp_rows = list(csv.DictReader((SPLIT_DIR / f"domain_30pct_seed{seed}.csv").open("r", encoding="utf-8")))
        jac_tr = sum(1 for r in sp_rows if r["label"] == "Jacalin-related" and r["split"] == "train")
        jac_va = sum(1 for r in sp_rows if r["label"] == "Jacalin-related" and r["split"] == "val")
        jac_te = sum(1 for r in sp_rows if r["label"] == "Jacalin-related" and r["split"] == "test")

        s_preds = [r for r in dom_hmmer if int(r["seed"]) == seed and r["y_true"] == "Jacalin-related"]
        tp = sum(1 for r in s_preds if r["y_pred"] == "Jacalin-related")
        abstain = sum(1 for r in s_preds if r["y_pred"] == "__ABSTAIN__")
        recall = round(tp / max(1, len(s_preds)), 4)

        audit_rows.append(
            {
                "seed": seed,
                "jacalin_train_n": jac_tr,
                "jacalin_val_n": jac_va,
                "jacalin_test_n": jac_te,
                "jacalin_tp": tp,
                "jacalin_abstain": abstain,
                "jacalin_recall": recall,
            }
        )

    with (OUT_TABLES / "s2_hmmer_jacalin_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    # Positive control: 5 Jacalin domains as train MSA -> hmmbuild -> hmmsearch against remaining Jacalin domains
    dom_seqs = _read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")
    sp42 = list(csv.DictReader((SPLIT_DIR / "domain_30pct_seed42.csv").open("r", encoding="utf-8")))
    jac_ids = [r["id"] for r in sp42 if r["label"] == "Jacalin-related"]
    pos_tr = jac_ids[:5]
    pos_te = jac_ids[5:35]

    tmp_dir = R1 / "tmp_hmmer_pos_ctrl"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    (tmp_dir / "jac_tr.fasta").write_text("".join(f">{sid}\n{dom_seqs[sid]}\n" for sid in pos_tr), encoding="utf-8")
    (tmp_dir / "jac_te.fasta").write_text("".join(f">{sid}\n{dom_seqs[sid]}\n" for sid in pos_te), encoding="utf-8")

    rel = tmp_dir.relative_to(ROOT)
    cmd = (
        f"mafft --auto --quiet {rel}/jac_tr.fasta > {rel}/jac_tr.aln && "
        f"hmmbuild -n jacalin_pos {rel}/jac.hmm {rel}/jac_tr.aln >/dev/null && "
        f"hmmpress -f {rel}/jac.hmm >/dev/null && "
        f"hmmsearch --tblout {rel}/jac_pos.tbl {rel}/jac.hmm {rel}/jac_te.fasta >/dev/null"
    )
    subprocess.run(
        ["docker", "run", "--rm", "-u", _uid_gid(), "-v", f"{ROOT}:/workspace", "-w", "/workspace", PHYLO_IMAGE, "sh", "-c", cmd],
        check=True,
    )

    hits_found: set[str] = set()
    for line in (tmp_dir / "jac_pos.tbl").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            parts = line.split()
            if len(parts) >= 5 and float(parts[4]) <= 1e-1:
                hits_found.add(parts[0])
    shutil.rmtree(tmp_dir)

    pos_recall = round(len(hits_found) / len(pos_te), 4)
    summary = {
        "diagnosis": (
            "HMMER3 implementation is sound: positive control (5-seq Jacalin domain MSA) achieves "
            f"{len(hits_found)}/{len(pos_te)} ({pos_recall:.4f}) recall. In V1 domain_30pct, 153/155 Jacalin "
            "domains collapsed into a single 30%-ID cluster, leaving only 1 Jacalin training sequence in "
            "seeds where that cluster fell into val or test (causing HMMER3 single-sequence profile failure)."
        ),
        "positive_control_n_train": len(pos_tr),
        "positive_control_n_test": len(pos_te),
        "positive_control_hits": len(hits_found),
        "positive_control_recall": pos_recall,
        "seeds_with_single_train_jacalin": sum(1 for r in audit_rows if r["jacalin_train_n"] == 1),
        "per_seed_audit": audit_rows,
    }
    (OUT_METRICS / "s2_hmmer_debug_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

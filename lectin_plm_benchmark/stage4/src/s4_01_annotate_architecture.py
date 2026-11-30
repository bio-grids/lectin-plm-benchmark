"""architecture annotation (kinase domains) for every benchmark sequence. Host python (stdlib); HMMER runs in the phylo image.

Kinase domains: Pfam PF00069 (Pkinase) and PF07714 (PK_Tyr_Ser-Thr), profiles downloaded from InterPro on the host, searched with the
Pfam gathering cutoffs (--cut_ga). Sets annotated: benchmark full-length (411), decoys (611), kingdom-shift array lectins (400),
the earlier curation atlas (720), legume screen candidates (253). Transmembrane regions are NOT annotated (no predictor available offline); this
descopes the TM part of and is stated as a limitation.

Architecture classes (declared before any stratified result was computed):
  lectin_only        : no kinase domain
  lectin+kinase      : at least one kinase domain
Records with a kinase domain keep their lectin-region coordinates from domain_instances.csv when available.
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R3 = P7 / "stage4"
OUT = R3 / "outputs" / "tables"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
SETS = {
    "benchmark": P7 / "data/processed/lectin_full_dedup.fasta",
    "decoys": P7 / "data/processed/hard_negatives.fasta",
    "kingdom_shift": P7 / "data/processed/kingdom_shift_ood.fasta",
    "atlas_atlas": ROOT / "prior_curation/sequences/blinded_ref_atlas_v1.fasta",
    "legume_screen": P7 / "data/raw/legume_screen_candidates.fasta",
}


def fasta_ids(p: Path) -> dict[str, int]:
    out, cur, n = {}, "", 0
    for l in p.read_text().splitlines():
        if l.startswith(">"):
            if cur:
                out[cur] = n
            cur, n = l[1:].split()[0], 0
        else:
            n += len(l.strip())
    if cur:
        out[cur] = n
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    uid, gid = subprocess.check_output(["id", "-u"]).decode().strip(), subprocess.check_output(["id", "-g"]).decode().strip()
    rel = lambda p: str(p.relative_to(ROOT))
    hmmdb = R3 / "data/hmm/kinase.hmm"
    hmmdb.write_text((R3 / "data/hmm/PF00069.hmm").read_text() + (R3 / "data/hmm/PF07714.hmm").read_text())
    rows = []
    for name, fa in SETS.items():
        tbl = R3 / "data" / f"kinase_{name}.domtbl"
        if not tbl.exists():
            subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c",
                            f"hmmpress -f {rel(hmmdb)} >/dev/null && hmmsearch --cut_ga --domtblout {rel(tbl)} {rel(hmmdb)} {rel(fa)} >/dev/null"], check=True)
        hits = defaultdict(list)
        for l in tbl.read_text().splitlines():
            if l.startswith("#") or not l.strip():
                continue
            p = l.split()
            hits[p[0]].append((p[3], int(p[19]), int(p[20]), float(p[12])))  # model acc, env from, env to, i-Evalue
        lens = fasta_ids(fa)
        for sid, L in lens.items():
            h = hits.get(sid, [])
            rows.append({"set": name, "id": sid, "length": L, "n_kinase_domains": len(h),
                         "kinase_start": min((x[1] for x in h), default=""), "kinase_end": max((x[2] for x in h), default=""),
                         "kinase_models": ";".join(sorted({x[0] for x in h})), "architecture": "lectin+kinase" if h else "lectin_only"})
    with (OUT / "s4_architecture_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open())}
    summ = {}
    for name in SETS:
        rs = [r for r in rows if r["set"] == name]
        summ[name] = {"n": len(rs), "with_kinase": sum(1 for r in rs if r["n_kinase_domains"]), "long_gt500": sum(1 for r in rs if r["length"] > 500),
                      "long_gt500_with_kinase": sum(1 for r in rs if r["length"] > 500 and r["n_kinase_domains"])}
    bench = [r for r in rows if r["set"] == "benchmark"]
    fam_counts = defaultdict(lambda: defaultdict(int))
    for r in bench:
        fam_counts[master[r["id"]]["lectin_family"]][r["architecture"]] += 1
    summ["benchmark_by_family"] = {k: dict(v) for k, v in fam_counts.items()}
    long_no_kin = [r["id"] for r in bench if r["length"] > 500 and not r["n_kinase_domains"]]
    summ["benchmark_long_without_kinase"] = {"n": len(long_no_kin), "families": {k: sum(1 for i in long_no_kin if master[i]["lectin_family"] == k) for k in {master[i]["lectin_family"] for i in long_no_kin}}}
    (R3 / "outputs/metrics/s4_architecture_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

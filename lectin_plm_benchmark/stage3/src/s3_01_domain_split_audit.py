"""audit why domain-level 30% splits collapse, and compare candidate grouping rules.

Candidates for grouping isolated lectin domains into split units:
  stage 1   : 30% single-linkage over domain-domain edges + union of all domains of one protein (the stage 1 rule)
  A    : 30% single-linkage over domain-domain edges only (no union by protein)
  B    : protein-level groups = full-length 30% connected components (domains inherit their protein group)
  C    : stage 1 rule but 50% threshold for Jacalin-related only, 30% for all other families
  D    : stage 1 rule at 40% for every family
For each rule: clusters per family, size of the largest cluster, and the leakage check used later
(max cross-group domain identity is evaluated in s3_02 on the final splits).
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R2 = P7 / "stage3"
PROC = P7 / "data" / "processed"
OUT_T = R2 / "outputs" / "tables"
OUT_M = R2 / "outputs" / "metrics"

spec = importlib.util.spec_from_file_location("own_splits", P7 / "src" / "07_build_splits.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

LOCKED = yaml.safe_load((P7 / "configs" / "locked_hierarchy_v1.yaml").read_text(encoding="utf-8"))
ELIG = set(LOCKED["eligible_families"])


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_M.mkdir(parents=True, exist_ok=True)
    master = {r["record_id"]: r for r in csv.DictReader((PROC / "lectin_master.csv").open(encoding="utf-8"))}
    dom_ids = mod.read_fasta_ids(PROC / "lectin_domain_dedup.fasta")
    full_ids = mod.read_fasta_ids(PROC / "lectin_full_dedup.fasta")
    prot_of = {d: d.rsplit("_D", 1)[0] for d in dom_ids}
    elig_dom = sorted(d for d in dom_ids if master[prot_of[d]]["lectin_family"] in ELIG)
    fam = {d: master[prot_of[d]]["lectin_family"] for d in elig_dom}
    dom_tsv = P7 / "data" / "interim" / "mmseqs_allvsall_domain.tsv"
    full_tsv = P7 / "data" / "interim" / "mmseqs_allvsall_full.tsv"
    elig_full = sorted(r for r in full_ids if master[r]["lectin_family"] in ELIG)

    rules: dict[str, dict[str, str]] = {}
    rules["V1_30_union"] = mod.build_cc_groups_from_hits(elig_dom, dom_tsv, 30.0, extra_prot_map={d: prot_of[d] for d in elig_dom})
    rules["A_30_nounion"] = mod.build_cc_groups_from_hits(elig_dom, dom_tsv, 30.0)
    full_cc = mod.build_cc_groups_from_hits(elig_full, full_tsv, 30.0)
    rules["B_protein_full30"] = {d: full_cc.get(prot_of[d], f"CC_{prot_of[d]}") for d in elig_dom}
    # C: Jacalin at 50, others at 30
    g30 = rules["V1_30_union"]
    g50 = mod.build_cc_groups_from_hits(elig_dom, dom_tsv, 50.0, extra_prot_map={d: prot_of[d] for d in elig_dom})
    rules["C_jacalin50_others30"] = {d: (g50[d] if fam[d] == "Jacalin-related" else g30[d]) for d in elig_dom}
    rules["D_40_union"] = mod.build_cc_groups_from_hits(elig_dom, dom_tsv, 40.0, extra_prot_map={d: prot_of[d] for d in elig_dom})

    rows = []
    summ = {}
    for name, gm in rules.items():
        per_fam = defaultdict(Counter)
        for d, g in gm.items():
            per_fam[fam[d]][g] += 1
        total_clusters = len(set(gm.values()))
        summ[name] = {"n_domains": len(gm), "n_clusters": total_clusters}
        for f, c in sorted(per_fam.items()):
            n = sum(c.values())
            rows.append(
                {
                    "rule": name,
                    "family": f,
                    "n_domains": n,
                    "n_clusters": len(c),
                    "largest_cluster": max(c.values()),
                    "largest_cluster_frac": round(max(c.values()) / n, 4),
                }
            )
    with (OUT_T / "s3_domain_grouping_rules.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT_M / "s3_domain_grouping_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(r)
    print(summ)


if __name__ == "__main__":
    main()

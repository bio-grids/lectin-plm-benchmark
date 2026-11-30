"""Build leakage-aware repeated homology-cluster-disjoint splits, random comparator, Task 0, and LOFO splits."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
STUDY_CFG = yaml.safe_load((P7 / "configs" / "study.yaml").read_text(encoding="utf-8"))
LOCKED_HIER = yaml.safe_load((P7 / "configs" / "locked_hierarchy_v1.yaml").read_text(encoding="utf-8"))

PROC_DIR = P7 / "data" / "processed"
CLUSTER_DIR = PROC_DIR / "clusters"
SPLIT_DIR = PROC_DIR / "frozen_splits"

SEEDS = STUDY_CFG["splits"]["random_seeds"]
ELIGIBLE_FAMILIES = set(LOCKED_HIER["eligible_families"])


def read_fasta_ids(path: Path) -> list[str]:
    ids: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            ids.append(line[1:].strip().split()[0])
    return ids


def load_cluster_map(tsv_path: Path) -> dict[str, str]:
    mem_to_rep: dict[str, str] = {}
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                mem_to_rep[parts[1]] = parts[0]
    return mem_to_rep


def build_cc_groups_from_hits(
    items: list[str],
    hits_tsv: Path,
    threshold_pct: float,
    cov_min: float = 0.80,
    extra_prot_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Strict single-linkage connected components over mmseqs all-vs-all edges >= threshold_pct & cov >= 0.80."""
    item_set = set(items)
    parent: dict[str, str] = {x: x for x in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if extra_prot_map is not None:
        by_prot: dict[str, list[str]] = defaultdict(list)
        for x in items:
            by_prot[extra_prot_map[x]].append(x)
        for grp in by_prot.values():
            for m in grp[1:]:
                union(grp[0], m)

    with hits_tsv.open("r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            q, t = p[0], p[1]
            if q == t or q not in item_set or t not in item_set:
                continue
            pid = float(p[2])
            if pid <= 1.0:
                pid *= 100.0
            qc, tc = float(p[4]), float(p[5])
            if pid >= threshold_pct and qc >= cov_min and tc >= cov_min:
                union(q, t)

    return {x: f"CC_{find(x)}" for x in items}


def assign_group_splits(
    item_to_label: dict[str, str],
    item_to_group: dict[str, str],
    seed: int,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    # Determine dominant label per group
    group_items: dict[str, list[str]] = defaultdict(list)
    for item in sorted(item_to_label.keys()):
        group_items[item_to_group[item]].append(item)

    label_groups: dict[str, list[str]] = defaultdict(list)
    for grp, items in sorted(group_items.items()):
        # Majority label in group
        counts: dict[str, int] = defaultdict(int)
        for it in items:
            counts[item_to_label[it]] += 1
        dom_lbl = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        label_groups[dom_lbl].append(grp)

    grp_split: dict[str, str] = {}
    for lbl, grps in sorted(label_groups.items()):
        grps_shuf = list(grps)
        rng.shuffle(grps_shuf)
        n = len(grps_shuf)
        if n >= 3:
            n_val = max(1, round(n * 0.20))
            n_test = max(1, round(n * 0.20))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
        elif n == 2:
            n_train, n_val, n_test = 1, 0, 1
        else:
            n_train, n_val, n_test = 1, 0, 0

        for g in grps_shuf[:n_train]:
            grp_split[g] = "train"
        for g in grps_shuf[n_train : n_train + n_val]:
            grp_split[g] = "val"
        for g in grps_shuf[n_train + n_val :]:
            grp_split[g] = "test"

    rows: list[dict[str, str]] = []
    for item in sorted(item_to_label.keys()):
        grp = item_to_group[item]
        rows.append(
            {
                "id": item,
                "label": item_to_label[item],
                "cluster_id": grp,
                "split": grp_split[grp],
            }
        )
    return rows


def write_split_csv(path: Path, rows: list[dict[str, str]]) -> dict[str, int]:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label", "cluster_id", "split"])
        w.writeheader()
        w.writerows(rows)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["split"]] += 1
    return dict(counts)


def main() -> None:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    full_dedup_ids = read_fasta_ids(PROC_DIR / "lectin_full_dedup.fasta")
    dom_dedup_ids = read_fasta_ids(PROC_DIR / "lectin_domain_dedup.fasta")
    neg_ids = read_fasta_ids(PROC_DIR / "hard_negatives.fasta")

    elig_full_labels = {
        rid: master[rid]["lectin_family"]
        for rid in full_dedup_ids
        if master[rid]["lectin_family"] in ELIGIBLE_FAMILIES
    }
    elig_dom_prot = {did: did.rsplit("_D", 1)[0] for did in dom_dedup_ids if master[did.rsplit("_D", 1)[0]]["lectin_family"] in ELIGIBLE_FAMILIES}
    elig_dom_labels = {did: master[elig_dom_prot[did]]["lectin_family"] for did in elig_dom_prot}

    gate_labels = {rid: "1" for rid in full_dedup_ids}
    for nid in neg_ids:
        gate_labels[nid] = "0"

    summary: dict[str, dict[str, dict[str, int]]] = {}

    full_hits_tsv = PROC_DIR.parent / "interim" / "mmseqs_allvsall_full.tsv"
    dom_hits_tsv = PROC_DIR.parent / "interim" / "mmseqs_allvsall_domain.tsv"
    elig_full_list = sorted(elig_full_labels.keys())

    # 1. Full-length connected-component cluster-disjoint splits (30/50/70/90%)
    for pct in (30, 50, 70, 90):
        grp_map = build_cc_groups_from_hits(elig_full_list, full_hits_tsv, float(pct))
        summary[f"full_{pct}pct"] = {}
        for seed in SEEDS:
            rows = assign_group_splits(elig_full_labels, grp_map, seed)
            summary[f"full_{pct}pct"][str(seed)] = write_split_csv(SPLIT_DIR / f"full_{pct}pct_seed{seed}.csv", rows)

    # 2. Domain-level 30% connected-component cluster-disjoint splits (protein + 30% CC)
    dom_grp_map = build_cc_groups_from_hits(sorted(elig_dom_labels.keys()), dom_hits_tsv, 30.0, extra_prot_map=elig_dom_prot)
    summary["domain_30pct"] = {}
    for seed in SEEDS:
        rows = assign_group_splits(elig_dom_labels, dom_grp_map, seed)
        summary["domain_30pct"][str(seed)] = write_split_csv(SPLIT_DIR / f"domain_30pct_seed{seed}.csv", rows)

    # 3. Random split comparator
    rand_grp_map = {rid: rid for rid in elig_full_labels}
    summary["full_random"] = {}
    for seed in SEEDS:
        rows = assign_group_splits(elig_full_labels, rand_grp_map, seed)
        summary["full_random"][str(seed)] = write_split_csv(SPLIT_DIR / f"full_random_seed{seed}.csv", rows)

    # 4. Task 0 (lectin vs non-lectin) 30% cluster-disjoint splits
    gate_cl_30 = load_cluster_map(CLUSTER_DIR / "clusters_gate_30_cluster.tsv")
    gate_grp_map = {tid: gate_cl_30[tid] for tid in gate_labels}
    summary["gate_30pct"] = {}
    for seed in SEEDS:
        rows = assign_group_splits(gate_labels, gate_grp_map, seed)
        summary["gate_30pct"][str(seed)] = write_split_csv(SPLIT_DIR / f"gate_30pct_seed{seed}.csv", rows)

    # 5. Open-set Leave-One-Family-Out (LOFO) splits
    full_cc_30 = build_cc_groups_from_hits(elig_full_list, full_hits_tsv, 30.0)
    summary["lofo"] = {}
    for heldout_fam in sorted(ELIGIBLE_FAMILIES):
        slug = heldout_fam.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "").replace("-", "_")
        in_dist = {rid: lbl for rid, lbl in elig_full_labels.items() if lbl != heldout_fam}
        in_grp = {rid: full_cc_30[rid] for rid in in_dist}
        rows = assign_group_splits(in_dist, in_grp, 42)
        # Map test -> val for in-distribution, and add heldout_fam as ood_test
        for r in rows:
            if r["split"] == "test":
                r["split"] = "val"
        for rid, lbl in sorted(elig_full_labels.items()):
            if lbl == heldout_fam:
                rows.append({"id": rid, "label": lbl, "cluster_id": full_cc_30[rid], "split": "ood_test"})
        summary["lofo"][slug] = write_split_csv(SPLIT_DIR / f"lofo_{slug}.csv", rows)

    # 6. Below-floor plant lectin families as open-set OOD
    full_cl_30 = load_cluster_map(CLUSTER_DIR / "clusters_full_30_cluster.tsv")
    below_rows = [
        {"id": rid, "label": master[rid]["lectin_family"], "cluster_id": full_cl_30[rid], "split": "ood_below_floor"}
        for rid in full_dedup_ids
        if master[rid]["lectin_family"] not in ELIGIBLE_FAMILIES
    ]
    summary["ood_below_floor"] = write_split_csv(SPLIT_DIR / "ood_below_floor_families.csv", below_rows)

    (SPLIT_DIR / "splits_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eligible_full": len(elig_full_labels), "eligible_dom": len(elig_dom_labels), "gate": len(gate_labels), "ood_below_floor": len(below_rows)}, indent=2))


if __name__ == "__main__":
    main()

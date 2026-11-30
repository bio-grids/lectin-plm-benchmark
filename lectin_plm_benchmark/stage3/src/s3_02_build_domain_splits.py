"""build repaired domain-level splits, audit leakage, and compute nearest-train identity per test domain.

Findings from s3_01: at 30% single-linkage the stage 1 domain level has only 14 clusters (most families are one giant
cluster) because domains of one family are broadly homologous. Cluster-disjoint at 30% is therefore not
achievable at the domain level with enough clusters. stage 3 reports two complementary designs:

  domainP  (primary stage 3)   : split unit = protein group (full-length 30% connected component); all domains of those
                            proteins stay together. Leakage is NOT zero at the domain level, so it is measured:
                            every test domain gets its nearest-train-domain identity, and results are reported
                            by identity stratum (a continuous remote-homology curve instead of one threshold).
  domainJ  (sensitivity)  : stage 1 rule, but Jacalin-related at 50% (others 30%).
  domain_strict30 (stage 1)    : kept unchanged for comparison (14 clusters).
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R2 = P7 / "stage3"
PROC = P7 / "data" / "processed"
OUT_T = R2 / "outputs" / "tables"
OUT_M = R2 / "outputs" / "metrics"
SPLITS = R2 / "data" / "frozen_splits"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

spec = importlib.util.spec_from_file_location("own_splits", P7 / "src" / "07_build_splits.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ELIG = set(yaml.safe_load((P7 / "configs" / "locked_hierarchy_v1.yaml").read_text(encoding="utf-8"))["eligible_families"])

BINS = [(0, 30), (30, 40), (40, 50), (50, 70), (70, 101)]


def load_best_identity(tsv: Path, ids: set[str]) -> dict[str, dict[str, float]]:
    """Return pid (percent) for every directed hit with qcov, tcov >= 0.8."""
    best: dict[str, dict[str, float]] = defaultdict(dict)
    for line in tsv.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) < 6:
            continue
        q, t = p[0], p[1]
        if q == t or q not in ids or t not in ids:
            continue
        pid = float(p[2])
        if pid <= 1.0:
            pid *= 100.0
        if float(p[4]) >= 0.8 and float(p[5]) >= 0.8:
            if pid > best[q].get(t, -1.0):
                best[q][t] = pid
    return best


def bin_label(x: float) -> str:
    for lo, hi in BINS:
        if lo <= x < hi:
            return f"{lo}-{min(hi,100)}%"
    return "70-100%"


def main() -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_M.mkdir(parents=True, exist_ok=True)
    master = {r["record_id"]: r for r in csv.DictReader((PROC / "lectin_master.csv").open(encoding="utf-8"))}
    dom_ids = mod.read_fasta_ids(PROC / "lectin_domain_dedup.fasta")
    full_ids = mod.read_fasta_ids(PROC / "lectin_full_dedup.fasta")
    prot_of = {d: d.rsplit("_D", 1)[0] for d in dom_ids}
    elig_dom = sorted(d for d in dom_ids if master[prot_of[d]]["lectin_family"] in ELIG)
    labels = {d: master[prot_of[d]]["lectin_family"] for d in elig_dom}
    dom_tsv = P7 / "data" / "interim" / "mmseqs_allvsall_domain.tsv"
    full_tsv = P7 / "data" / "interim" / "mmseqs_allvsall_full.tsv"
    elig_full = sorted(r for r in full_ids if master[r]["lectin_family"] in ELIG)

    full_cc = mod.build_cc_groups_from_hits(elig_full, full_tsv, 30.0)
    group_P = {d: full_cc.get(prot_of[d], f"CC_{prot_of[d]}") for d in elig_dom}
    g30 = mod.build_cc_groups_from_hits(elig_dom, dom_tsv, 30.0, extra_prot_map={d: prot_of[d] for d in elig_dom})
    g50 = mod.build_cc_groups_from_hits(elig_dom, dom_tsv, 50.0, extra_prot_map={d: prot_of[d] for d in elig_dom})
    group_J = {d: (g50[d] if labels[d] == "Jacalin-related" else g30[d]) for d in elig_dom}

    best = load_best_identity(dom_tsv, set(elig_dom))
    audit_rows = []
    strata_rows = []
    for name, gm in (("domainP", group_P), ("domainJ", group_J)):
        for seed in SEEDS:
            rows = mod.assign_group_splits(labels, gm, seed)
            path = SPLITS / f"{name}_seed{seed}.csv"
            mod.write_split_csv(path, rows)
            split = {r["id"]: r["split"] for r in rows}
            cl = {r["id"]: r["cluster_id"] for r in rows}
            tr = {d for d, s in split.items() if s == "train"}
            n_leak30 = 0
            max_cross = 0.0
            for d, s in split.items():
                if s not in ("val", "test"):
                    continue
                cands = [pid for t, pid in best.get(d, {}).items() if t in tr]
                nn = max(cands) if cands else 0.0
                if s == "test":
                    strata_rows.append(
                        {
                            "rule": name,
                            "seed": seed,
                            "id": d,
                            "label": labels[d],
                            "cluster_id": cl[d],
                            "nearest_train_identity": round(nn, 2),
                            "identity_bin": bin_label(nn),
                        }
                    )
                    max_cross = max(max_cross, nn)
                    if nn >= 30.0:
                        n_leak30 += 1
            n_test = sum(1 for s in split.values() if s == "test")
            audit_rows.append(
                {
                    "rule": name,
                    "seed": seed,
                    "n_train": len(tr),
                    "n_test": n_test,
                    "n_test_clusters": len({cl[d] for d, s in split.items() if s == "test"}),
                    "test_domains_with_train_identity_ge30": n_leak30,
                    "frac_test_ge30": round(n_leak30 / max(1, n_test), 4),
                    "max_test_train_identity": round(max_cross, 2),
                }
            )

    with (OUT_T / "s3_domain_split_leakage_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)
    with (OUT_T / "s3_domain_nearest_train_identity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(strata_rows[0].keys()))
        w.writeheader()
        w.writerows(strata_rows)

    summ = {}
    for name in ("domainP", "domainJ"):
        rs = [r for r in audit_rows if r["rule"] == name]
        summ[name] = {
            "n_clusters": len(set((group_P if name == "domainP" else group_J).values())),
            "mean_frac_test_ge30": round(sum(r["frac_test_ge30"] for r in rs) / len(rs), 4),
            "mean_test_clusters": round(sum(r["n_test_clusters"] for r in rs) / len(rs), 2),
        }
        bins: dict[str, int] = defaultdict(int)
        for r in strata_rows:
            if r["rule"] == name:
                bins[r["identity_bin"]] += 1
        summ[name]["identity_bin_counts"] = dict(bins)
    (OUT_M / "s3_domain_split_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

"""Phase A checks for the BMC submission: (1) cluster counts by definition, (2) unique-protein and cluster-weighted sensitivity of the full-length comparison,
(3) paired full-length against lectin-region accuracy on identical external accessions. Run this file with python inside the analysis container (firesimulations/md-analysis:2.11.0-r1), with the project root mounted as the working directory."""
from __future__ import annotations
import csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "stage6/outputs"
AF = ROOT / "submission"; PROC = ROOT / "data/processed"
FAMILIES = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
MARGIN, NBOOT = 0.02, 2000

def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def cluster_reconciliation() -> list[dict]:
    master = {r["record_id"]: r["lectin_family"] for r in csv.DictReader((PROC / "lectin_master.csv").open(encoding="utf-8"))}
    greedy = {}
    for line in (PROC / "clusters/clusters_full_30_cluster.tsv").read_text().splitlines():
        rep, mem = line.split("\t")[:2]; greedy[mem] = rep
    linked = {r["id"]: r["cluster_id"] for r in csv.DictReader((PROC / "frozen_splits/full_30pct_seed42.csv").open(encoding="utf-8"))}
    rows = []
    for fam in FAMILIES:
        ids = [i for i in greedy if master.get(i) == fam]
        g, s = len({greedy[i] for i in ids}), len({linked[i] for i in ids if i in linked})
        rows.append({"family": fam, "sequences": len(ids), "clusters_greedy_mmseqs": g, "clusters_single_linkage": s,
                     "floor_met_greedy": len(ids) >= 20 and g >= 5, "floor_met_single_linkage": len(ids) >= 20 and s >= 5})
    return rows

def f1_from_counts(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0).mean(axis=-1)

def cluster_draws(n_clusters: int) -> np.ndarray:
    """Cluster resamples with the generator, seed and draw order of the primary analysis (seed 42; one draw of all clusters per resample)."""
    idx = np.random.default_rng(42).integers(0, n_clusters, size=(NBOOT, n_clusters))
    return np.stack([np.bincount(r, minlength=n_clusters) for r in idx]).astype(float)

def dimensions(lo: float, hi: float) -> dict:
    """Two separate readings of one interval: against zero, and against the +-0.02 margin."""
    zero = "ESM-2 higher" if lo > 0 else "ESM-2 lower" if hi < 0 else "inconclusive"
    margin = "equivalent" if (lo >= -MARGIN and hi <= MARGIN) else "non-inferior" if lo >= -MARGIN else "not established"
    return {"difference_from_zero": zero, "margin": margin}

def three_family() -> list[dict]:
    """Full-length comparison scored on the three families that meet the planned floor under single-linkage clusters (legume L-type left out of the scoring; models were not retrained)."""
    fams = [f for f in FAMILIES if f != "Legume lectin (L-type)"]
    rows = [r for r in csv.DictReader((AF / "Additional_file_3_held_out_predictions.csv").open(encoding="utf-8")) if r["split_design"] == "full_30pct" and r["true_label"] in fams]
    models = sorted({r["model"] for r in rows}); clusters = sorted({r["cluster_id"] for r in rows}); cidx = {c: i for i, c in enumerate(clusters)}; draws = cluster_draws(len(clusters)); mats = {}
    for m in models:
        M = np.zeros((len(clusters), 3, len(fams)))
        for r in (x for x in rows if x["model"] == m):
            c = cidx[r["cluster_id"]]
            for j, fam in enumerate(fams):
                t, p = r["true_label"] == fam, r["predicted_label"] == fam
                M[c, 0, j] += t and p; M[c, 1, j] += p and not t; M[c, 2, j] += t and not p
        mats[m] = M
    sc = lambda M, d=None: f1_from_counts(*(lambda S: (S[..., 0, :], S[..., 1, :], S[..., 2, :]))(M.sum(axis=0) if d is None else np.tensordot(d, M, axes=(1, 0))))
    ref, out = "esm2_650m_LogReg", []
    for m in models:
        d = sc(mats[ref], draws) - sc(mats[m], draws); lo, hi = np.percentile(d, [2.5, 97.5])
        out.append({"comparator": m, "macro_f1_esm2_650m": round(float(sc(mats[ref])), 4), "macro_f1_comparator": round(float(sc(mats[m])), 4), "difference": round(float(sc(mats[ref]) - sc(mats[m])), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                    **dimensions(lo, hi), "clusters": len(clusters), "test_predictions": sum(1 for x in rows if x["model"] == m)})
    return [r for r in out if r["comparator"] != ref]

def weighting_sensitivity() -> tuple[list[dict], dict]:
    rows = [r for r in csv.DictReader((AF / "Additional_file_3_held_out_predictions.csv").open(encoding="utf-8")) if r["split_design"] == "full_30pct"]
    models = sorted({r["model"] for r in rows}); key = lambda r: (r["seed"], r["record_id"])
    by_model = {m: {key(r): r for r in rows if r["model"] == m} for m in models}
    keys = sorted(by_model[models[0]]); assert all(sorted(v) == keys for v in by_model.values())
    first = by_model[models[0]]
    prot_n = defaultdict(int); clus_n = defaultdict(int)
    for k in keys: prot_n[k[1]] += 1; clus_n[first[k]["cluster_id"]] += 1
    clusters = sorted(clus_n); cidx = {c: i for i, c in enumerate(clusters)}
    schemes = {"as_reported": lambda k: 1.0, "per_protein": lambda k: 1 / prot_n[k[1]], "per_cluster": lambda k: 1 / clus_n[first[k]["cluster_id"]]}
    draws = cluster_draws(len(clusters))
    mats = {}
    for sch, wf in schemes.items():
        for m in models:
            M = np.zeros((len(clusters), 3, 4))
            for k in keys:
                r = by_model[m][k]; w = wf(k); c = cidx[r["cluster_id"]]
                for j, fam in enumerate(FAMILIES):
                    t, p = r["true_label"] == fam, r["predicted_label"] == fam
                    M[c, 0, j] += w * (t and p); M[c, 1, j] += w * (p and not t); M[c, 2, j] += w * (t and not p)
            mats[(sch, m)] = M
    def score(M, d=None):
        S = M.sum(axis=0) if d is None else np.tensordot(d, M, axes=(1, 0))
        return f1_from_counts(S[..., 0, :], S[..., 1, :], S[..., 2, :])
    ref, out, pts = "esm2_650m_LogReg", [], []
    for sch in schemes:
        for m in models:
            pts.append({"weighting": sch, "model": m, "macro_f1": round(float(score(mats[(sch, m)])), 4)})
        for m in models:
            if m == ref: continue
            d = score(mats[(sch, ref)], draws) - score(mats[(sch, m)], draws); lo, hi = np.percentile(d, [2.5, 97.5])
            diff = float(score(mats[(sch, ref)]) - score(mats[(sch, m)]))
            out.append({"weighting": sch, "comparator": m, "difference_esm2_minus_comparator": round(diff, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), **dimensions(lo, hi)})
    meta = {"prediction_rows_per_model": len(keys), "unique_proteins": len(prot_n), "clusters": len(clusters)}
    write(OUT / "tables/s6_weighted_macro_f1.csv", pts)
    return out, meta

def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

def external_paired() -> list[dict]:
    rows = list(csv.DictReader((AF / "Additional_file_5_clade_ablation_predictions.csv").open(encoding="utf-8")))
    full_ids = {r["record_id"] for r in rows if r["input"] == "full"}
    kd = {}
    kp = OUT / "tables/s6_kdel_predictions.csv"
    if kp.exists():
        for r in csv.DictReader(kp.open(encoding="utf-8")): kd[(r["train"], r["arm"], r["id"])] = r["pred"] == r["truth"]
    rng = np.random.default_rng(42); out = []
    for ts in ["both", "L", "G", "none"]:
        for arm in ["ESM2_650M", "MMseqs2_1NN", "HMMER3"]:
            for rk in ["all", "L-type", "G-type"]:
                sel = [r for r in rows if r["training_set"] == ts and r["arm"] == arm and (rk == "all" or r["receptor_kinase_type"] == rk)]
                f = {r["record_id"]: r["predicted_label"] == r["true_label"] for r in sel if r["input"] == "full"}
                g = {r["record_id"]: r["predicted_label"] == r["true_label"] for r in sel if r["input"] == "region"}
                ids = sorted(set(f) & set(g)); a = np.array([f[i] for i in ids], float); b = np.array([g[i] for i in ids], float)
                idx = rng.integers(0, len(ids), size=(NBOOT, len(ids))); d = (b[idx] - a[idx]).mean(axis=1); lo, hi = np.percentile(d, [2.5, 97.5])
                extra = {}
                if kd:
                    k = np.array([kd[(ts, arm, i)] for i in ids], float); dk = (k[idx] - a[idx]).mean(axis=1); klo, khi = np.percentile(dk, [2.5, 97.5])
                    allk = [v for (t_, a_, i_), v in kd.items() if t_ == ts and a_ == arm and (rk == "all" or i_.startswith(rk))]
                    extra = {"acc_kdel_common": round(float(k.mean()), 4), "acc_kdel_all": round(float(np.mean(allk)), 4), "difference_kdel": round(float(k.mean() - a.mean()), 4), "ci_low_kdel": round(float(klo), 4), "ci_high_kdel": round(float(khi), 4)}
                out.append({"training_set": ts, "arm": arm, "receptor_kinase_type": rk, "n_common": len(ids), "n_region_total": len(g),
                            "acc_full_common": round(float(a.mean()), 4), "acc_region_common": round(float(b.mean()), 4), "acc_region_all": round(float(np.mean(list(g.values()))), 4),
                            "difference": round(float(b.mean() - a.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                            "region_right_full_wrong": int(((b == 1) & (a == 0)).sum()), "full_right_region_wrong": int(((b == 0) & (a == 1)).sum()),
                            "mcnemar_exact_p": mcnemar_exact(int(((b == 1) & (a == 0)).sum()), int(((b == 0) & (a == 1)).sum())), **extra})
    assert len(full_ids) == 336
    return out

def domain_identity_pooled() -> list[dict]:
    nn = list(csv.DictReader((ROOT / "stage3/outputs/tables/s3_domain_nearest_train_identity.csv").open(encoding="utf-8")))
    out = []
    for rule in ("domainJ", "domainP"):
        v = [float(r["nearest_train_identity"]) for r in nn if r["rule"] == rule]
        per = defaultdict(list)
        for r in nn:
            if r["rule"] == rule: per[r["seed"]].append(float(r["nearest_train_identity"]) >= 30)
        out.append({"design": rule, "test_domain_instances": len(v), "fraction_below_30": round(sum(x < 30 for x in v) / len(v), 4), "fraction_at_least_30": round(sum(x >= 30 for x in v) / len(v), 4),
                    "mean_per_seed_fraction_at_least_30": round(sum(sum(x) / len(x) for x in per.values()) / len(per), 4)})
    return out

def main() -> None:
    rec = cluster_reconciliation(); write(OUT / "tables/s6_cluster_reconciliation.csv", rec)
    sens, meta = weighting_sensitivity(); write(OUT / "tables/s6_weighting_sensitivity.csv", sens); write(OUT / "tables/s6_three_family.csv", three_family())
    ext = external_paired(); write(OUT / "tables/s6_external_paired_common.csv", ext)
    write(OUT / "tables/s6_domain_identity_pooled.csv", domain_identity_pooled())
    (OUT / "metrics/s6_phase_a.json").write_text(json.dumps({"counts": meta, "bootstrap": NBOOT, "margin": MARGIN}, indent=1) + "\n")
    print(json.dumps(meta)); [print(r) for r in rec]
if __name__ == "__main__": main()

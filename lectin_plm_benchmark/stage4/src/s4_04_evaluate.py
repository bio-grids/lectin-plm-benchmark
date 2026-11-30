"""localization, stratified re-evaluation, intervention test, two-stage rule, cluster counts.

Run in the ESM container after s4_03 (variants + train-only searches).
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2, R3 = P7 / "stage2" / "outputs", P7 / "stage3" / "outputs", P7 / "stage4"
OUT_T, OUT_M = R3 / "outputs/tables", R3 / "outputs/metrics"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
SLUG = {"gna_like": FAMS[0], "hevein": FAMS[1], "jacalin": FAMS[2], "legume_l": FAMS[3]}
LEG, GNA = FAMS[3], FAMS[0]
VARIANTS = ["orig", "a", "b", "c", "b_ctrl", "c_ctrl"]


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_fasta(p: Path) -> dict[str, str]:
    d, cur, buf = {}, "", []
    for l in p.read_text().splitlines():
        if l.startswith(">"):
            if cur:
                d[cur] = "".join(buf)
            cur, buf = l[1:].split()[0], []
        elif l.strip():
            buf.append(l.strip())
    if cur:
        d[cur] = "".join(buf)
    return d


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open())}
    arch = {r["id"]: r for r in csv.DictReader((OUT_T / "s4_architecture_table.csv").open()) if r["set"] == "benchmark"}
    meta = {r["id"]: r for r in csv.DictReader((OUT_T / "s4_variant_meta.csv").open())}
    variants = read_fasta(R3 / "data/variants.fasta")
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text())
    idx = {s: i for i, s in enumerate(ids)}
    E = load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    clus = {r["id"]: r["cluster_id"] for r in csv.DictReader((P7 / "data/processed/frozen_splits/full_30pct_seed42.csv").open())}

    # ---- embeddings of variants
    cache = R3 / "data/variant_embeddings.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        vemb = dict(zip(z["ids"].tolist(), z["emb"]))
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
        esm = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", dtype=torch.float16).to(dev).eval()
        vemb = {}
        keys = sorted(variants, key=lambda k: len(variants[k]))
        for k in keys:
            enc = tok(variants[k][:1022], return_tensors="pt").to(dev)
            with torch.no_grad():
                h = esm(**enc).last_hidden_state[0].float().mean(0).cpu().numpy()
            vemb[k] = h
        np.savez_compressed(cache, ids=np.array(list(vemb.keys())), emb=np.vstack(list(vemb.values())))
        del esm
    # sanity: recomputed orig embedding vs stored
    cs = [float(np.dot(vemb[f"{i}|orig"], E[idx[i]]) / (np.linalg.norm(vemb[f"{i}|orig"]) * np.linalg.norm(E[idx[i]]))) for i in meta]
    min_cos = min(cs)

    # ---- tuned thresholds from stage 1 and slug map
    all_preds = json.loads((P7 / "data/interim/t13_33_work/all_preds.json").read_text())
    tuned = {}
    for r in all_preds:
        if r["regime"] == "full_30pct":
            tuned[(r["model"], int(r["seed"]))] = float(r["tuned_param"].split("<=")[1])

    preds: list[dict] = []
    loc_rows: list[dict] = []
    for seed in SEEDS:
        sd = R3 / "data" / f"search_s{seed}"
        rows = list(csv.DictReader((P7 / f"data/processed/frozen_splits/full_30pct_seed{seed}.csv").open()))
        tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
        va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
        te = {r["id"]: r["label"] for r in rows if r["split"] == "test"}
        qids = [i for i in meta if i in te]
        if not qids or not (sd / "hmm.domtbl").exists():
            continue
        trm = dict(tr)
        sc = StandardScaler().fit(E[[idx[i] for i, _ in tr]])
        best, bf = None, -1.0
        for c in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(E[[idx[i] for i, _ in tr]]), [y for _, y in tr])
            f = float(f1_score([y for _, y in va], clf.predict(sc.transform(E[[idx[i] for i, _ in va]])), labels=FAMS, average="macro", zero_division=0))
            if f > bf:
                bf, best = f, clf
        mm1, mmi, hm = defaultdict(list), defaultdict(list), defaultdict(list)
        for l in (sd / "mm1.tsv").read_text().splitlines():
            p = l.split("\t")
            mm1[p[0]].append((float(p[3]), p[1], float(p[2]), int(p[5]), int(p[6]), int(p[7]), float(p[4])))
        for l in (sd / "mmiter.tsv").read_text().splitlines():
            p = l.split("\t")
            mmi[p[0]].append((float(p[3]), float(p[2]), p[1]))
        for l in (sd / "hmm.domtbl").read_text().splitlines():
            if l.startswith("#") or not l.strip():
                continue
            p = l.split()
            hm[p[0]].append((float(p[7]), float(p[6]), p[3], int(p[19]), int(p[20])))  # score, E, hmm, env from/to
        e_h, e_i = tuned.get(("HMMER3_train_only", seed), 1e-3), tuned.get(("MMseqs2_iter3", seed), 1e-3)
        for k in variants:
            i, v = k.split("|")
            if i not in te or i not in meta:
                continue
            vname = v.rstrip("123") if v.startswith(("b_ctrl", "c_ctrl")) else v
            yt = te[i]
            esm_p = str(best.predict(sc.transform(vemb[k][None, :]))[0])
            h1 = max(mm1[k], default=None)
            p1 = trm[h1[1]] if h1 else "__ABSTAIN__"
            hi = [h for h in mmi[k] if h[1] <= e_i]
            pi = trm[max(hi)[2]] if hi else "__ABSTAIN__"
            hh = [h for h in hm[k] if h[1] <= e_h and h[2] in SLUG]
            ph = SLUG[max(hh)[2]] if hh else "__ABSTAIN__"
            for arm, p in (("ESM2_650M", esm_p), ("MMseqs2_1NN", p1), ("iterative_MMseqs2", pi), ("HMMER3", ph)):
                preds.append({"seed": seed, "id": i, "cluster": clus[i], "true": yt, "variant": vname, "variant_full": v, "arm": arm, "pred": p})
            if v == "orig":
                m = meta[i]
                ks, ke, ls, le = int(m["kinase_start"]), int(m["kinase_end"]), int(m["lectin_start"]), int(m["lectin_end"])
                cross = [h for h in mm1[k] if master[h[1]]["lectin_family"] != yt] if False else [h for h in mm1[k] if trm[h[1]] != yt]
                for kind, h in (("best_overall", h1), ("best_cross_family", max(cross, default=None))):
                    if h:
                        qs, qe = h[3], h[4]
                        a = max(0, min(qe, ke) - max(qs, ks) + 1)
                        b = max(0, min(qe, le) - max(qs, ls) + 1)
                        loc_rows.append({"seed": seed, "id": i, "family": yt, "tool": "MMseqs2", "hit_kind": kind, "target_family": trm[h[1]], "identity": round(h[2], 1),
                                         "aligned_len": qe - qs + 1, "in_kinase": a, "in_lectin": b, "frac_kinase": round(a / (qe - qs + 1), 3), "frac_lectin": round(b / (qe - qs + 1), 3)})
                if hm[k]:
                    h = max(hm[k])
                    a = max(0, min(h[4], ke) - max(h[3], ks) + 1)
                    b = max(0, min(h[4], le) - max(h[3], ls) + 1)
                    loc_rows.append({"seed": seed, "id": i, "family": yt, "tool": "HMMER3", "hit_kind": "best_overall", "target_family": SLUG.get(h[2], h[2]), "identity": "",
                                     "aligned_len": h[4] - h[3] + 1, "in_kinase": a, "in_lectin": b, "frac_kinase": round(a / (h[4] - h[3] + 1), 3), "frac_lectin": round(b / (h[4] - h[3] + 1), 3)})

    def wcsv(name: str, rows_: list[dict]) -> None:
        with (OUT_T / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
            w.writeheader()
            w.writerows(rows_)

    wcsv("s4_intervention_predictions.csv", preds)
    wcsv("s4_alignment_localization.csv", loc_rows)

    # ---- localization summary
    def med(x):
        return float(np.median(x)) if x else float("nan")

    loc_sum = {}
    for fam in (LEG, GNA):
        for tool, kind in (("MMseqs2", "best_overall"), ("MMseqs2", "best_cross_family"), ("HMMER3", "best_overall")):
            rs = [r for r in loc_rows if r["family"] == fam and r["tool"] == tool and r["hit_kind"] == kind]
            tot = sum(r["aligned_len"] for r in rs)
            loc_sum[f"{fam}|{tool}|{kind}"] = {"n_alignments": len(rs), "n_sequences": len({r['id'] for r in rs}), "aligned_residues_in_kinase_frac": round(sum(r["in_kinase"] for r in rs) / tot, 3) if tot else None,
                                                  "aligned_residues_in_lectin_frac": round(sum(r["in_lectin"] for r in rs) / tot, 3) if tot else None, "median_identity": med([r["identity"] for r in rs if r["identity"] != ""])}

    # ---- intervention summary
    def acc(arm: str, variant: str, fam: str):
        rs = [p for p in preds if p["arm"] == arm and p["variant"] == variant and p["true"] == fam]
        k = sum(p["pred"] == p["true"] for p in rs)
        lo, hi = wilson(k, len(rs))
        calls_gna = sum(p["pred"] == GNA for p in rs)
        return {"n": len(rs), "n_sequences": len({p['id'] for p in rs}), "n_clusters": len({p['cluster'] for p in rs}), "accuracy": round(k / len(rs), 3) if rs else None,
                "wilson_lo": round(lo, 3), "wilson_hi": round(hi, 3), "frac_calls_GNA": round(calls_gna / len(rs), 3) if rs else None, "abstain": sum(p["pred"] == "__ABSTAIN__" for p in rs)}

    rows_i = []
    for fam in (LEG, GNA):
        for arm in ("ESM2_650M", "MMseqs2_1NN", "HMMER3", "iterative_MMseqs2"):
            for v in VARIANTS:
                rows_i.append({"subject": fam, "arm": arm, "variant": v, **acc(arm, v, fam)})
    wcsv("s4_intervention_summary.csv", rows_i)
    A = {(r["subject"], r["arm"], r["variant"]): r for r in rows_i}
    core = ("ESM2_650M", "MMseqs2_1NN", "HMMER3")
    ok_a = all(A[(LEG, m, "a")]["accuracy"] is not None and A[(LEG, m, "a")]["accuracy"] >= 0.80 for m in core)
    ok_b = all(A[(LEG, m, "b")]["accuracy"] is not None and A[(LEG, m, "b")]["accuracy"] >= 0.80 for m in core)
    ok_c = all(A[(LEG, m, "c")]["accuracy"] is not None and A[(LEG, m, "c")]["accuracy"] <= 0.50 and A[(LEG, m, "c")]["frac_calls_GNA"] >= 0.60 for m in core)
    ok_ctrl = all(A[(LEG, m, v)]["accuracy"] is not None and abs(A[(LEG, m, v)]["accuracy"] - A[(LEG, m, "orig")]["accuracy"]) <= 0.15 for m in core for v in ("b_ctrl", "c_ctrl"))
    verdict = "supported" if (ok_a and ok_b and ok_c and ok_ctrl) else ("partially_supported" if (ok_a and ok_b) else "not_supported")

    # ---- stratified re-evaluation using existing OOF predictions
    oof = defaultdict(dict)
    for r in csv.DictReader((R1 / "tables/s2_oof_predictions.csv").open()):
        if r["regime"] == "full_30pct":
            oof[r["model"]][(r["seed"], r["id"])] = (r["y_true"], r["y_pred"], r["cluster_id"])
    for r in csv.DictReader((R2 / "tables/s3_prott5_oof_predictions.csv").open()):
        if r["regime"] == "full_30pct":
            oof["ProtT5_XL"][(r["seed"], r["id"])] = (r["y_true"], r["y_pred"], r["cluster_id"])
    models = ["esm2_650m_LogReg", "esm2_35m_LogReg", "ProtT5_XL", "HMMER3_train_only", "MMseqs2_1NN", "MMseqs2_iter3", "Foldseek_3Di", "AAC+DPC"]
    keys = set.intersection(*[set(oof[m]) for m in models])
    rng = np.random.default_rng(3)
    strat = []
    for stratum in ("kinase_free", "kinase_containing"):
        ks_ = [k for k in sorted(keys) if (arch[k[1]]["n_kinase_domains"] != "0") == (stratum == "kinase_containing")]
        for m in models:
            yt = [oof[m][k][0] for k in ks_]
            yp = [oof[m][k][1] for k in ks_]
            labs = sorted(set(yt))
            by = defaultdict(list)
            for k in ks_:
                by[oof[m][k][2]].append((oof[m][k][0], oof[m][k][1]))
            cl = sorted(by)
            bs = []
            for _ in range(1000):
                a_, b_ = zip(*[p for c in rng.choice(cl, size=len(cl), replace=True) for p in by[str(c)]])
                bs.append(float(f1_score(list(a_), list(b_), labels=labs, average="macro", zero_division=0)))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row = {"stratum": stratum, "arm": m, "n_oof": len(ks_), "n_clusters": len(cl), "labels_present": len(labs), "macro_f1": round(float(f1_score(yt, yp, labels=labs, average="macro", zero_division=0)), 4),
                   "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "accuracy": round(float(np.mean([a == b for a, b in zip(yt, yp)])), 4)}
            for fam in (LEG, GNA):
                sub = [(a, b) for a, b in zip(yt, yp) if a == fam]
                row[f"acc_{'legume' if fam == LEG else 'gna'}"] = round(float(np.mean([a == b for a, b in sub])), 4) if sub else ""
                row[f"n_{'legume' if fam == LEG else 'gna'}"] = len(sub)
            strat.append(row)
    wcsv("s4_stratified_by_architecture.csv", strat)
    S = {(r["stratum"], r["arm"]): r for r in strat}
    single = ["esm2_650m_LogReg", "ProtT5_XL", "MMseqs2_1NN", "HMMER3_train_only"]
    p2a = all(S[("kinase_free", m)]["macro_f1"] >= 0.98 for m in single)
    p2b = all(S[("kinase_containing", m)]["acc_legume"] != "" and S[("kinase_containing", m)]["acc_legume"] <= 0.50 for m in single) and S[("kinase_containing", "MMseqs2_iter3")]["acc_legume"] > max(S[("kinase_containing", m)]["acc_legume"] for m in single)

    # ---- two-stage rule: architecture flag first, then family from the lectin region for kinase-containing sequences
    two = {}
    for arm in ("ESM2_650M", "MMseqs2_1NN", "HMMER3", "iterative_MMseqs2"):
        base = {"ESM2_650M": "esm2_650m_LogReg", "MMseqs2_1NN": "MMseqs2_1NN", "HMMER3": "HMMER3_train_only", "iterative_MMseqs2": "MMseqs2_iter3"}[arm]
        va_ = {(str(p["seed"]), p["id"]): p["pred"] for p in preds if p["arm"] == arm and p["variant"] == "a"}
        yt, yp1, yp2 = [], [], []
        for k in sorted(keys):
            t, p, _ = oof[base][k]
            yt.append(t)
            yp1.append(p)
            yp2.append(va_.get(k, p) if arch[k[1]]["n_kinase_domains"] != "0" else p)
        two[arm] = {"macro_f1_single_stage_full_length": round(float(f1_score(yt, yp1, labels=FAMS, average="macro", zero_division=0)), 4),
                    "macro_f1_two_stage": round(float(f1_score(yt, yp2, labels=FAMS, average="macro", zero_division=0)), 4),
                    "n_kinase_inputs_replaced": sum(1 for k in sorted(keys) if arch[k[1]]["n_kinase_domains"] != "0" and k in va_)}
    p4 = two["ESM2_650M"]["macro_f1_two_stage"] >= 0.95

    # ---- independent clusters
    cl_counts = {}
    for fam in (LEG, GNA):
        rk = {c for i in meta if master[i]["lectin_family"] == fam for c in [clus[i]]}
        allc = {clus[i] for i in arch if master[i]["lectin_family"] == fam}
        cl_counts[fam] = {"receptor_kinase_sequences": sum(1 for i in meta if master[i]["lectin_family"] == fam), "receptor_kinase_clusters_full_length_30pct": len(rk),
                          "all_clusters_full_length_30pct": len(allc)}
    # lectin-region (domain-level) nearest neighbour family agreement for receptor kinases, leave-own-protein-cluster-out
    dom_hits = defaultdict(list)
    for l in (P7 / "data/interim/mmseqs_allvsall_domain.tsv").read_text().splitlines():
        p = l.split("\t")
        if len(p) >= 6 and p[0] != p[1]:
            dom_hits[p[0]].append((float(p[3]), p[1]))
    agree = {LEG: [0, 0], GNA: [0, 0]}
    for i in meta:
        d = f"{i}_D1"
        fam = master[i]["lectin_family"]
        if fam not in agree:
            continue
        cand = [(b, t) for b, t in dom_hits.get(d, []) if clus.get(t.rsplit("_D", 1)[0]) != clus[i] and t.rsplit("_D", 1)[0] in master]
        if cand:
            t = max(cand)[1]
            agree[fam][1] += 1
            agree[fam][0] += int(master[t.rsplit("_D", 1)[0]]["lectin_family"] == fam)
    cl_counts["lectin_region_nearest_domain_family_agreement_outside_own_cluster"] = {f: {"agree": a[0], "n": a[1]} for f, a in agree.items()}

    summ = {"embedding_recompute_cosine_min": round(min_cos, 4), "P1_localization": loc_sum,
            "P3_intervention_checks": {"a_ge_0.80": ok_a, "b_ge_0.80": ok_b, "c_le_0.50_and_GNA_calls_ge_0.60": ok_c, "controls_within_0.15": ok_ctrl, "verdict": verdict},
            "P2_stratified_checks": {"kinase_free_all_single_pass_macroF1_ge_0.98": p2a, "kinase_containing_legume_acc_le_0.50_and_iter3_higher": p2b},
            "P4_two_stage": two, "P4_check_ESM_two_stage_ge_0.95": p4, "P7_76_cluster_counts": cl_counts}
    (OUT_M / "s4_evaluation_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

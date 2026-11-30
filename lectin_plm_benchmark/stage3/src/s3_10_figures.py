"""figures for the full manuscript, generated only from frozen stage 2/stage 3 tables."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2 = P7 / "stage2" / "outputs", P7 / "stage3" / "outputs"
FIG = R2 / "figures"
C = {"ESM2_650M": "#1f4e79", "ESM2_35M": "#6a9bd1", "HMMER3": "#c0504d", "MMseqs2_1NN": "#e08e0b", "AAC+DPC": "#7f7f7f", "ProtT5": "#4f9d69", "ProtBert": "#8e6bbf"}
NAME = {"ESM2_650M_LogReg": "ESM2_650M", "ESM2_35M_LogReg": "ESM2_35M", "HMMER3_train_only": "HMMER3", "MMseqs2_1NN": "MMseqs2_1NN", "AAC+DPC": "AAC+DPC"}


def rd(p: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_forest() -> None:
    rows = []
    for r in rd(R1 / "tables/s2_ablation_cluster_bootstrap.csv"):
        if r["ablation_arm"] in ("A1", "A5") and "full_30pct" in r["comparison"]:
            rows.append(("Full-length: " + r["comparison"].split(" (")[0].replace("ESM2_650M_LogReg", "ESM-2 650M").replace("ESM2_650M", "ESM-2 650M").replace("_train_only", ""), float(r["delta_mean"]), float(r["ci95_lo"]), float(r["ci95_hi"]), r["verdict"]))
    for r in rd(R2 / "tables/s3_domain_bootstrap_verdicts.csv"):
        if r["rule"] == "domainJ" and r["stratum"] == "all" and "35M" not in r["comparison"]:
            rows.append(("Domain (repaired): " + r["comparison"].replace("ESM2_650M", "ESM-2 650M").replace("_train_only", ""), float(r["delta_mean"]), float(r["ci95_lo"]), float(r["ci95_hi"]), r["verdict"]))
    for r in rd(R2 / "tables/s3_hierarchy_bootstrap_verdicts.csv"):
        if "MMseqs2" in r["comparison"] or "HMMER3" in r["comparison"]:
            rows.append((f"{r['level'].replace('lectin_', '').title()} level: " + r["comparison"].replace("ESM2_650M", "ESM-2 650M").replace("_train_only", ""), float(r["delta_mean"]), float(r["ci95_lo"]), float(r["ci95_hi"]), r["verdict"]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(rows) + 1.2))
    for i, (lab, d, lo, hi, v) in enumerate(rows):
        col = {"superior_A": "#1f4e79", "superior_B": "#c0504d", "non_inferior": "#4f9d69"}.get(v, "#7f7f7f")
        ax.plot([lo, hi], [i, i], color=col, lw=2)
        ax.plot(d, i, "o", color=col)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-0.02, 0.02, color="#4f9d69", alpha=0.12, label="±0.02 margin")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 difference (first arm minus second), cluster-bootstrap 95% CI")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Paired comparisons with verdicts (green: non-inferior, blue: superior, grey: inconclusive)", fontsize=9)
    save(fig, "fig_r2_01_verdict_forest")


def fig_domain_design() -> None:
    g = rd(R2 / "tables/s3_domain_grouping_rules.csv")
    s = json.loads((R2 / "metrics/s3_domain_split_summary.json").read_text()) if (R2 / "metrics/s3_domain_split_summary.json").exists() else {}
    if not g:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    rules = ["V1_30_union", "A_30_nounion", "B_protein_full30", "C_jacalin50_others30", "D_40_union"]
    tot = {r: sum(int(x["n_clusters"]) for x in g if x["rule"] == r) for r in rules}
    ax[0].bar(range(len(rules)), [tot[r] for r in rules], color="#6a9bd1")
    ax[0].set_xticks(range(len(rules)))
    ax[0].set_xticklabels(["V1\n30% + union", "30%\nno union", "protein\ngroups", "Jacalin 50%\nothers 30%", "40% +\nunion"], fontsize=7)
    ax[0].set_ylabel("Clusters (489 eligible domains)")
    ax[0].set_title("A. Clusters available at the domain level", fontsize=9)
    bins = ["0-30%", "30-40%", "40-50%", "50-70%", "70-100%"]
    w = 0.4
    for k, rule in enumerate(("domainJ", "domainP")):
        cnt = s.get(rule, {}).get("identity_bin_counts", {})
        tot_n = sum(cnt.values()) or 1
        ax[1].bar(np.arange(len(bins)) + k * w, [cnt.get(b, 0) / tot_n for b in bins], w, label=("domainJ (primary)" if rule == "domainJ" else "domainP (sensitivity)"), color=["#1f4e79", "#e08e0b"][k])
    ax[1].set_xticks(np.arange(len(bins)) + w / 2)
    ax[1].set_xticklabels(bins, fontsize=8)
    ax[1].set_xlabel("Identity of test domain to nearest training domain")
    ax[1].set_ylabel("Fraction of test domains")
    ax[1].legend(fontsize=8)
    ax[1].set_title("B. Measured leakage of the repaired splits", fontsize=9)
    save(fig, "fig_r2_02_domain_design")


def fig_identity_curve() -> None:
    rows = rd(R2 / "tables/s3_domain_identity_strata.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    bins = ["0-30%", "30-40%", "40-50%", "50-70%", "70-100%"]
    for ax, rule in zip(axs, ("domainJ", "domainP")):
        for m in ("ESM2_650M_LogReg", "HMMER3_train_only", "MMseqs2_1NN", "AAC+DPC"):
            d = {r["identity_bin"]: float(r["accuracy_abstain_as_error"]) for r in rows if r["rule"] == rule and r["model"] == m}
            xs = [i for i, b in enumerate(bins) if b in d]
            ax.plot(xs, [d[bins[i]] for i in xs], "o-", color=C[NAME[m]], label=NAME[m])
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels(bins, fontsize=8)
        ax.set_title(f"{'domainJ (primary)' if rule == 'domainJ' else 'domainP (sensitivity)'}", fontsize=9)
        ax.set_xlabel("Identity to nearest training domain")
    axs[0].set_ylabel("Accuracy (abstention counted as error)")
    axs[0].legend(fontsize=7)
    save(fig, "fig_r2_03_identity_curves")


def fig_hierarchy() -> None:
    rows = rd(R2 / "tables/s3_hierarchy_all_arms.csv")
    if not rows:
        return
    levels = ["lectin_fold", "lectin_class", "lectin_family"]
    models = ["ESM2_650M_LogReg", "ESM2_35M_LogReg", "MMseqs2_1NN", "HMMER3_train_only", "AAC+DPC"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.16
    for k, m in enumerate(models):
        xs, ys, lo, hi = [], [], [], []
        for i, l in enumerate(levels):
            r = [x for x in rows if x["level"] == l and x["model"] == m]
            if r:
                xs.append(i + (k - 2) * w)
                ys.append(float(r[0]["macro_f1"]))
                lo.append(float(r[0]["macro_f1"]) - float(r[0]["ci95_lo"]))
                hi.append(float(r[0]["ci95_hi"]) - float(r[0]["macro_f1"]))
        ax.bar(xs, ys, w, yerr=[lo, hi], color=C[NAME[m]], label=NAME[m], capsize=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Fold", "Class", "Family"])
    ax.set_ylabel("Macro-F1 (pooled out-of-fold, cluster-bootstrap 95% CI)")
    ax.legend(fontsize=7, ncol=3)
    ax.set_title("All arms at every hierarchy level (corrected labels)", fontsize=9)
    save(fig, "fig_r2_04_hierarchy_all_arms")


def fig_p3() -> None:
    rows = rd(R2 / "tables/s3_atlas_identity_stratified_outcomes.csv")
    if not rows:
        return
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    outcomes = ["correct", "wrong_label", "assigned_Other", "abstained"]
    cols = ["#4f9d69", "#c0504d", "#e08e0b", "#7f7f7f"]
    for ax, b in zip(axs, ("<30%", "30-90%", ">=90%")):
        groups = ["Hevein/Chitin-binding", "Jacalin-related", "Legume L-type", "Monocot GNA-like", "Ricin-B"]
        bottom = np.zeros(len(groups))
        tot = np.array([sum(int(r["count"]) for r in rows if r["level"] == "lectin_family" and r["identity_to_benchmark"] == b and r["atlas_group"] == g) for g in groups], dtype=float)
        for o, c in zip(outcomes, cols):
            v = np.array([sum(int(r["count"]) for r in rows if r["level"] == "lectin_family" and r["identity_to_benchmark"] == b and r["atlas_group"] == g and r["outcome"] == o) for g in groups], dtype=float)
            ax.bar(range(len(groups)), np.divide(v, tot, out=np.zeros_like(v), where=tot > 0), bottom=bottom, color=c, label=o)
            bottom += np.divide(v, tot, out=np.zeros_like(v), where=tot > 0)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(["Hevein", "Jacalin", "Legume", "GNA", "Ricin-B"], fontsize=8)
        ax.set_title(f"Identity to P7 data {b}\n(n = {int(tot.sum())} scored)", fontsize=9)
    axs[0].set_ylabel("Fraction of the earlier curation atlas sequences")
    axs[0].legend(fontsize=7)
    save(fig, "fig_r2_05_atlas_identity_strata")


def fig_plm_lora() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    r1p = rd(R1 / "tables/s2_extra_plms_summary.csv")
    t5 = rd(R2 / "tables/s3_prott5_verdicts.csv")
    names, vals = [], []
    for r in r1p:
        if r["regime"] == "full_30pct":
            names.append(r["model"].replace("_", " "))
            vals.append(float(r["macro_f1"]))
    for r in t5:
        if r["regime"] == "full_30pct":
            names.append("ProtT5 XL")
            vals.append(float(r["prott5_macro_f1"]))
    if names:
        cols = [C["ProtBert"] if "Prot" in n else C["ESM2_650M"] for n in names]
        ax[0].bar(range(len(names)), vals, color=cols)
        ax[0].set_xticks(range(len(names)))
        ax[0].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        ax[0].set_ylabel("Macro-F1, full-length < 30% identity")
        ax[0].set_title("A. PLM panel (frozen linear probe)", fontsize=9)
    lr = rd(R2 / "tables/s3_lora_closure_per_seed.csv")
    for rule, m in (("domain_strict30", "o"), ("domainJ", "s")):
        rs = [r for r in lr if r["rule"] == rule]
        ax[1].scatter([float(r["min_class_train_n"]) for r in rs], [float(r["lora_test_macro_f1"]) for r in rs], marker=m, label=f"LoRA, {rule}", color="#c0504d")
        ax[1].scatter([float(r["min_class_train_n"]) for r in rs], [float(r["frozen_logreg_test_macro_f1"]) for r in rs], marker=m, label=f"frozen, {rule}", color="#1f4e79", facecolors="none")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Smallest per-class training count")
    ax[1].set_ylabel("Test Macro-F1 (35M)")
    ax[1].legend(fontsize=6)
    ax[1].set_title("B. LoRA collapse follows tiny classes", fontsize=9)
    save(fig, "fig_r2_06_plm_panel_and_lora")


def fig_xai() -> None:
    rows = rd(R2 / "tables/s3_xai_holo_contacts.csv")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    data = [[float(r[k]) for r in rows] for k in ("occlusion_auroc", "random_auroc", "hydropathy_auroc")]
    ax.boxplot(data, tick_labels=["Occlusion\nsaliency", "Random\nscores", "Hydropathy\ncontrol"])
    for i, d in enumerate(data):
        ax.scatter(np.random.default_rng(1).normal(i + 1, 0.04, len(d)), d, s=10, alpha=0.5, color="#1f4e79")
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_ylabel(f"AUROC against carbohydrate-contact residues (n = {len(rows)} structures)")
    save(fig, "fig_r2_07_xai_contacts")


def main() -> None:
    for f in (fig_forest, fig_domain_design, fig_identity_curve, fig_hierarchy, fig_p3, fig_plm_lora, fig_xai):
        f()
    print(sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()

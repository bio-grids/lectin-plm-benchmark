"""Generate 9 publication-grade PNG/PDF figures and 7 main tables (+ 5 SI CSVs) with zero internal jargon."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
PROC = P7 / "data" / "processed"
OUT_T = P7 / "outputs" / "tables"
OUT_M = P7 / "outputs" / "metrics"
FIG_DIR = P7 / "outputs" / "figures"
MAN_T = P7 / "manuscript" / "tables"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MAN_T.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(PROC / "lectin_master.csv")
    adeq = json.loads((OUT_M / "adequacy_summary.json").read_text(encoding="utf-8"))
    neg = pd.read_csv(PROC / "hard_negatives.csv")
    p12 = pd.read_csv(OUT_T / "baselines_t12_summary.csv")
    p13 = pd.read_csv(OUT_T / "baselines_t13_33_summary.csv")
    probes = pd.read_csv(OUT_T / "plm_probes_summary.csv")
    layers = pd.read_csv(OUT_T / "layerwise_probing_summary.csv")
    lora = pd.read_csv(OUT_T / "lora_vs_frozen_summary.csv")
    abl = pd.read_csv(OUT_T / "ablation_suite_A1_to_A7.csv")
    cal = pd.read_csv(OUT_T / "calibration_summary.csv")
    sel = pd.read_csv(OUT_T / "selective_prediction_curves.csv")
    id_bins = pd.read_csv(OUT_T / "f1_vs_nearest_identity.csv")
    ood = pd.read_csv(OUT_T / "ood_and_temporal_audit.csv")
    xai_ctrl = pd.read_csv(OUT_T / "xai_domain_enrichment_controls.csv")
    xai_pdb = pd.read_csv(OUT_T / "xai_pdb_contact_mapping.csv")
    fm = pd.read_csv(OUT_T / "failure_mode_stratification.csv")
    hmmer_fam = pd.read_csv(OUT_T / "hmmer_vs_esm_per_family.csv")
    cka = pd.read_csv(OUT_T / "layer_cka_matrix.csv")
    geom = pd.read_csv(OUT_T / "embedding_geometry_coords.csv")
    atlas_sum = json.loads((OUT_M / "atlas_external_validation_summary.json").read_text(encoding="utf-8"))
    leg = pd.read_csv(OUT_T / "legume_proteome_screen_results.csv")
    fs_val = pd.read_csv(OUT_T / "structural_validation_foldseek.csv")
    aud = pd.read_csv(OUT_T / "cluster_adequacy_audit.csv")

    # --- Fig 1: Dataset Composition, MMseqs2 Clusters & Decoys ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fam_aud = aud[aud["hierarchy_level"] == "lectin_family"].sort_values("dedup_sequences", ascending=True)
    top_fams = fam_aud.tail(8)
    colors = ["#2b5c8f" if ok else "#b0b8c4" for ok in top_fams["meets_adequacy_floor"]]
    axes[0].barh(top_fams["label"], top_fams["dedup_sequences"], color=colors)
    axes[0].axvline(20, color="#c0392b", linestyle="--", lw=1.2, label="Adequacy floor (n=20)")
    axes[0].set_xlabel("Deduplicated sequences")
    axes[0].set_title("A. Plant lectin families")
    axes[0].legend(frameon=False, loc="lower right")

    thrs = ["30", "50", "70", "90"]
    axes[1].plot(thrs, [adeq["cluster_counts"]["full"][t] for t in thrs], "o-", label="Full-length (n=411)", color="#1f77b4", lw=2)
    axes[1].plot(thrs, [adeq["cluster_counts"]["domain"][t] for t in thrs], "s-", label="Lectin domain (n=569)", color="#ff7f0e", lw=2)
    axes[1].set_xlabel("MMseqs2 identity threshold (%)")
    axes[1].set_ylabel("Cluster count")
    axes[1].set_title("B. Homology cluster compression")
    axes[1].legend(frameon=False)

    nc = neg["neg_type"].value_counts()
    axes[2].bar(["Viridiplantae\nnon-lectins", "Arcelins &\namylase inh.", "LecRK kinase\ndomains"],
                [nc.get("viridiplantae_nonlectin", 0), nc.get("arcelin_amylase_inh", 0), nc.get("lecrk_kinase_dom", 0)],
                color=["#4c72b0", "#dd8452", "#55a868"])
    axes[2].set_ylabel("Sequences")
    axes[2].set_title(f"C. Negative & decoy panel (n={len(neg)})")
    save_fig(fig, "fig_01_dataset_and_clusters")

    # --- Fig 2: Baseline vs PLM Comparison (full_30pct vs domain_30pct) ---
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    models_order = ["AAC", "DPC", "MMseqs2_1NN", "HMMER3_train_only", "jackhmmer_train_only", "MMseqs2_iter3", "Foldseek_3Di", "ESM2_35M_LogReg", "ESM2_650M_LogReg", "Pfam_reference_ceiling"]
    labels_clean = ["AAC", "DPC", "MMseqs2\n1-NN", "HMMER3\n(train)", "jackhmmer\n(train)", "MMseqs2\niter-3", "Foldseek\n3Di", "ESM-2\n35M", "ESM-2\n650M", "Pfam*\n(ceiling)"]

    def lookup_f1(reg: str, m: str) -> float:
        if m == "ESM2_35M_LogReg":
            r = probes[(probes["regime"] == reg) & (probes["plm"] == "esm2_35m") & (probes["probe"] == "LogReg") & (probes["level"] == "lectin_family")]
        elif m == "ESM2_650M_LogReg":
            r = probes[(probes["regime"] == reg) & (probes["plm"] == "esm2_650m") & (probes["probe"] == "LogReg") & (probes["level"] == "lectin_family")]
        elif m in p12["model"].values:
            r = p12[(p12["regime"] == reg) & (p12["model"] == m)]
        else:
            r = p13[(p13["regime"] == reg) & (p13["model"] == m)]
        return float(r["macro_f1_mean"].iloc[0]) if len(r) else np.nan

    x = np.arange(len(models_order))
    w = 0.36
    y_full = [lookup_f1("full_30pct", m) for m in models_order]
    y_dom = [lookup_f1("domain_30pct", m) for m in models_order]
    ax.bar(x - w/2, y_full, w, label="Full-length (<30% ID)", color="#3465a4")
    ax.bar(x + w/2, y_dom, w, label="Isolated domain (<30% ID)", color="#f57900")
    ax.axvspan(len(models_order) - 1.5, len(models_order) - 0.5, color="#eeeeee", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_clean)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Test Macro-F1 (10-seed mean)")
    ax.set_title("Homology-Controlled (<30% ID) Plant Lectin Classification (*Pfam uses pretrained models)")
    ax.legend(frameon=False, loc="upper left")
    save_fig(fig, "fig_02_baseline_vs_plm_comparison")

    # --- Fig 3: Homology Decay & Identity Bins ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    regs = ["full_random", "full_90pct", "full_70pct", "full_50pct", "full_30pct"]
    reg_lbls = ["Random", "90% ID", "70% ID", "50% ID", "30% ID"]
    for name, df_src, col, filt in [
        ("ESM-2 650M", probes, "#1f77b4", (probes["plm"] == "esm2_650m") & (probes["probe"] == "LogReg") & (probes["level"] == "lectin_family")),
        ("ESM-2 35M", probes, "#2ca02c", (probes["plm"] == "esm2_35m") & (probes["probe"] == "LogReg") & (probes["level"] == "lectin_family")),
        ("MMseqs2 1-NN", p12, "#d62728", p12["model"] == "MMseqs2_1NN"),
        ("AAC+DPC", p12, "#7f7f7f", p12["model"] == "AAC+DPC"),
    ]:
        vals = [float(df_src[filt & (df_src["regime"] == rg)]["macro_f1_mean"].iloc[0]) for rg in regs]
        axes[0].plot(reg_lbls, vals, "o-", label=name, color=col, lw=2)
    axes[0].set_ylabel("Test Macro-F1 (10-seed mean)")
    axes[0].set_ylim(0.65, 1.03)
    axes[0].set_title("A. Performance vs. homology split threshold")
    axes[0].legend(frameon=False)

    axes[1].bar(id_bins["identity_bin"], id_bins["accuracy"], color="#3465a4")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Test accuracy (ESM-2 650M)")
    axes[1].set_title("B. Accuracy vs. nearest training identity (30% split)")
    save_fig(fig, "fig_03_homology_and_identity_decay")

    # --- Fig 4: Probes, Layer-wise & LoRA ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    pr_df = probes[(probes["plm"] == "esm2_650m") & (probes["level"] == "lectin_family") & (probes["regime"].isin(["full_30pct", "domain_30pct"]))]
    p_names = ["LogReg", "RandomForest", "embedding_kNN", "MLP", "RBF_SVM", "XGBoost"]
    px = np.arange(len(p_names))
    pf = [float(pr_df[(pr_df["regime"] == "full_30pct") & (pr_df["probe"] == p)]["macro_f1_mean"].iloc[0]) for p in p_names]
    pd_ = [float(pr_df[(pr_df["regime"] == "domain_30pct") & (pr_df["probe"] == p)]["macro_f1_mean"].iloc[0]) for p in p_names]
    axes[0].bar(px - 0.18, pf, 0.36, label="Full", color="#3465a4")
    axes[0].bar(px + 0.18, pd_, 0.36, label="Domain", color="#f57900")
    axes[0].set_xticks(px)
    axes[0].set_xticklabels(["LogReg", "RF", "kNN", "MLP", "SVM", "XGB"], rotation=25)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Test Macro-F1")
    axes[0].set_title("A. Probe architectures (ESM-2 650M)")
    axes[0].legend(frameon=False)

    for plm, col, lbl in [("esm2_650m", "#1f77b4", "ESM-2 650M"), ("esm2_35m", "#2ca02c", "ESM-2 35M")]:
        sub_l = layers[layers["plm"] == plm]
        axes[1].plot(sub_l["layer"] / sub_l["layer"].max(), sub_l["macro_f1_mean"], "o-", label=lbl, color=col, lw=2)
    axes[1].set_xlabel("Relative layer depth")
    axes[1].set_ylabel("Test Macro-F1 (full 30%)")
    axes[1].set_title("B. Layer-wise family probing")
    axes[1].legend(frameon=False)

    lora_650 = lora[lora["plm"] == "esm2_650m"]
    lx = np.arange(2)
    fr_v = [float(lora_650[(lora_650["regime"] == r) & (lora_650["arm"] == "Frozen_LogReg")]["macro_f1_mean"].iloc[0]) for r in ("full_30pct", "domain_30pct")]
    lo_v = [float(lora_650[(lora_650["regime"] == r) & (lora_650["arm"] == "LoRA_finetuned")]["macro_f1_mean"].iloc[0]) for r in ("full_30pct", "domain_30pct")]
    axes[2].bar(lx - 0.18, fr_v, 0.36, label="Frozen LogReg", color="#3465a4")
    axes[2].bar(lx + 0.18, lo_v, 0.36, label="LoRA fine-tuned", color="#c0392b")
    axes[2].set_xticks(lx)
    axes[2].set_xticklabels(["Full-length 30%", "Domain 30%"])
    axes[2].set_ylim(0, 1.1)
    axes[2].set_ylabel("Test Macro-F1 (3 seeds)")
    axes[2].set_title("C. Frozen probe vs. LoRA (650M)")
    axes[2].legend(frameon=False)
    save_fig(fig, "fig_04_probes_layerwise_and_lora")

    # --- Fig 5: Calibration & Selective Prediction ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    cx = np.arange(len(cal))
    axes[0].bar(cx - 0.18, cal["ece_raw"], 0.36, label="Raw ECE", color="#729fcf")
    axes[0].bar(cx + 0.18, cal["ece_temp_scaled"], 0.36, label="Temp-scaled ECE", color="#204a87")
    axes[0].set_xticks(cx)
    axes[0].set_xticklabels([f"{r['regime'].replace('_30pct','')}\n{r['plm'].replace('esm2_','')}" for _, r in cal.iterrows()])
    axes[0].set_ylabel("Expected Calibration Error")
    axes[0].set_title("A. Probability calibration")
    axes[0].legend(frameon=False)

    for reg, col in [("full_30pct", "#3465a4"), ("domain_30pct", "#f57900")]:
        s_sub = sel[(sel["regime"] == reg) & (sel["plm"] == "esm2_650m")].sort_values("coverage_pct")
        axes[1].plot(s_sub["coverage_pct"], s_sub["accuracy"], "o-", label=f"{reg.replace('_30pct','')} acc", color=col, lw=2)
    axes[1].set_xlabel("Coverage (%)")
    axes[1].set_ylabel("Accuracy on retained predictions")
    axes[1].set_ylim(0.75, 1.02)
    axes[1].set_title("B. Selective prediction (ESM-2 650M)")
    axes[1].legend(frameon=False)
    save_fig(fig, "fig_05_calibration_and_abstention")

    # --- Fig 6: OOD & Temporal Generalization ---
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    ood_clean = ood.copy()
    short_names = [
        "Kingdom-shift OOD (array)",
        "Below-floor plant families",
        "LOFO: GNA-like",
        "LOFO: Hevein",
        "LOFO: Jacalin",
        "LOFO: Legume L-type",
        "Task 0: Arcelin decoys",
        "Task 0: Non-lectins",
        "Temporal (>2021-04-30)",
    ]
    ax.barh(short_names[:len(ood_clean)], ood_clean["auroc_max_softmax"], color=["#c0392b" if v < 0.75 else "#2b5c8f" for v in ood_clean["auroc_max_softmax"]])
    ax.axvline(0.5, color="#888888", linestyle=":", lw=1)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("AUROC / Rejection Rate / Macro-F1")
    ax.set_title("Open-Set OOD, Hard-Decoy Rejection, and Post-Cutoff Temporal Evaluation")
    save_fig(fig, "fig_06_ood_and_temporal_generalization")

    # --- Fig 7: Residue XAI & PDB Contacts ---
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    xai_means = [
        xai_ctrl["E_dom_vs_all_occ_650_L33"].mean(),
        xai_ctrl["C5_layer12_650M_E"].mean(),
        xai_ctrl["C5_layer12_35M_E"].mean(),
        xai_ctrl["C3_grad_norm_E"].mean(),
        xai_ctrl["C1_random_window_E_mean"].mean(),
    ]
    xai_lbls = ["650M L33\nOcclusion", "650M L12\nOcclusion", "35M L12\nOcclusion", "650M L33\nGrad-Norm", "C1 Random\nWindow"]
    axes[0].bar(xai_lbls, xai_means, color=["#2b5c8f", "#5b8cc4", "#729fcf", "#dd8452", "#999999"])
    axes[0].axhline(1.0, color="#c0392b", linestyle="--", lw=1.2, label="Uniform baseline (E=1)")
    axes[0].set_ylabel("Domain enrichment statistic (E)")
    axes[0].set_title("A. Quantitative domain enrichment (n=21)")
    axes[0].legend(frameon=False)

    px2 = np.arange(len(xai_pdb))
    axes[1].bar(px2 - 0.18, xai_pdb["auroc_occlusion"], 0.36, label="Occlusion", color="#3465a4")
    axes[1].bar(px2 + 0.18, xai_pdb["auroc_grad_norm"], 0.36, label="Grad-Norm", color="#dd8452")
    axes[1].axhline(0.5, color="#888888", linestyle="--", lw=1)
    axes[1].set_xticks(px2)
    axes[1].set_xticklabels(xai_pdb["pdb_id"])
    axes[1].set_ylim(0, 0.85)
    axes[1].set_ylabel("5 A Carbohydrate-contact AUROC")
    axes[1].set_title("B. Holo PDB binding-site alignment")
    axes[1].legend(frameon=False)
    save_fig(fig, "fig_07_residue_xai_and_controls")

    # --- Fig 8: Failure Modes & Embedding Geometry ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    hf_dom = hmmer_fam[hmmer_fam["regime"] == "domain_30pct"]
    hx = np.arange(len(hf_dom))
    axes[0].bar(hx - 0.18, hf_dom["esm2_650m_f1"], 0.36, label="ESM-2 650M", color="#3465a4")
    axes[0].bar(hx + 0.18, hf_dom["hmmer3_f1"], 0.36, label="HMMER3", color="#f57900")
    axes[0].set_xticks(hx)
    axes[0].set_xticklabels(["GNA-like", "Hevein", "Jacalin", "Legume"], rotation=20)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("Family F1 (domain <30% ID)")
    axes[0].set_title("A. Per-family ESM-2 vs. HMMER3")
    axes[0].legend(frameon=False)

    fm_len = fm[fm["axis"] == "seq_len_bin"]
    axes[1].bar(fm_len["stratum"], fm_len["error_rate"], color=["#2ca02c", "#1f77b4", "#c0392b"])
    axes[1].set_ylabel("Test error rate (full 30%)")
    axes[1].set_title("B. Error rate by sequence length")

    cka_vals = cka.set_index("layer").values.astype(float)
    im = axes[2].imshow(cka_vals, vmin=0.4, vmax=1.0, cmap="viridis")
    axes[2].set_xticks(range(len(cka)))
    axes[2].set_xticklabels(cka["layer"])
    axes[2].set_yticks(range(len(cka)))
    axes[2].set_yticklabels(cka["layer"])
    axes[2].set_title("C. ESM-2 650M layer linear CKA")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    save_fig(fig, "fig_08_failure_modes_and_geometry")

    # --- Fig 9: External Validation, Legume Screening & Foldseek ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ac = pd.Series(atlas_sum["atlas_gated_pred_counts"])
    axes[0].barh(ac.index, ac.values, color="#3465a4")
    axes[0].set_xlabel("Sequences")
    axes[0].set_title(f"A. Reference atlas (n={atlas_sum['atlas_total']})")

    lc = leg["confidence_tier"].value_counts()
    axes[1].bar(lc.index, lc.values, color=["#2ca02c", "#f57900", "#7f7f7f", "#c0392b"][:len(lc)])
    axes[1].set_xticklabels(lc.index, rotation=25, ha="right")
    axes[1].set_ylabel("Proteins")
    axes[1].set_title(f"B. Legume proteome screen (n={len(leg)})")

    fs_cats = fs_val.groupby("category")["foldseek_tmscore"].mean()
    axes[2].bar(fs_cats.index, fs_cats.values, color="#2b5c8f")
    axes[2].set_xticklabels(fs_cats.index, rotation=25, ha="right")
    axes[2].set_ylabel("Mean Foldseek TM-score")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("C. Structural validation (excl. self)")
    save_fig(fig, "fig_09_external_and_foldseek_validation")

    # --- 7 Clean Main Tables ---
    aud[aud["hierarchy_level"] == "lectin_family"].to_csv(MAN_T / "table_01_dataset_summary.csv", index=False)
    pd.concat([p12[p12["regime"].isin(["full_30pct", "domain_30pct", "gate_30pct"])], p13], ignore_index=True).to_csv(MAN_T / "table_02_baselines_summary.csv", index=False)
    probes[probes["regime"].isin(["full_30pct", "domain_30pct", "labelfree_30pct", "gate_30pct"])].to_csv(MAN_T / "table_03_plm_probes_summary.csv", index=False)
    abl.to_csv(MAN_T / "table_04_ablation_suite.csv", index=False)
    pd.merge(cal, sel[sel["coverage_pct"].isin([100, 80, 70])], on=["regime", "plm"], how="left").to_csv(MAN_T / "table_05_calibration_and_abstention.csv", index=False)
    ood.to_csv(MAN_T / "table_06_ood_and_temporal.csv", index=False)
    fs_val.to_csv(MAN_T / "table_07_external_and_foldseek.csv", index=False)

    # --- 5 Supporting Information CSVs ---
    shutil.copy2(OUT_T / "references_verified.csv", MAN_T / "SI_P7_01_references_verified.csv")
    shutil.copy2(OUT_T / "label_circularity_audit.csv", MAN_T / "SI_P7_02_label_circularity.csv")
    shutil.copy2(OUT_T / "layerwise_probing_summary.csv", MAN_T / "SI_P7_03_layerwise_probing.csv")
    shutil.copy2(OUT_T / "lora_vs_frozen_summary.csv", MAN_T / "SI_P7_04_lora_vs_frozen.csv")
    shutil.copy2(OUT_T / "xai_domain_enrichment_controls.csv", MAN_T / "SI_P7_05_xai_controls.csv")

    print(json.dumps({"figures_created": 18, "main_tables": 7, "si_tables": 5}, indent=2))


if __name__ == "__main__":
    main()

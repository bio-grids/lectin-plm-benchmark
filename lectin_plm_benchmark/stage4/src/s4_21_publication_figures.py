"""Publication figures for this study (stage 4): rebuilt from the frozen stage 2/stage 3 tables, plus PyMOL binding-site gallery.
Run in firesimulations/md-analysis:2.11.0-r1 (after s4_20_pymol_gallery.py has produced the renders)."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "figure_style"))
import pubstyle as ps  # noqa: E402

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

P7 = ROOT / "lectin_plm_benchmark"
R1, R2, R3 = P7 / "stage2/outputs", P7 / "stage3/outputs", P7 / "stage4/outputs"
FIG = R3 / "figures/publication"
OI = ps.OI
ARM = {"ESM2_650M_LogReg": ("ESM-2 650M", OI["blue"]), "ESM2_35M_LogReg": ("ESM-2 35M", OI["sky"]), "HMMER3_train_only": ("HMMER3", OI["vermillion"]),
       "MMseqs2_1NN": ("MMseqs2 1-NN", OI["orange"]), "AAC+DPC": ("Composition", "#6b7280")}
FAMS = {"Legume lectin (L-type)": ("Legume", OI["blue"]), "Jacalin-related": ("Jacalin", OI["orange"]), "GNA-like (monocot)": ("GNA", OI["green"]),
        "Hevein / chitin-binding": ("Hevein", OI["purple"]), "Ricin-B": ("Ricin-B", OI["vermillion"])}


def rd(p: Path):
    return list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []


def nice(c: str) -> str:
    return c.replace("ESM2_650M_LogReg", "ESM-2 650M").replace("ESM2_650M", "ESM-2 650M").replace("_train_only", "").replace("MMseqs2_1NN", "MMseqs2 1-NN").replace("MMseqs2_iter3", "iterative MMseqs2").replace("AAC+DPC", "composition")


# ---------------------------------------------------------------- F1 forest
def f1_forest():
    rows = []
    for r in rd(R1 / "tables/s2_ablation_cluster_bootstrap.csv"):
        if r["ablation_arm"] in ("A1", "A5") and "full_30pct" in r["comparison"]:
            rows.append(("Full-length, 30% cluster-disjoint", nice(r["comparison"].split(" (")[0].split(" vs ")[1]), r))
    for r in rd(R2 / "tables/s3_domain_bootstrap_verdicts.csv"):
        if r["rule"] == "domainJ" and r["stratum"] == "all" and "35M" not in r["comparison"]:
            rows.append(("Domain level (domainJ design)", nice(r["comparison"].split(" vs ")[1]), r))
    for r in rd(R2 / "tables/s3_hierarchy_bootstrap_verdicts.csv"):
        if "MMseqs2" in r["comparison"] or "HMMER3" in r["comparison"]:
            rows.append((r["level"].replace("lectin_", "").title() + " level", nice(r["comparison"].split(" vs ")[1]), r))
    groups = []
    for g, _, _ in rows:
        if g not in groups:
            groups.append(g)
    fig, ax = plt.subplots(figsize=(ps.W15 * 1.45, 4.8))
    y = 0.0
    ticks, gap_labels = [], []
    col = {"superior_A": OI["blue"], "superior_B": OI["vermillion"], "non_inferior": OI["green"]}
    for g in groups:
        sub = [r for r in rows if r[0] == g]
        gap_labels.append((y - 0.2, g))
        y += 0.55
        for _, comp, r in sub:
            d, lo, hi = float(r["delta_mean"]), float(r["ci95_lo"]), float(r["ci95_hi"])
            v = r["verdict"]
            c = col.get(v, "#9ca3af")
            ax.plot([lo, hi], [y, y], color=c, lw=2.0, solid_capstyle="butt")
            ax.scatter(d, y, s=26, color=c, zorder=3, edgecolor="white", lw=0.5)
            ax.text(1.02, y, f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]", va="center", ha="left", fontsize=5.8, color=ps.MUTED, transform=ax.get_yaxis_transform(), clip_on=False)
            ticks.append((y, "vs " + comp))
            y += 0.72
        y += 0.35
    ax.axvspan(-0.02, 0.02, color=OI["green"], alpha=0.14, lw=0)
    ax.axvline(0, color=ps.INK, lw=0.6)
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks], fontsize=6)
    for yy, g in gap_labels:
        ax.text(-0.57, yy, g, fontsize=6.6, fontweight="bold", va="center", ha="right")
    ax.set_xlim(-0.55, 0.72)
    ax.invert_yaxis()
    ax.text(1.02, -0.04, "Δ [95% CI]", transform=ax.transAxes, fontsize=6, fontweight="bold", ha="left", va="bottom")
    ax.set_xlabel("Macro-F1 difference: ESM-2 650M minus comparator (cluster-bootstrap 95% CI)")
    ax.legend(handles=[Patch(fc=OI["green"], alpha=0.5, label="equivalent (within ±0.02)"), Patch(fc=OI["blue"], label="ESM-2 better"), Patch(fc=OI["vermillion"], label="comparator better"),
                       Patch(fc="#9ca3af", label="equivalence not shown")], loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=4, fontsize=5.8)
    ps.grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ps.save(fig, FIG, "fig1_paired_verdicts")


# ---------------------------------------------------------------- F2 domain design
wrap2 = ps.wrap_label


def f2_domain():
    g = rd(R2 / "tables/s3_domain_grouping_rules.csv")
    nn = rd(R2 / "tables/s3_domain_nearest_train_identity.csv")
    fig, axs = plt.subplots(1, 3, figsize=(ps.W2, 2.7), gridspec_kw=dict(width_ratios=[1.2, 1.1, 1.1], wspace=0.5))
    ax = axs[0]
    ps.panel_badge(ax, "a", -0.3, 1.08)
    rules = [("V1_30_union", "30% + union (strict)"), ("A_30_nounion", "30%, no union"), ("B_protein_full30", "protein groups"), ("C_jacalin50_others30", "Jacalin 50%, others 30%"), ("D_40_union", "40% + union")]
    tot = [sum(int(x["n_clusters"]) for x in g if x["rule"] == r) for r, _ in rules]
    yy = np.arange(len(rules))[::-1]
    ax.hlines(yy, 0, tot, color="#cbd5e1", lw=1.2)
    ax.scatter(tot, yy, s=26, color=OI["blue"], zorder=3)
    for t, y in zip(tot, yy):
        ax.text(t + 1.2, y, str(t), va="center", fontsize=6)
    ax.set_yticks(yy)
    ax.set_yticklabels([wrap2(r[1]) for r in rules], fontsize=6)
    ax.set_xlabel("Clusters among 489 eligible domains")
    ax.set_title("Clustering rule sets the design", pad=6)
    ax.set_xlim(0, max(tot) * 1.15)
    ps.grid(ax, "x")
    ax = axs[1]
    ps.panel_badge(ax, "b", -0.15, 1.08)
    for rule, lab, c in (("domainJ", "domainJ (primary)", OI["blue"]), ("domainP", "domainP (sensitivity)", OI["orange"])):
        v = np.sort([float(r["nearest_train_identity"]) for r in nn if r["rule"] == rule])
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.6, label=f"{lab}, n={len(v)}")
    ax.axvline(30, color=ps.INK, lw=0.7, ls=(0, (3, 3)))
    ax.text(28.5, 0.62, "30% identity", fontsize=5.8, color=ps.MUTED, rotation=90, va="center", ha="right")
    ax.set_xlabel("Identity to nearest training domain (%)")
    ax.set_ylabel("Cumulative fraction of test domains")
    ax.set_title("Measured leakage", pad=6)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, fontsize=5.6, handlelength=1.6)
    ps.grid(ax, "both")
    ax = axs[2]
    ps.panel_badge(ax, "c", -0.15, 1.08)
    bins = ["0-30%", "30-40%", "40-50%", "50-70%", "70-100%"]
    s = json.loads((R2 / "metrics/s3_domain_split_summary.json").read_text())
    bottom = {k: 0 for k in ("domainJ", "domainP")}
    cols = ["#dbe7f3", "#b2cbe4", "#7ea6cf", "#3f7db8", "#0b4f8a"]
    for k, rule in enumerate(("domainJ", "domainP")):
        cnt = s[rule]["identity_bin_counts"]
        tot = sum(cnt.values())
        left = 0
        for b, cc in zip(bins, cols):
            f = cnt.get(b, 0) / tot
            ax.barh(1 - k, f, left=left, color=cc, height=0.55, edgecolor="white", lw=0.5)
            if f > 0.07:
                ax.text(left + f / 2, 1 - k, f"{f * 100:.0f}%", ha="center", va="center", fontsize=5.6, color="white" if cols.index(cc) > 2 else ps.INK)
            left += f
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["domainJ", "domainP"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of test domains by identity bin")
    ax.set_title("Identity bins", pad=6)
    ax.legend(handles=[Patch(fc=c, label=b) for b, c in zip(bins, cols)], ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=5.4, columnspacing=0.6, handlelength=1)
    ps.save(fig, FIG, "fig2_domain_design")


# ---------------------------------------------------------------- F3 accuracy by identity
def f3_identity():
    rows = rd(R2 / "tables/s3_domain_identity_strata.csv")
    bins = ["0-30%", "30-40%", "40-50%", "50-70%", "70-100%"]
    fig, axs = plt.subplots(2, 2, figsize=(ps.W15 * 1.3, 3.8), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08, wspace=0.12))
    for j, rule in enumerate(("domainJ", "domainP")):
        ax, axn = axs[0, j], axs[1, j]
        ps.panel(ax, "ab"[j], -0.12 if j == 0 else -0.06)
        for m in ("ESM2_650M_LogReg", "HMMER3_train_only", "MMseqs2_1NN", "AAC+DPC"):
            d = {r["identity_bin"]: r for r in rows if r["rule"] == rule and r["model"] == m}
            xs = [i for i, b in enumerate(bins) if b in d]
            acc = np.array([float(d[bins[i]]["accuracy_abstain_as_error"]) for i in xs])
            n = np.array([int(d[bins[i]]["n"]) for i in xs])
            ci = np.array([ps.wilson(int(round(a * k)), k) for a, k in zip(acc, n)])
            acc = np.array([round(a * k) / k for a, k in zip(acc, n)])
            lab, c = ARM[m]
            off = {"ESM2_650M_LogReg": -0.09, "HMMER3_train_only": -0.03, "MMseqs2_1NN": 0.03, "AAC+DPC": 0.09}[m]
            ax.errorbar(np.array(xs) + off, acc, yerr=[np.maximum(0, acc - ci[:, 0]), np.maximum(0, ci[:, 1] - acc)], fmt="o-", color=c, ms=3.8, lw=1.2, elinewidth=0.7, capsize=0, label=lab)
        ax.set_ylim(0, 1.04)
        ax.set_title("domainJ (primary design)" if rule == "domainJ" else "domainP (sensitivity design)", pad=5)
        ps.grid(ax, "y")
        if j == 0:
            ax.set_ylabel("Accuracy, abstention = error\n(Wilson 95% interval)")
            _h, _l = ax.get_legend_handles_labels()
            fig.legend(_h, _l, loc="lower center", ncol=4, fontsize=6, bbox_to_anchor=(0.5, -0.05))
        else:
            ax.tick_params(labelleft=False)
        d = {r["identity_bin"]: int(r["n"]) for r in rows if r["rule"] == rule and r["model"] == "ESM2_650M_LogReg"}
        axn.bar(range(len(bins)), [d.get(b, 0) for b in bins], color="#cbd5e1", width=0.6)
        for i, b in enumerate(bins):
            axn.text(i, d.get(b, 0) + 20, str(d.get(b, 0)), ha="center", fontsize=5.6, color=ps.MUTED)
        axn.set_xticks(range(len(bins)))
        axn.set_xticklabels(bins)
        axn.set_ylim(0, 1000)
        axn.set_xlabel("Identity to nearest training domain")
        if j == 0:
            axn.set_ylabel("Test domains")
        else:
            axn.tick_params(labelleft=False)
    ps.save(fig, FIG, "fig3_accuracy_by_identity")


# ---------------------------------------------------------------- F4 hierarchy
def f4_hierarchy():
    rows = rd(R2 / "tables/s3_hierarchy_all_arms.csv")
    levels = [("lectin_fold", "Fold"), ("lectin_class", "Class"), ("lectin_family", "Family")]
    order = ["ESM2_650M_LogReg", "ESM2_35M_LogReg", "MMseqs2_1NN", "HMMER3_train_only", "AAC+DPC"]
    fig, axs = plt.subplots(1, 3, figsize=(ps.W2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.1))
    for ax, (lv, lab), L in zip(axs, levels, "abc"):
        ps.panel(ax, L, -0.04)
        for i, m in enumerate(order):
            r = next((x for x in rows if x["level"] == lv and x["model"] == m), None)
            if not r:
                continue
            f, lo, hi = float(r["macro_f1"]), float(r["ci95_lo"]), float(r["ci95_hi"])
            nm, c = ARM[m]
            ax.plot([lo, hi], [i, i], color=c, lw=2.2, solid_capstyle="butt", alpha=0.45)
            ax.scatter(f, i, s=30, color=c, zorder=3, edgecolor="white", lw=0.5)
            ax.text(1.03, i, f"{f:.2f}", va="center", fontsize=5.8, color=c)
            if r["coverage"] and float(r["coverage"]) < 0.995:
                ax.text(0.02, i + 0.34, f"coverage {float(r['coverage']):.2f}", fontsize=5, color=ps.MUTED)
        nc = next((x["n_classes"] for x in rows if x["level"] == lv), "")
        ax.set_title(f"{lab} level ({nc} classes)", pad=5)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Macro-F1 (cluster-bootstrap 95% CI)")
        ps.grid(ax, "x")
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels([ARM[m][0] for m in order])
    axs[0].invert_yaxis()
    ps.save(fig, FIG, "fig4_hierarchy_levels")


# ---------------------------------------------------------------- F5 the earlier curation atlas outcomes
def f5_p3():
    rows = rd(R2 / "tables/s3_atlas_identity_stratified_outcomes.csv")
    outcomes = [("correct", "correct", OI["green"]), ("wrong_label", "wrong label", OI["vermillion"]), ("assigned_Other", "assigned 'Other'", OI["orange"]), ("abstained", "abstained", "#9ca3af")]
    groups = ["Legume L-type", "Jacalin-related", "Monocot GNA-like", "Hevein/Chitin-binding", "Ricin-B"]
    gk = {"Legume L-type": "Legume L-type", "Jacalin-related": "Jacalin-related", "Monocot GNA-like": "Monocot GNA-like", "Hevein/Chitin-binding": "Hevein/Chitin-binding", "Ricin-B": "Ricin-B"}
    fig, axs = plt.subplots(1, 3, figsize=(ps.W2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.1))
    for ax, b, L in zip(axs, ("<30%", "30-90%", ">=90%"), "abc"):
        ps.panel(ax, L, -0.04)
        tot_all = 0
        for i, g in enumerate(groups):
            tot = sum(int(r["count"]) for r in rows if r["level"] == "lectin_family" and r["identity_to_benchmark"] == b and r["atlas_group"] == gk[g])
            tot_all += tot
            left = 0
            for o, _, c in outcomes:
                v = sum(int(r["count"]) for r in rows if r["level"] == "lectin_family" and r["identity_to_benchmark"] == b and r["atlas_group"] == gk[g] and r["outcome"] == o)
                f = v / tot if tot else 0
                ax.barh(i, f, left=left, color=c, height=0.62, edgecolor="white", lw=0.5)
                if f > 0.1:
                    ax.text(left + f / 2, i, f"{f * 100:.0f}%", ha="center", va="center", fontsize=5.4, color="white")
                left += f
            ax.text(1.02, i, f"n={tot}", va="center", fontsize=5.4, color=ps.MUTED)
        ax.set_xlim(0, 1.16)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "50%", "100%"])
        cnt = lambda o: sum(int(r["count"]) for r in rows if r["level"] == "lectin_family" and r["identity_to_benchmark"] == b and r["outcome"] == o and r["atlas_group"] in gk)
        ax.set_title(f"Identity to benchmark data: {b.replace('>=', '≥')}\nn = {tot_all}: {100 * cnt('correct') / tot_all:.0f}% correct, {100 * cnt('abstained') / tot_all:.0f}% abstained", pad=5, fontsize=6.4)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(groups)))
    axs[0].set_yticklabels(groups)
    axs[0].invert_yaxis()
    fig.legend(handles=[Patch(fc=c, label=l) for _, l, c in outcomes], ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=6)
    ps.save(fig, FIG, "fig5_atlas_outcomes")


# ---------------------------------------------------------------- F6 PLM panel and LoRA
def f6_plm_lora():
    r1 = rd(R1 / "tables/s2_extra_plms_summary.csv")
    r5 = {(r["design"], r["model"]): r for r in rd(P7 / "stage6/outputs/tables/s6_plm_panel_ci.csv")}
    models = [("ESM-2 8M", "ESM2_8M", "ESM-2 8M"), ("ESM-2 35M", "ESM2_35M", "ESM-2 35M"), ("ESM-2 150M", "ESM2_150M", "ESM-2 150M"), ("ESM-2 650M", "ESM2_650M", "ESM-2 650M"),
              ("ESM-2 3B", None, "ESM-2 3B"), ("ProtBert 420M", "ProtBert_420M", "ProtBert"), ("ProtT5-XL", None, "ProtT5-XL"), ("Ankh-base", None, "Ankh-base")]
    colour = lambda lab: OI["blue"] if lab.startswith("ESM") else OI["orange"] if lab.startswith("Ankh") else OI["purple"]
    fig = plt.figure(figsize=(ps.W2, 3.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.3, 1.15], wspace=0.3, left=0.075, right=0.99, bottom=0.2, top=0.88)  # column 3 is empty: room for the two-line labels of panel c
    axs = []
    for k, (design, reg, ttl) in enumerate((("full_30pct", "full_30pct", "Full-length, 30% cluster-disjoint"), ("domainJ", None, "Domain level (domainJ design)"))):
        ax = fig.add_subplot(gs[0, k], sharey=axs[0] if axs else None)
        axs.append(ax)
        ps.panel_badge(ax, "ab"[k], -0.16 if k == 0 else -0.08, 1.08)
        for i, (lab, key, short) in enumerate(models):
            r = r5.get((design, lab))
            if r is None and reg and key:
                x = next((x for x in r1 if x["regime"] == reg and x["model"] == key), None)
                r = {"macro_f1": x["macro_f1"], "ci_low": x["ci95_lo"], "ci_high": x["ci95_hi"]} if x else None
            if r is None:
                ax.text(0.02, i, "not evaluated", va="center", fontsize=5.2, color=ps.MUTED, style="italic")
                continue
            f, lo, hi = float(r["macro_f1"]), float(r["ci_low"]), float(r["ci_high"]); c = colour(lab)
            ax.plot([lo, hi], [i, i], color=c, lw=2.2, alpha=0.4, solid_capstyle="butt")
            ax.scatter(f, i, s=28, color=c, zorder=3, edgecolor="white", lw=0.5)
            ax.text(1.02, i, f"{f:.2f}", va="center", fontsize=5.6, color=c)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Macro-F1 (cluster-bootstrap 95% CI)")
        ax.set_title(ttl, pad=6)
        ps.grid(ax, "x")
    axs[0].set_yticks(range(len(models)))
    axs[0].set_yticklabels([m[2] for m in models])
    axs[0].invert_yaxis()
    axs[1].tick_params(labelleft=False)
    ax = fig.add_subplot(gs[0, 3])
    ps.panel_badge(ax, "c", -0.42, 1.08)
    lr = rd(R2 / "tables/s3_lora_closure_per_seed.csv")
    lr.sort(key=lambda r: (r["rule"] != "domain_strict30", float(r["min_class_train_n"]), -float(r["frozen_logreg_test_macro_f1"])))
    for i, r in enumerate(lr):
        a_, b_ = float(r["frozen_logreg_test_macro_f1"]), float(r["lora_test_macro_f1"])
        col = OI["vermillion"] if r["lora_collapsed"] == "True" else "#9ca3af"
        ax.plot([a_, b_], [i, i], color=col, lw=1.2, alpha=0.8, zorder=1)
        ax.scatter(a_, i, s=22, facecolor="white", edgecolor=OI["blue"], lw=1.0, zorder=3)
        ax.scatter(b_, i, s=22, color=col, zorder=3)
    ax.set_yticks(range(len(lr)))
    ax.set_yticklabels([("Strict" if r["rule"] == "domain_strict30" else "domainJ") + f", seed {r['seed']}\nsmallest class n={r['min_class_train_n']}" for r in lr], fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Test Macro-F1, ESM-2 35M")
    ax.set_title("LoRA vs frozen probe, per seed", pad=6)
    ax.axhline(4.5, color=ps.GRID, lw=0.8)
    ps.grid(ax, "x")
    ax.legend(handles=[Line2D([], [], marker="o", color=OI["blue"], mfc="white", ls="", ms=4.5, label="frozen probe"), Line2D([], [], marker="o", color=OI["vermillion"], ls="", ms=4.5, label="LoRA, collapsed"),
                       Line2D([], [], marker="o", color="#9ca3af", ls="", ms=4.5, label="LoRA, no collapse")], loc="upper center", bbox_to_anchor=(0.35, -0.2), fontsize=5.6, ncol=3, columnspacing=0.8)
    ps.save(fig, FIG, "fig6_plm_panel_and_lora")


# ---------------------------------------------------------------- F7 XAI
def f7_xai():
    rows = rd(R2 / "tables/s3_xai_holo_contacts.csv")
    occ = np.array([float(r["occlusion_auroc"]) for r in rows])
    rnd = np.array([float(r["random_auroc"]) for r in rows])
    hyd = np.array([float(r["hydropathy_auroc"]) for r in rows])
    fam = [r["family"] for r in rows]
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(ps.W2, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.0], wspace=0.42, left=0.06, right=0.99, bottom=0.17, top=0.88)
    ax = fig.add_subplot(gs[0, 0])
    ps.panel(ax, "a", -0.22)
    data = [("Occlusion\nsaliency", occ, OI["blue"]), ("Hydropathy\ncontrol", hyd, OI["orange"]), ("Random\nscores", rnd, "#9ca3af")]
    for i, (lab, v, c) in enumerate(data):
        parts = ax.violinplot([v], positions=[i], widths=0.8, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(c); b.set_alpha(0.22); b.set_edgecolor("none")
        ax.scatter(rng.normal(i, 0.07, len(v)), v, s=6, color=c, alpha=0.65, lw=0)
        boot = [np.mean(rng.choice(v, len(v))) for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ax.plot([i, i], [lo, hi], color=ps.INK, lw=1.6)
        ax.scatter(i, v.mean(), s=22, color="white", edgecolor=ps.INK, zorder=5)
        ax.text(i + 0.12, v.mean(), f"{v.mean():.3f}", fontsize=5.6, va="center")
    ax.axhline(0.5, color=ps.INK, lw=0.6, ls=(0, (3, 3)))
    ax.set_xticks(range(3))
    ax.set_xticklabels([d[0] for d in data])
    ax.set_ylabel(f"AUROC vs carbohydrate-contact residues\n(n = {len(rows)} structures; mean, bootstrap 95% CI)")
    ax.set_title("Saliency does not locate the sugar site", pad=6)
    ps.grid(ax, "y")
    ax = fig.add_subplot(gs[0, 1])
    ps.panel(ax, "b", -0.2)
    ax.plot([0.1, 0.9], [0.1, 0.9], color=ps.GRID, lw=1)
    for f, (lab, c) in FAMS.items():
        idx = [i for i, x in enumerate(fam) if x == f]
        if idx:
            ax.scatter(hyd[idx], occ[idx], s=14, color=c, edgecolor="white", lw=0.3, label=f"{lab} (n={len(idx)})", alpha=0.9)
    ax.axhline(0.5, color=ps.MUTED, lw=0.5)
    ax.axvline(0.5, color=ps.MUTED, lw=0.5)
    ax.set_xlabel("Hydropathy-control AUROC")
    ax.set_ylabel("Occlusion-saliency AUROC")
    ax.set_title("Per structure: occlusion vs control", pad=6)
    ax.set_xlim(0.35, 0.8)
    ax.set_ylim(0.1, 0.9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=5.6, columnspacing=0.8, handletextpad=0.2)
    ps.grid(ax, "both")
    ax = fig.add_subplot(gs[0, 2])
    ps.panel(ax, "c", -0.2)
    fl = [(f, FAMS[f][0], FAMS[f][1]) for f in FAMS if any(x == f for x in fam)]
    for i, (f, lab, c) in enumerate(fl):
        v = occ[[k for k, x in enumerate(fam) if x == f]]
        h = hyd[[k for k, x in enumerate(fam) if x == f]]
        ax.scatter(np.full(len(v), i) + rng.normal(0, 0.06, len(v)) - 0.12, v, s=7, color=c, alpha=0.7, lw=0)
        ax.scatter(np.full(len(h), i) + rng.normal(0, 0.06, len(h)) + 0.12, h, s=7, color=c, alpha=0.7, lw=0, marker="s")
        ax.plot([i - 0.28, i - 0.0], [v.mean()] * 2, color=ps.INK, lw=1.2)
        ax.plot([i + 0.0, i + 0.28], [h.mean()] * 2, color=ps.INK, lw=1.2, ls=(0, (2, 1)))
    ax.axhline(0.5, color=ps.INK, lw=0.6, ls=(0, (3, 3)))
    ax.set_xticks(range(len(fl)))
    ax.set_xticklabels([f"{l}\n(n={sum(1 for x in fam if x == f)})" for f, l, _ in fl])
    ax.set_ylabel("AUROC")
    ax.set_title("By lectin family (circle: occlusion, square: control)", pad=6, fontsize=6.6)
    ps.grid(ax, "y")
    ps.save(fig, FIG, "fig7_saliency_vs_contacts")


# ---------------------------------------------------------------- F8 binding-site gallery (PyMOL renders)
def f8_gallery():
    from PIL import Image

    renders = sorted((FIG / "_render").glob("*.png"))
    if not renders:
        return
    rows = {r["pdb_id"]: r for r in rd(R2 / "tables/s3_xai_holo_contacts.csv")}
    info = []
    for p in renders:
        pdb = p.stem.split("_")[1]
        r = rows[pdb]
        info.append((r["family"], p, r))
    order = [f for f in FAMS if any(i[0] == f for i in info)]
    info.sort(key=lambda t: order.index(t[0]))
    fig, axs = plt.subplots(2, 2, figsize=(ps.W15 * 1.2, 5.4), gridspec_kw=dict(wspace=0.06, hspace=0.22))
    for ax, (f, p, r), L in zip(axs.ravel(), info, "abcd"):
        im = Image.open(p).convert("RGB")
        a = np.asarray(im).astype(int)
        mask = (a < 243).any(axis=2)
        ys, xs = np.where(mask)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        padx, pady = int(0.05 * (x1 - x0)), int(0.05 * (y1 - y0))
        w, h = im.size
        ax.imshow(im.crop((max(0, x0 - padx), max(0, y0 - pady), min(w, x1 + padx), min(h, y1 + pady))))
        ax.axis("off")
        ps.panel(ax, L, 0.0, 1.0)
        ax.set_title(f"{FAMS[f][0]} lectin, PDB {r['pdb_id']} chain {r['chain']}", fontsize=7, loc="left", pad=3, x=0.04)
        ax.text(0.0, -0.02, f"{r['n_contact']} contact residues of {r['n_mapped']} mapped\nAUROC: occlusion {float(r['occlusion_auroc']):.2f}, hydropathy control {float(r['hydropathy_auroc']):.2f}", transform=ax.transAxes, fontsize=5.8, color=ps.MUTED, va="top")
    fig.legend(handles=[Patch(fc="#009e73", label="bound carbohydrate"), Patch(fc="#d55e00", label="residues within 5 Å of the sugar"), Patch(fc="#c9d2df", label="protein backbone and surface")],
               ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=6.5)
    ps.save(fig, FIG, "fig8_binding_site_gallery", png_dpi=300)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (f1_forest, f2_domain, f3_identity, f4_hierarchy, f5_p3, f6_plm_lora, f7_xai, f8_gallery):
        try:
            f()
            print("ok", f.__name__)
        except Exception:
            import traceback

            traceback.print_exc()
            print("FAILED", f.__name__)


if __name__ == "__main__":
    main()

"""New figures for the BMC manuscript, all drawn from saved predictions and embeddings:
 fig12 shared errors (UpSet-style), fig13 clade interaction matrix, fig14 prediction recovery after domain interventions, fig15 embedding displacement field.
Run with python inside the analysis container (firesimulations/md-analysis:2.11.0-r1), project root mounted as the working directory."""
from __future__ import annotations
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "figure_style"))
import pubstyle as ps  # noqa: E402
ps.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

P7 = ROOT / "lectin_plm_benchmark"; R5 = P7 / "stage6/outputs"; FIG = R5 / "figures/publication"; FIG.mkdir(parents=True, exist_ok=True)
OI = ps.OI
rd = lambda p: list(csv.DictReader(p.open(encoding="utf-8")))
FAMS = ["Legume lectin (L-type)", "GNA-like (monocot)", "Jacalin-related", "Hevein / chitin-binding"]
FCOL = {FAMS[0]: OI["blue"], FAMS[1]: OI["green"], FAMS[2]: OI["orange"], FAMS[3]: OI["purple"], "other": "#9ca3af"}
L_RK = set(json.loads((P7 / "stage5/data/e3/rk_ids.json").read_text())["L_rk"]); G_RK = set(json.loads((P7 / "stage5/data/e3/rk_ids.json").read_text())["G_rk"])


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ fig12: shared errors
def fig12() -> None:
    rows = [r for r in rd(P7 / "submission/Additional_file_3_held_out_predictions.csv") if r["split_design"] == "full_30pct"]
    M = [("esm2_650m_LogReg", "ESM-2 650M"), ("ProtT5_XL_LogReg", "ProtT5-XL"), ("HMMER3_train_only", "HMMER3"), ("MMseqs2_1NN", "MMseqs2 1-NN"), ("MMseqs2_iter3", "Iterative MMseqs2")]
    err = defaultdict(dict); info = {}
    for r in rows:
        k = (r["seed"], r["record_id"])
        if r["model"] in dict(M): err[k][r["model"]] = r["predicted_label"] != r["true_label"]; info[k] = (r["record_id"], r["cluster_id"])
    pat = Counter(); detail = defaultdict(lambda: {"rk": 0, "prot": set(), "clu": set()}); tot = Counter()
    for k, e in err.items():
        key = tuple(int(e[m]) for m, _ in M)
        for j, v in enumerate(key): tot[j] += v
        if not any(key): continue
        pat[key] += 1; d = detail[key]; d["rk"] += info[k][0] in L_RK; d["prot"].add(info[k][0]); d["clu"].add(info[k][1])
    top = [k for k, _ in pat.most_common(7)]
    write(R5 / "tables/s6_shared_errors.csv", [{"methods_in_error": "; ".join(n for (m, n), v in zip(M, k) if v), "prediction_instances": pat[k], "unique_proteins": len(detail[k]["prot"]), "clusters": len(detail[k]["clu"]),
                                              "instances_from_L_type_receptor_kinase_cluster": detail[k]["rk"]} for k, _ in pat.most_common()])
    fig = plt.figure(figsize=(ps.W2, 3.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.5, 1.7], height_ratios=[1.25, 1], wspace=0.04, hspace=0.06, left=0.17, right=0.98, top=0.9, bottom=0.2)
    axb = fig.add_subplot(gs[0, 1]); axd = fig.add_subplot(gs[1, 1], sharex=axb); axt = fig.add_subplot(gs[1, 0])
    x = np.arange(len(top)); rk = np.array([detail[k]["rk"] for k in top]); allc = np.array([pat[k] for k in top])
    axb.bar(x, rk, color=OI["vermillion"], width=0.62); axb.bar(x, allc - rk, bottom=rk, color="#6f8fb3", width=0.62)
    plural = lambda n, w: f"{n} {w}" if n == 1 else f"{n} {w}s"
    for i, k in enumerate(top): axb.text(i, allc[i] + 3, f"{allc[i]}\n{plural(len(detail[k]['prot']), 'protein')}\n{plural(len(detail[k]['clu']), 'cluster')}", ha="center", va="bottom", fontsize=5.2, color=ps.INK, linespacing=1.0)
    axb.set_ylim(0, allc.max() * 1.45); axb.set_ylabel("Prediction instances\nwith this error set"); axb.tick_params(labelbottom=False); ps.grid(axb, "y"); ps.panel_badge(axb, "a", -0.1, 1.04)
    for i, k in enumerate(top):
        on = [j for j, v in enumerate(k) if v]
        for j in range(len(M)): axd.scatter(i, j, s=24, color=OI["vermillion"] if j in on else "#e5e7eb", zorder=3, lw=0)
        if len(on) > 1: axd.plot([i, i], [min(on), max(on)], color=OI["vermillion"], lw=1.6, zorder=2)
    axd.set_yticks([]); axd.set_xticks([]); axd.set_ylim(len(M) - 0.5, -0.5); axd.set_xlim(-1.9, len(top) - 0.4)
    for j, (_, n) in enumerate(M): axd.text(-0.5, j, n, ha="right", va="center", fontsize=6)
    for s in ("top", "right", "left", "bottom"): axd.spines[s].set_visible(False)
    axd.tick_params(length=0)
    axt.barh(range(len(M)), [tot[j] for j in range(len(M))], color="#9ca3af", height=0.55); axt.invert_yaxis(); axt.set_yticks([]); axt.invert_xaxis(); axt.set_xlabel("Errors per method\n(prediction instances)")
    for j in range(len(M)): axt.text(tot[j] + 3, j, str(tot[j]), va="center", ha="right", fontsize=5.4)
    for s in ("top", "left"): axt.spines[s].set_visible(False)
    ps.panel_badge(axt, "b", 0.0, 1.04)
    fig.legend(handles=[Patch(color=OI["vermillion"], label="from the 46 L-type receptor kinases (one cluster)"), Patch(color="#6f8fb3", label="all other proteins")], loc="lower center", ncol=2, bbox_to_anchor=(0.58, 0.0), fontsize=6)
    ps.save(fig, FIG, "fig12_shared_errors"); plt.close(fig)


# ------------------------------------------------------------------ fig13: clade interaction matrix
def fig13() -> None:
    S = {(r["train"], r["type"], r["arm"], r["input"]): r for r in rd(P7 / "stage5/outputs/tables/s5_e3_summary.csv")}
    order = ["none", "G", "L", "both"]; xl = ["none", "G only", "L only", "both"]
    arms = [("ESM2_650M", "ESM-2 650M"), ("MMseqs2_1NN", "MMseqs2 1-NN"), ("HMMER3", "HMMER3")]
    rows = [(a, n, i, il) for a, n in arms for i, il in (("full", "full length"), ("region", "lectin region"))]
    cmap = LinearSegmentedColormap.from_list("rk", [OI["vermillion"], "#f7f4ef", OI["blue"]])
    fig, axs = plt.subplots(1, 2, figsize=(ps.W2, 3.0), gridspec_kw=dict(wspace=0.12, left=0.14, right=0.98, top=0.88, bottom=0.25))
    for ax, t, ttl, letter in zip(axs, ("L-type", "G-type"), ("L-type receptor-kinase clusters", "G-type receptor-kinase clusters"), "ab"):
        Z = np.array([[float(S[(c, t, a, i)]["accuracy"]) for c in order] for a, _, i, _ in rows])
        ax.imshow(Z, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for y in range(Z.shape[0]):
            for x in range(Z.shape[1]): ax.text(x, y, f"{Z[y, x]:.2f}", ha="center", va="center", fontsize=6.2, color="white" if Z[y, x] < 0.25 or Z[y, x] > 0.85 else ps.INK)
        bad = {"L-type": 1, "G-type": 2}[t]
        ax.add_patch(Rectangle((bad - 0.5, -0.5), 1, len(rows), fill=False, ec=ps.INK, lw=1.0))
        ax.set_xticks(range(4)); ax.set_xticklabels(xl); ax.set_xlabel("Receptor-kinase types kept in training")
        ax.set_yticks(range(len(rows)))
        if t == "L-type": ax.set_yticklabels([f"{n}\n{il}" for _, n, _, il in rows], fontsize=5.8)
        else: ax.tick_params(labelleft=False)
        for y in (1.5, 3.5): ax.axhline(y, color="white", lw=2)
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0); ps.title(ax, ttl, fontsize=6.8); ps.panel_badge(ax, letter, -0.2 if t == "L-type" else -0.06, 1.06)
    cax = fig.add_axes([0.38, 0.1, 0.3, 0.025]); sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)); cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.set_label("Accuracy", fontsize=6); cb.outline.set_visible(False)
    fig.text(0.72, 0.105, "outlined: test type absent, other type present", fontsize=5.6, color=ps.MUTED, va="center")
    ps.save(fig, FIG, "fig13_clade_matrix"); plt.close(fig)


# ------------------------------------------------------------------ fig14: prediction recovery (alluvial)
def ribbon(ax, x0, x1, y0a, y0b, y1a, y1b, color):
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), fc=color, ec="none", alpha=0.45, lw=0))


def fig14() -> None:
    R = [r for r in rd(P7 / "stage4/outputs/tables/s4_intervention_predictions.csv") if r["id"] in L_RK and r["variant"] in ("orig", "a", "b", "c")]
    stages = [("orig", "unchanged"), ("a", "lectin region only"), ("b", "kinase region deleted"), ("c", "lectin region deleted")]
    cats = [FAMS[0], FAMS[1], FAMS[2], "other"]; cn = {FAMS[0]: "Legume (correct)", FAMS[1]: "GNA-like", FAMS[2]: "Jacalin", "other": "other / abstain"}
    cat = lambda p: p if p in cats else "other"
    arms = [("ESM2_650M", "ESM-2 650M"), ("MMseqs2_1NN", "MMseqs2 1-NN"), ("HMMER3", "HMMER3"), ("iterative_MMseqs2", "Iterative MMseqs2")]
    fig, axs = plt.subplots(2, 2, figsize=(ps.W2, 4.0), gridspec_kw=dict(hspace=0.5, wspace=0.12, left=0.03, right=0.99, top=0.93, bottom=0.14)); out = []
    for ax, (a, an), letter in zip(axs.ravel(), arms, "abcd"):
        pred = {v: {(r["seed"], r["id"]): cat(r["pred"]) for r in R if r["arm"] == a and r["variant"] == v} for v, _ in stages}; keys = sorted(pred["orig"]); N = len(keys)
        xs = np.arange(len(stages)) * 1.0; w = 0.22; pos = {}
        for s, (v, _) in enumerate(stages):
            cnt = Counter(pred[v][k] for k in keys); y = 0
            for c in cats:
                h = cnt.get(c, 0) / N; pos[(s, c)] = [y, y + h, y]; ax.add_patch(Rectangle((xs[s] - w / 2, y), w, h, fc=FCOL[c], ec="white", lw=0.4))
                if h > 0.09: ax.text(xs[s], y + h / 2, f"{h:.0%}", ha="center", va="center", fontsize=5.2, color="white")
                y += h
            out.append({"method": an, "stage": stages[s][1], **{cn[c]: cnt.get(c, 0) for c in cats}, "pairs": N})
        for s in range(len(stages) - 1):
            flow = Counter((pred[stages[s][0]][k], pred[stages[s + 1][0]][k]) for k in keys); out_off = {c: pos[(s, c)][0] for c in cats}; in_off = {c: pos[(s + 1, c)][0] for c in cats}
            for c1 in cats:
                for c2 in cats:
                    n = flow.get((c1, c2), 0)
                    if not n: continue
                    h = n / N; ribbon(ax, xs[s] + w / 2, xs[s + 1] - w / 2, out_off[c1], out_off[c1] + h, in_off[c2], in_off[c2] + h, FCOL[c1]); out_off[c1] += h; in_off[c2] += h
        ax.set_xlim(-0.35, len(stages) - 0.65); ax.set_ylim(0, 1); ax.invert_yaxis(); ax.axis("off")
        ps.title(ax, an, x=0.08, fontsize=7); ps.panel_badge(ax, letter, -0.02, 1.02)
        for s, (_, lab) in enumerate(stages): ax.text(xs[s], 1.04, ps.wrap_label(lab).replace("\n", "\n"), ha="center", va="top", fontsize=5.6, color=ps.MUTED)
    write(R5 / "tables/s6_recovery_flows.csv", out)
    fig.legend(handles=[Patch(color=FCOL[c], label=cn[c]) for c in cats], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=6)
    ps.save(fig, FIG, "fig14_recovery_alluvial"); plt.close(fig)


# ------------------------------------------------------------------ fig15: embedding displacement
def cos(a, b):
    return 1 - (a @ b.T) / (np.linalg.norm(a, axis=-1)[:, None] * np.linalg.norm(b, axis=-1)[None, :])


def displacement_data():
    from sklearn.decomposition import PCA
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text()); E = np.load(P7 / "stage5/data/e3/bench_layer33.npy")
    idx = {i: k for k, i in enumerate(ids)}; lab = json.loads((P7 / "stage4/data/e2/ref_labels.json").read_text())
    z = np.load(P7 / "stage4/data/variant_embeddings.npz", allow_pickle=True); ve = dict(zip(z["ids"].tolist(), z["emb"]))
    rkall = L_RK | G_RK; free = [i for i in ids if i in lab and i not in rkall]
    Lk = sorted(i for i in L_RK if f"{i}|a" in ve and f"{i}|b" in ve and i in idx)
    X = lambda l: np.stack(l)
    orig = X([E[idx[i]] for i in Lk]); lect = X([ve[f"{i}|a"] for i in Lk]); kdel = X([ve[f"{i}|b"] for i in Lk])
    cen = {"Legume lectins (kinase-free)": X([E[idx[i]] for i in free if lab[i] == FAMS[0]]).mean(0), "G-type receptor kinases": X([E[idx[i]] for i in G_RK if i in idx]).mean(0)}
    pca = PCA(2, random_state=0).fit(X([E[idx[i]] for i in ids if i in lab]))
    bg = pca.transform(X([E[idx[i]] for i in ids if i in lab and i not in rkall])); fam_of = [lab[i] for i in ids if i in lab and i not in rkall]
    gr = pca.transform(X([E[idx[i]] for i in G_RK if i in idx]))
    return pca, bg, fam_of, gr, orig, lect, kdel, cen


def draw_displacement(ax, ax2, data, badge_dx=(-0.14, -0.52)):
    pca, bg, fam_of, gr, orig, lect, kdel, cen = data
    for f in FAMS: m = np.array([x == f for x in fam_of]); ax.scatter(bg[m, 0], bg[m, 1], s=6, color=FCOL[f], alpha=0.35, lw=0)
    ax.scatter(gr[:, 0], gr[:, 1], s=14, marker="*", color=ps.INK, lw=0)
    po, pl, pk = pca.transform(orig), pca.transform(lect), pca.transform(kdel)
    for a, b in zip(po, pk): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.4, color=OI["vermillion"], alpha=0.5, mutation_scale=4))
    for a, b in zip(po, pl): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.4, color=OI["blue"], alpha=0.5, mutation_scale=4))
    ax.scatter(po[:, 0], po[:, 1], s=10, facecolor="white", edgecolor=ps.INK, lw=0.6, zorder=4); ax.scatter(pk[:, 0], pk[:, 1], s=8, color=OI["vermillion"], lw=0, zorder=4); ax.scatter(pl[:, 0], pl[:, 1], s=8, color=OI["blue"], lw=0, zorder=4)
    ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}% of variance)"); ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}%)"); ps.title(ax, "46 L-type receptor kinases", fontsize=6.8)
    names = list(cen); inputs = [("unchanged", orig, ps.INK), ("kinase deleted", kdel, OI["vermillion"]), ("lectin region only", lect, OI["blue"])]; rows = []
    for yy, nm in enumerate(names):
        for k, (il, A, col) in enumerate(inputs):
            d = cos(A, cen[nm][None, :])[:, 0]; ax2.scatter(d.mean(), yy + (k - 1) * 0.22, s=22, color=col, zorder=3); ax2.plot([np.percentile(d, 2.5), np.percentile(d, 97.5)], [yy + (k - 1) * 0.22] * 2, color=col, lw=1.2, alpha=0.5)
            rows.append({"centroid": nm, "input": il, "mean_cosine_distance": round(float(d.mean()), 4), "p2_5": round(float(np.percentile(d, 2.5)), 4), "p97_5": round(float(np.percentile(d, 97.5)), 4), "n": len(d)})
    write(R5 / "tables/s6_embedding_displacement.csv", rows)
    ax2.set_yticks(range(len(names))); ax2.set_yticklabels([ps.wrap_label(n) for n in names]); ax2.set_ylim(1.6, -0.6); ax2.set_xlabel("Cosine distance to centroid\n(mean and 2.5 to 97.5 percentile)"); ps.grid(ax2, "x"); ps.title(ax2, "Distance to class centroids", fontsize=6.8)
    return [Line2D([], [], marker="o", color="w", mfc="white", mec=ps.INK, ms=4, label="unchanged"), Line2D([], [], marker="o", color="w", mfc=OI["vermillion"], ms=4, label="kinase region deleted"), Line2D([], [], marker="o", color="w", mfc=OI["blue"], ms=4, label="lectin region only"),
            Line2D([], [], marker="*", color="w", mfc=ps.INK, ms=6, label="G-type receptor kinases (benchmark)"), Line2D([], [], marker="o", color="w", mfc=FCOL[FAMS[0]], alpha=0.6, ms=4, label="kinase-free benchmark lectins (colour = family)")]


def fig10() -> None:
    from collections import defaultdict as dd
    agg = dd(lambda: dd(list))
    for r in rd(P7 / "stage5/outputs/tables/s5_e3_dosage.csv"): agg[int(r["k"])]["ESM"].append(float(r["acc_ESM2_650M"])); agg[int(r["k"])]["MM"].append(float(r["acc_MMseqs2_1NN"]))
    ks = sorted(agg); fig = plt.figure(figsize=(ps.W2, 3.5)); gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.2, 0.9], wspace=0.42, left=0.065, right=0.985, top=0.9, bottom=0.27)
    ax = fig.add_subplot(gs[0]); ps.grid(ax); ps.panel_badge(ax, "a", -0.26, 1.06); xs = np.arange(len(ks))
    for key, nm, col in (("ESM", "ESM-2 650M probe", OI["blue"]), ("MM", "MMseqs2 1-NN", OI["orange"])):
        m = [np.mean(agg[k][key]) for k in ks]; lo = [np.percentile(agg[k][key], 2.5) for k in ks]; hi = [np.percentile(agg[k][key], 97.5) for k in ks]
        ax.fill_between(xs, lo, hi, color=col, alpha=0.2, lw=0); ax.plot(xs, m, color=col, marker="o", ms=3.5, lw=1.2, label=nm)
    ax.set_xticks(xs); ax.set_xticklabels(ks); ax.set_xlabel("L-type receptor-kinase clusters\nadded to training (k)"); ax.set_ylabel("Accuracy on held-out L-type clusters"); ax.set_ylim(0, 1.04); ax.legend(loc="lower right", fontsize=5.6); ps.title(ax, "Clade dosage (30 draws per k)", fontsize=6.8)
    ax1 = fig.add_subplot(gs[1]); ax2 = fig.add_subplot(gs[2]); ps.panel_badge(ax1, "b", -0.2, 1.06); ps.panel_badge(ax2, "c", -0.62, 1.06)
    h = draw_displacement(ax1, ax2, displacement_data())
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), fontsize=5.8, columnspacing=1.4)
    ps.save(fig, FIG, "fig10_dosage_displacement"); plt.close(fig)


if __name__ == "__main__":
    for f in sys.argv[1:] or ("fig12", "fig13", "fig14", "fig10"): globals()[f](); print("ok", f)

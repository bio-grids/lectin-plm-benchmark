"""stage 5 publication figures (run in firesimulations/md-analysis:2.11.0-r1):
 Fig 9  anatomy of the shortcut: AlphaFold renders + architecture barcode with alignment-localization bars (46 L-type, 49 G-type receptor kinases)
 Fig 10 clade ablation on independent clusters: training-set schematic, ladders per arm (full vs lectin-region crop), alluvial of calls
 Fig 11 clade-dosage curve and ESM-2 embedding map (full-length -> lectin-region crop arrows)"""
from __future__ import annotations
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "figure_style"))
import pubstyle as ps
ps.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Patch
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
import matplotlib.image as mpimg
P7 = ROOT / "lectin_plm_benchmark"; R3, R4 = P7 / "stage4/outputs", P7 / "stage5"
FIG = R4 / "outputs/figures/publication"; FIG.mkdir(parents=True, exist_ok=True)
OI = ps.OI
C_LEC, C_TM, C_KIN, C_GREY = OI["blue"], OI["purple"], OI["vermillion"], "#c9ced6"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
FCOL = {FAMS[0]: OI["green"], FAMS[1]: OI["purple"], FAMS[2]: OI["orange"], FAMS[3]: OI["blue"]}
FSHORT = {FAMS[0]: "GNA-like", FAMS[1]: "Hevein", FAMS[2]: "Jacalin", FAMS[3]: "Legume"}
rd = lambda p: list(csv.DictReader(p.open()))

def trim(img):
    a = img[..., 3] if img.shape[2] == 4 else (img.min(2) < 0.98)
    ys, xs = np.where(a > 0.05)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

def save(fig, name):
    for ext in ("pdf", "png", "svg"): fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=600 if ext == "png" else None)
    plt.close(fig)

# ------------------------------------------------------------------ Fig 9
def fig9():
    meta = {r["id"]: r for r in rd(R3 / "tables/s4_variant_meta.csv")}
    tm = {r["id"]: r for r in rd(R4 / "outputs/tables/s5_tm_annotation.csv")}
    al = defaultdict(list)
    for r in rd(R3 / "tables/s4_alignment_localization.csv"):
        if r["tool"] == "MMseqs2" and r["hit_kind"] == "best_cross_family" and r["frac_kinase"] != "": al[r["id"]].append((float(r["frac_kinase"]), float(r["frac_lectin"])))
    lab = json.loads((P7 / "stage4/data/e2/ref_labels.json").read_text())
    fig = plt.figure(figsize=(ps.W2, 5.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.16, 1.3], wspace=0.06, hspace=0.3)
    for k, (acc, ttl) in enumerate((("O81292", "L-type LecRK (O81292, AlphaFold)"), ("Q9SXB4", "G-type LecRK (Q9SXB4, AlphaFold)"))):
        ax = fig.add_subplot(gs[0, k]); ax.imshow(trim(mpimg.imread(R4 / f"outputs/figures/publication/_render/rk_{acc}.png"))); ax.axis("off"); ax.set_title(ttl, fontsize=7, loc="center")
        if k == 0: ps.panel(ax, "a", dx=0.0, dy=0.98)
    axl = fig.add_subplot(gs[1, :]); axl.axis("off")
    axl.legend(handles=[Patch(color=C_LEC, label="lectin region"), Patch(color=C_TM, label="transmembrane helix"), Patch(color=C_KIN, label="kinase domain"), Patch(color=C_GREY, label="other / linker")], loc="center", ncol=4, fontsize=7, columnspacing=2.5, handlelength=1.6)
    for row, (fam, ttl, letter) in enumerate(((FAMS[3], "L-type receptor kinases (n = 46; one cluster)", "b"), (FAMS[0], "G-type receptor kinases (n = 49; one cluster)", "c"))):
        ax = fig.add_subplot(gs[2, row])
        ids = [i for i, t in tm.items() if t["family"] == fam]; ids.sort(key=lambda i: int(meta[i]["length"]))
        for y, i in enumerate(ids):
            m = meta[i]; L = int(m["length"])
            ax.add_patch(Rectangle((0, y), L, 0.8, color=C_GREY, lw=0))
            ax.add_patch(Rectangle((int(m["lectin_start"]), y), int(m["lectin_end"]) - int(m["lectin_start"]), 0.8, color=C_LEC, lw=0))
            if tm[i]["tm_regions"]:
                a, b = [int(x) for x in tm[i]["tm_regions"].split(";")[0].split("-")]; ax.add_patch(Rectangle((a, y), b - a, 0.8, color=C_TM, lw=0))
            ax.add_patch(Rectangle((int(m["kinase_start"]), y), int(m["kinase_end"]) - int(m["kinase_start"]), 0.8, color=C_KIN, lw=0))
        ax.set_xlim(0, 1050 if row == 0 else 1050); ax.set_ylim(0, len(ids)); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_title(ttl, fontsize=7, loc="center")
        ax.set_xlabel("residue position")
        ps.panel(ax, letter, dx=0.0)
        ax.set_xlim(0, 1120); ax.set_ylim(0, len(ids) + 6)
        for y, i in enumerate(ids):
            if al.get(i):
                fk, fl = np.median([x[0] for x in al[i]]), np.median([x[1] for x in al[i]]); x0, W = 920, 180
                ax.add_patch(Rectangle((x0, y), fk * W, 0.8, color=C_KIN, lw=0)); ax.add_patch(Rectangle((x0 + fk * W, y), fl * W, 0.8, color=C_LEC, lw=0)); ax.add_patch(Rectangle((x0 + (fk + fl) * W, y), (1 - fk - fl) * W, 0.8, color=C_GREY, lw=0))
        if row == 0: ax.text(1010, len(ids) + 0.8, "best cross-family\nalignment lands in", ha="center", va="bottom", fontsize=5.6, color=ps.MUTED)
        else: ax.text(1010, len(ids) * 0.5, "no cross-family\nhit exists:\nevery best hit\nis GNA-like", ha="center", va="center", fontsize=5.8, color=ps.MUTED)
    save(fig, "fig9_architecture_anatomy")

# ------------------------------------------------------------------ Fig 10
def fig10():
    S = {(r["train"], r["type"], r["arm"], r["input"]): r for r in rd(R4 / "outputs/tables/s5_e3_summary.csv")}
    order = ["none", "G", "L", "both"]; xl = ["none", "G only", "L only", "both"]
    arms = [("ESM2_650M", "ESM-2 650M", OI["blue"], "o"), ("MMseqs2_1NN", "MMseqs2 1-NN", OI["orange"], "s"), ("HMMER3", "HMMER3", OI["vermillion"], "^")]
    fig = plt.figure(figsize=(ps.W2, 4.0)); gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9], height_ratios=[0.62, 1.2], hspace=0.5, wspace=0.3)
    # a: schematic
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 4.0); ax.set_ylim(0, 1); ax.axis("off"); ps.panel(ax, "a", dx=0.0, dy=0.95)
    for k, (c, lbl) in enumerate(zip(order, ("training: no receptor kinase (RK)", "training: G-type RK only", "training: L-type RK only", "training: both RK types"))):
        x0 = k + 0.04; ax.add_patch(FancyBboxPatch((x0, 0.08), 0.9, 0.62, boxstyle="round,pad=0.01,rounding_size=0.04", fc="#f6f7f9", ec=ps.GRID, lw=0.6))
        for j, (fam, nm) in enumerate(((FAMS[3], "Legume"), (FAMS[0], "GNA"))):
            ax.add_patch(Rectangle((x0 + 0.06 + j * 0.43, 0.38), 0.36, 0.2, color=FCOL[fam], lw=0)); ax.text(x0 + 0.24 + j * 0.43, 0.48, nm, ha="center", va="center", fontsize=5.5, color="white")
            has = (fam == FAMS[3] and c in ("L", "both")) or (fam == FAMS[0] and c in ("G", "both"))
            ax.add_patch(Rectangle((x0 + 0.06 + j * 0.43, 0.14), 0.36, 0.16, color=C_KIN if has else "white", ec=C_KIN, lw=0.6, ls="-" if has else (0, (2, 2))))
            ax.text(x0 + 0.24 + j * 0.43, 0.22, "+ kinase" if has else "no kinase", ha="center", va="center", fontsize=5, color="white" if has else C_KIN)
        ax.text(x0 + 0.45, 0.82, lbl, ha="center", va="center", fontsize=6.3)
    ax.text(2.0, 0.995, "benchmark sequences kept in the training set (ablation by receptor-kinase type)", ha="center", va="bottom", fontsize=6.5, color=ps.MUTED)
    # b, c ladders
    for col, (t, ttl, letter) in enumerate((("L-type", "L-type RK clusters\n197 full-length, 213 crops", "b"), ("G-type", "G-type RK clusters\n139 full-length, 177 crops", "c"))):
        ax = fig.add_subplot(gs[1, col]); ps.grid(ax); ps.panel(ax, letter)
        for a, nm, colr, mk in arms:
            for inp, ls, al_, mfc in (("full", "-", 1.0, colr), ("region", (0, (3, 2)), 0.65, "white")):
                ys = [float(S[(c, t, a, inp)]["accuracy"]) for c in order]; lo = [float(S[(c, t, a, inp)]["lo"]) for c in order]; hi = [float(S[(c, t, a, inp)]["hi"]) for c in order]
                dx = {"ESM2_650M": -0.06, "MMseqs2_1NN": 0, "HMMER3": 0.06}[a] + (0.0 if inp == "full" else 0.0)
                xs = np.arange(4) + dx
                ax.errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - np.array(ys)], color=colr, lw=1.0 if inp == "full" else 0.8, ls=ls, alpha=al_, marker=mk, ms=3.6, mfc=mfc, mec=colr, capsize=1.2, elinewidth=0.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(xl); ax.set_ylim(-0.02, 1.05); ax.set_xlim(-0.4, 3.4); ax.set_ylabel("accuracy" if col == 0 else ""); ps.title(ax, ttl, fontsize=6.8)
        bad = {"L-type": 1, "G-type": 2}[t]; ax.axvspan(bad - 0.38, bad + 0.38, color=OI["vermillion"], alpha=0.07, lw=0)
        ax.set_xlabel("receptor-kinase types kept in training")
    ax = fig.add_subplot(gs[1, 2]); ps.panel(ax, "d"); ps.grid(ax, "x")
    P = rd(R4 / "outputs/tables/s5_e3_predictions.csv")
    cats = [(FAMS[3], "Legume (correct)"), (FAMS[0], "GNA-like"), (FAMS[2], "Jacalin"), (FAMS[1], "Hevein")]
    for yy, (inp, nm) in enumerate((("region", "lectin-region\ncrop"), ("full", "full-length\ninput"))):
        cnt = Counter(r["pred"] for r in P if r["train"] == "G" and r["type"] == "L-type" and r["arm"] == "ESM2_650M" and r["input"] == inp); tot = sum(cnt.values()); x0 = 0
        for c, lbl in cats:
            w = cnt.get(c, 0) / tot
            if w > 0:
                ax.barh(yy, w, left=x0, color=FCOL[c], height=0.55, lw=0)
                if w > 0.08: ax.text(x0 + w / 2, yy, f"{w:.0%}", ha="center", va="center", fontsize=6, color="white")
            x0 += w
    ax.set_yticks([0, 1]); ax.set_yticklabels(["lectin-region\ncrop", "full-length\ninput"]); ax.set_xlim(0, 1); ax.set_xlabel("share of calls"); ps.title(ax, "ESM-2 650M, L-type RK clusters,\nG-type RK only in training", fontsize=6.3)
    ax.legend(handles=[Patch(color=FCOL[c], label=l) for c, l in cats], loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=5.8)
    h = [Line2D([], [], color="k", ls="-", marker="o", ms=3, label="full-length"), Line2D([], [], color="k", ls=(0, (3, 2)), marker="o", mfc="white", ms=3, label="lectin-region crop")] + [Line2D([], [], color=c, marker=m, ls="", ms=3.6, label=n) for _, n, c, m in arms]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.36, -0.08), fontsize=6.3)
    save(fig, "fig10_clade_ablation")

# ------------------------------------------------------------------ Fig 11
def fig11():
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    D = list(csv.DictReader((R4 / "outputs/tables/s5_e3_dosage.csv").open())); agg = defaultdict(lambda: defaultdict(list))
    for r in D:
        agg[int(r["k"])]["ESM"].append(float(r["acc_ESM2_650M"])); agg[int(r["k"])]["MM"].append(float(r["acc_MMseqs2_1NN"]))
    ks = sorted(agg); fig = plt.figure(figsize=(ps.W2, 3.7)); gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.2)
    ax = fig.add_subplot(gs[0]); ps.grid(ax); ps.panel(ax, "a"); xs = np.arange(len(ks))
    for key, nm, col in (("ESM", "ESM-2 650M probe", OI["blue"]), ("MM", "MMseqs2 1-NN", OI["orange"])):
        m = [np.mean(agg[k][key]) for k in ks]; lo = [np.percentile(agg[k][key], 2.5) for k in ks]; hi = [np.percentile(agg[k][key], 97.5) for k in ks]
        ax.fill_between(xs, lo, hi, color=col, alpha=0.2, lw=0); ax.plot(xs, m, color=col, marker="o", ms=3.5, lw=1.2, label=nm)
    ax.set_xticks(xs); ax.set_xticklabels(ks); ax.set_xlabel("L-type receptor-kinase clusters added to training (k)"); ax.set_ylabel("accuracy on held-out L-type RK clusters"); ax.set_ylim(0, 1.04)
    ax.annotate("one added cluster\nrecovers most of the loss", xy=(1, np.mean(agg[1]["ESM"])), xytext=(2.6, 0.28), fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5, color=ps.MUTED))
    ax.legend(loc="lower right"); ps.title(ax, "Clade dosage (30 draws per k)", fontsize=6.8)
    # map
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text())
    E = np.load(R4 / "data/e3/bench_layer33.npy")
    lab = json.loads((P7 / "stage4/data/e2/ref_labels.json").read_text()); rk = json.loads((R4 / "data/e3/rk_ids.json").read_text()); rks = set(rk["L_rk"]) | set(rk["G_rk"])
    z = np.load(R4 / "data/e3/rep_embeddings.npz", allow_pickle=True); emb = dict(zip(z["keys"].tolist(), z["vals"]))
    bid = [i for i in ids if i in lab]; Xb = E[[ids.index(i) for i in bid]]
    Lk = sorted(k[:-5] for k in emb if k.startswith("L-type|") and k.endswith("|full") and k[:-5] + "|region" in emb)
    Xf = np.stack([emb[k + "|full"] for k in Lk]); Xr = np.stack([emb[k + "|region"] for k in Lk])
    allX = np.vstack([Xb, Xf, Xr]); Zs = StandardScaler().fit_transform(allX); P = PCA(50, random_state=0).fit_transform(Zs)
    T = TSNE(2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(P)
    Tb, Tf, Tr = T[:len(bid)], T[len(bid):len(bid) + len(Lk)], T[len(bid) + len(Lk):]
    ax = fig.add_subplot(gs[1]); ps.panel(ax, "b"); ax.axis("off")
    for fam in FAMS:
        msk = np.array([lab[i] == fam and i not in rks for i in bid]); ax.scatter(Tb[msk, 0], Tb[msk, 1], s=7, color=FCOL[fam], alpha=0.65, lw=0, label=f"{FSHORT[fam]} (kinase-free)")
    msk = np.array([i in rks for i in bid]); ax.scatter(Tb[msk, 0], Tb[msk, 1], s=22, marker="*", color="#1b1f24", lw=0, label="benchmark receptor kinases")
    for a, b in zip(Tf, Tr): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.3, color=OI["vermillion"], alpha=0.22, mutation_scale=4))
    ax.scatter(Tf[:, 0], Tf[:, 1], s=9, facecolor="white", edgecolor=OI["vermillion"], lw=0.5, label="L-type RK, full length (n = %d)" % len(Lk)); ax.scatter(Tr[:, 0], Tr[:, 1], s=9, color=FCOL[FAMS[3]], edgecolor="white", lw=0.3, label="same, lectin-region crop")
    h_, l_ = ax.get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12), fontsize=6.3, markerscale=1.3, columnspacing=1.8)
    ps.title(ax, "ESM-2 650M embedding space (t-SNE)", fontsize=6.8)
    save(fig, "fig11_dosage_and_embedding_map")

def fig11b():
    """t-SNE panel alone (descriptive companion of the displacement analysis in the main figure)."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text()); E = np.load(R4 / "data/e3/bench_layer33.npy")
    lab = json.loads((P7 / "stage4/data/e2/ref_labels.json").read_text()); rk = json.loads((R4 / "data/e3/rk_ids.json").read_text()); rks = set(rk["L_rk"]) | set(rk["G_rk"])
    z = np.load(R4 / "data/e3/rep_embeddings.npz", allow_pickle=True); emb = dict(zip(z["keys"].tolist(), z["vals"]))
    bid = [i for i in ids if i in lab]; Xb = E[[ids.index(i) for i in bid]]
    Lk = sorted(k[:-5] for k in emb if k.startswith("L-type|") and k.endswith("|full") and k[:-5] + "|region" in emb)
    Xf = np.stack([emb[k + "|full"] for k in Lk]); Xr = np.stack([emb[k + "|region"] for k in Lk])
    P = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(np.vstack([Xb, Xf, Xr])))
    T = TSNE(2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(P)
    Tb, Tf, Tr = T[:len(bid)], T[len(bid):len(bid) + len(Lk)], T[len(bid) + len(Lk):]
    fig = plt.figure(figsize=(ps.W15, 3.6)); ax = fig.add_axes([0.02, 0.2, 0.96, 0.7]); ax.axis("off"); ps.panel(ax, "a", dx=0.0)
    for fam in FAMS:
        msk = np.array([lab[i] == fam and i not in rks for i in bid]); ax.scatter(Tb[msk, 0], Tb[msk, 1], s=7, color=FCOL[fam], alpha=0.65, lw=0, label=f"{FSHORT[fam]} (kinase-free)")
    msk = np.array([i in rks for i in bid]); ax.scatter(Tb[msk, 0], Tb[msk, 1], s=22, marker="*", color="#1b1f24", lw=0, label="benchmark receptor kinases")
    for a_, b_ in zip(Tf, Tr): ax.annotate("", xy=b_, xytext=a_, arrowprops=dict(arrowstyle="-|>", lw=0.3, color=OI["vermillion"], alpha=0.22, mutation_scale=4))
    ax.scatter(Tf[:, 0], Tf[:, 1], s=9, facecolor="white", edgecolor=OI["vermillion"], lw=0.5, label="L-type RK, full length (n = %d)" % len(Lk)); ax.scatter(Tr[:, 0], Tr[:, 1], s=9, color=FCOL[FAMS[3]], edgecolor="white", lw=0.3, label="same, lectin-region crop")
    h_, l_ = ax.get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=6.3, markerscale=1.3, columnspacing=1.8)
    save(fig, "fig11_tsne")

if __name__ == "__main__":
    for f in sys.argv[1:] or ("fig9", "fig10", "fig11", "fig11b"): globals()[f]()

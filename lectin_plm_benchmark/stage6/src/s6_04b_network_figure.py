"""Where the best MMseqs2 hits of the legume L-type and GNA-like benchmark sequences point (whole sequences, and receptor kinases reduced to their lectin region);
hits of a receptor kinase to members of its own receptor-kinase cluster are not counted. Drawn from the MMseqs2 hits of s6_04a. Run with python inside the analysis container (firesimulations/md-analysis:2.11.0-r1), project root as working directory."""
from __future__ import annotations
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import networkx as nx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "figure_style"))
import pubstyle as ps  # noqa: E402
ps.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

P7 = ROOT / "lectin_plm_benchmark"; D = P7 / "stage6/data/network"; OUT = P7 / "stage6/outputs"; FIG = OUT / "figures/publication"; OI = ps.OI; TOPK = 5
FAM = {"Legume lectin (L-type)": ("Legume L-type", OI["blue"]), "GNA-like (monocot)": ("GNA-like", OI["green"])}
rk = json.loads((P7 / "stage5/data/e3/rk_ids.json").read_text()); L_RK, G_RK = set(rk["L_rk"]), set(rk["G_rk"])
fam = {r["id"]: r["family"] for r in csv.DictReader((D / "nodes.tsv").open(), delimiter="\t")}


def hits(name: str) -> dict[str, list[tuple[str, float]]]:
    h = defaultdict(list)
    for l in (D / f"{name}_hits.tsv").read_text().splitlines():
        q, t, pid, bits = l.split("\t")[:4]
        same_group = (q in L_RK and t in L_RK) or (q in G_RK and t in G_RK)  # sequences of the same receptor-kinase cluster are not counted as neighbours
        if q != t and not same_group: h[q].append((t, float(bits)))
    return {q: sorted(v, key=lambda x: -x[1])[:TOPK] for q, v in h.items()}


def graph(h) -> nx.Graph:
    G = nx.Graph(); G.add_nodes_from(fam)
    for q, v in h.items():
        for t, b in v: G.add_edge(q, t, w=max(G.get_edge_data(q, t, {}).get("w", 0), b / 1000.0))
    return G


def share_gna(h, ids) -> float:
    n = g = 0
    for q in ids:
        for t, _ in h.get(q, []): n += 1; g += fam[t] == "GNA-like (monocot)"
    return g / n if n else float("nan")


def main() -> None:
    res, rows = {}, []
    for name, lab in (("full", "whole sequences"), ("lectin_only", "receptor kinases as lectin region")):
        h = hits(name); res[name] = (h, graph(h))
        for grp, ids in (("46 L-type receptor kinases", L_RK & set(fam)), ("49 G-type receptor kinases", G_RK & set(fam)), ("kinase-free legume L-type", {i for i in fam if fam[i] == "Legume lectin (L-type)" and i not in L_RK}), ("kinase-free GNA-like", {i for i in fam if fam[i] == "GNA-like (monocot)" and i not in G_RK})):
            rows.append({"input": lab, "group": grp, "n_nodes": len(ids), "top_hits_scored": sum(len(h.get(i, [])) for i in ids), "share_of_top_hits_to_GNA_like": round(share_gna(h, ids), 4)})
    with (OUT / "tables/s6_network_edges.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig, ax = plt.subplots(figsize=(ps.W15, 2.9)); fig.subplots_adjust(left=0.27, right=0.97, top=0.9, bottom=0.27)
    groups = ["46 L-type receptor kinases", "49 G-type receptor kinases", "kinase-free legume L-type", "kinase-free GNA-like"]
    inputs = (("whole sequences", ps.INK, "whole sequences"), ("receptor kinases as lectin region", OI["blue"], "receptor kinases cut to their lectin region"))
    for j, g in enumerate(groups):
        for m, (lab, c, _) in enumerate(inputs):
            r = next(r for r in rows if r["input"] == lab and r["group"] == g); v = r["share_of_top_hits_to_GNA_like"]; y = j + (m - 0.5) * 0.36
            ax.barh(y, v, height=0.32, color=c); ax.text(v + 0.02, y, f"{v:.0%}  (n = {r['top_hits_scored']} hits)", va="center", fontsize=5.6)
    ax.set_yticks(range(len(groups))); ax.set_yticklabels([ps.wrap_label(g.replace("kinase-free ", "kinase-free\n")) for g in groups]); ax.invert_yaxis(); ax.set_xlim(0, 1.45); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Share of the five best hits that are GNA-like sequences"); ps.grid(ax, "x")
    fig.legend(handles=[Patch(color=c, label=l) for _, c, l in inputs], loc="lower center", ncol=2, bbox_to_anchor=(0.6, 0.0), fontsize=6)
    ps.save(fig, FIG, "fig16_similarity_hits"); plt.close(fig)
    for r in rows: print(r)

if __name__ == "__main__": main()

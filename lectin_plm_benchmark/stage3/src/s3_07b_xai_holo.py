"""residue-level occlusion attribution vs carbohydrate contacts on sugar-bound PDB structures (redo of stage 2 XAI).

Why a redo: in stage 2 (`s2_11`) the value reported as `xai_contact_auroc` falls back to the *hydropathy control* whenever a precomputed
saliency vector is missing, and saliency was sliced by position instead of being mapped onto PDB residues. stage 3 computes occlusion
saliency for every record, maps PDB chain residues onto the UniProt record by local alignment, and keeps the controls separate.

Method
  * Probe: ESM-2 650M mean-pooled embedding -> LogReg (4 families). Five cluster-grouped folds; a record is scored by a model that
    did not see its 30% cluster (no self-leakage).
  * Saliency of a residue = mean drop in the predicted-family probability when 15-aa windows covering it (stride 5) are replaced by <mask>.
  * Contact label: residue with any heavy atom within 5.0 A of any sugar heavy atom in the same entry.
  * Per-structure AUROC; controls: random scores (mean of 20 shuffles) and hydropathy; cluster-bootstrap CI over 30% clusters.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from Bio import BiopythonWarning  # noqa: F401
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import MMCIFParser, NeighborSearch
from Bio.SeqUtils import seq1
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R2 = P7 / "stage3"
OUT_T, OUT_M = R2 / "outputs" / "tables", R2 / "outputs" / "metrics"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
SUGAR = {"MAN", "BMA", "AMA", "NAG", "GAL", "GLC", "FUC", "SIA", "NGA", "NDG", "XYP", "XYS", "GCU", "FUL", "RAM", "LAT", "BGC", "A2G", "MMA", "GLA", "NAA", "BGP", "B6D", "GAF", "FRU", "SUC", "LMT", "MAL", "MTL"}
HYDRO = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
WIN, STRIDE = 15, 5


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
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8"))}
    seqs = read_fasta(P7 / "data/processed/lectin_full_dedup.fasta")
    ids = json.loads((P7 / "data/processed/embeddings/full_ids.json").read_text())
    idx = {s: i for i, s in enumerate(ids)}
    E = load_file(str(P7 / "data/processed/embeddings/esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    choice = json.loads((R2 / "data/holo_choice.json").read_text())
    clus = {r["id"]: r["cluster_id"] for r in csv.DictReader((R2 / "data/frozen_splits/hier_lectin_family_seed42.csv").open())}

    elig = [i for i in ids if master[i]["lectin_family"] in FAMS]
    cl_list = sorted({clus[i] for i in elig})
    rng = np.random.default_rng(11)
    perm = list(rng.permutation(cl_list))
    fold_of_cl = {c: k % 5 for k, c in enumerate(perm)}
    fold = {i: fold_of_cl[clus[i]] for i in elig}
    models = []
    for k in range(5):
        tr = [i for i in elig if fold[i] != k]
        sc = StandardScaler().fit(E[[idx[i] for i in tr]])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=k).fit(sc.transform(E[[idx[i] for i in tr]]), [master[i]["lectin_family"] for i in tr])
        models.append((sc, clf))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    esm = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16).to(dev).eval()
    mask_id = tok.mask_token_id

    def embed_batch(token_batches: list[list[int]]) -> np.ndarray:
        L = max(len(t) for t in token_batches)
        ii = torch.full((len(token_batches), L), tok.pad_token_id)
        am = torch.zeros((len(token_batches), L), dtype=torch.long)
        for r, t in enumerate(token_batches):
            ii[r, : len(t)] = torch.tensor(t)
            am[r, : len(t)] = 1
        with torch.no_grad():
            h = esm(input_ids=ii.to(dev), attention_mask=am.to(dev)).last_hidden_state.float()
        m = am.to(dev).unsqueeze(-1).float()
        return ((h * m).sum(1) / m.sum(1)).cpu().numpy()

    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score = -10, -0.5
    parser = MMCIFParser(QUIET=True)

    rows, skipped = [], {}
    cos_checks = []
    for rid, info in sorted(choice.items()):
        if rid not in fold:
            skipped[rid] = "family_not_in_4_class_probe"
            continue
        S = seqs[rid]
        if len(S) > 1022:
            skipped[rid] = "longer_than_1022"
            continue
        try:
            st = parser.get_structure(rid, str(R2 / "data/holo_pdbs" / f"{info['pdb']}.cif"))
        except Exception:
            skipped[rid] = "parse_error"
            continue
        model = st[0]
        sugar_atoms = [a for r in model.get_residues() if r.get_resname() in SUGAR for a in r if a.element != "H"]
        if not sugar_atoms:
            skipped[rid] = "no_sugar"
            continue
        ns = NeighborSearch(sugar_atoms)
        best = None
        for ch in model:
            res = [r for r in ch if r.id[0] == " "]
            if len(res) < 30:
                continue
            cs = "".join(seq1(r.get_resname(), custom_map={"MSE": "M"}) or "X" for r in res)
            al = aligner.align(S, cs)[0]
            ident = n_al = 0
            mp = {}
            for (a0, a1), (b0, b1) in zip(*al.aligned):
                for k in range(a1 - a0):
                    n_al += 1
                    if S[a0 + k] == cs[b0 + k]:
                        ident += 1
                    mp[b0 + k] = a0 + k
            if n_al < 0.5 * len(cs) or ident / max(1, n_al) < 0.9:
                continue
            contact = []
            for ri in range(len(res)):
                c = 0
                for at in res[ri]:
                    if at.element != "H" and ns.search(at.coord, 5.0):
                        c = 1
                        break
                contact.append(c)
            if sum(contact) >= 3 and (best is None or sum(contact) > best[0]):
                best = (sum(contact), ch.id, res, mp, contact, cs)
        if best is None:
            skipped[rid] = "no_alignable_chain_with_contacts"
            continue
        _, chain_id, res, mp, contact, cs = best

        sc, clf = models[fold[rid]]
        toks = tok(S, add_special_tokens=True)["input_ids"]
        base_e = embed_batch([toks])
        cos_checks.append(float(np.dot(base_e[0], E[idx[rid]]) / (np.linalg.norm(base_e[0]) * np.linalg.norm(E[idx[rid]]))))
        cls = list(clf.classes_).index(master[rid]["lectin_family"])
        p0 = clf.predict_proba(sc.transform(base_e))[0, cls]
        starts = list(range(0, max(1, len(S) - WIN + 1), STRIDE))
        if starts[-1] + WIN < len(S):
            starts.append(len(S) - WIN)
        batches = []
        for a in starts:
            t = list(toks)
            for p in range(a, min(len(S), a + WIN)):
                t[p + 1] = mask_id
            batches.append(t)
        drops = np.zeros(len(batches))
        for b in range(0, len(batches), 16):
            e = embed_batch(batches[b : b + 16])
            drops[b : b + 16] = p0 - clf.predict_proba(sc.transform(e))[:, cls]
        sal = np.zeros(len(S))
        cnt = np.zeros(len(S))
        for a, d in zip(starts, drops):
            sal[a : a + WIN] += d
            cnt[a : a + WIN] += 1
        sal /= np.maximum(cnt, 1)

        ys, ss, hs = [], [], []
        for k in range(len(res)):
            if k in mp:
                ys.append(contact[k])
                ss.append(sal[mp[k]])
                hs.append(-abs(HYDRO.get(cs[k], 0.0)))
        if len(ys) < 30 or sum(ys) < 3 or sum(ys) > len(ys) - 3:
            skipped[rid] = "too_few_mapped_contacts"
            continue
        r_aucs = [roc_auc_score(ys, np.random.default_rng(s).random(len(ys))) for s in range(20)]
        rows.append({"record_id": rid, "family": master[rid]["lectin_family"], "pdb_id": info["pdb"], "chain": chain_id, "cluster_id": clus[rid], "n_mapped": len(ys),
                     "n_contact": int(sum(ys)), "occlusion_auroc": round(float(roc_auc_score(ys, ss)), 4), "random_auroc": round(float(np.mean(r_aucs)), 4),
                     "hydropathy_auroc": round(float(roc_auc_score(ys, hs)), 4), "p_family_base": round(float(p0), 4)})
        print(rows[-1], flush=True)

    with (OUT_T / "s3_xai_holo_contacts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def boot(vals: list[float], cl: list[str]) -> tuple[float, float, float]:
        by: dict[str, list[float]] = {}
        for v, c in zip(vals, cl):
            by.setdefault(c, []).append(v)
        keys = sorted(by)
        r = np.random.default_rng(5)
        bs = [np.mean([x for k in r.choice(keys, size=len(keys), replace=True) for x in by[str(k)]]) for _ in range(2000)]
        return float(np.mean(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    cl = [r["cluster_id"] for r in rows]
    summ = {"n_structures": len(rows), "n_clusters": len(set(cl)), "skipped": {k: v for k, v in skipped.items()},
            "n_skipped": len(skipped), "embedding_recompute_cosine_min": round(min(cos_checks), 4) if cos_checks else None}
    for key in ("occlusion_auroc", "random_auroc", "hydropathy_auroc"):
        m, lo, hi = boot([r[key] for r in rows], cl)
        summ[key] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    diff = [r["occlusion_auroc"] - r["hydropathy_auroc"] for r in rows]
    m, lo, hi = boot(diff, cl)
    summ["occlusion_minus_hydropathy"] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    summ["frac_structures_occlusion_gt_0.5"] = round(float(np.mean([r["occlusion_auroc"] > 0.5 for r in rows])), 3)
    (OUT_M / "s3_xai_holo_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

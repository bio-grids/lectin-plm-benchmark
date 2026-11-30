"""& Quantitative residue XAI (occlusion + gradient-norm), 5 controls, and gemmi PDB contact mapping."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
SPLIT_DIR = PROC_DIR / "frozen_splits"
INTERIM_DIR = P7 / "data" / "interim"
OUT_TABLES = P7 / "outputs" / "tables"
OUT_METRICS = P7 / "outputs" / "metrics"


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur, buf = "", []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                seqs[cur] = "".join(buf)
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        seqs[cur] = "".join(buf)
    return seqs


def run_xai_gpu() -> None:
    import torch
    from safetensors.torch import load_file
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModel, AutoTokenizer

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    full_seqs = read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    # Load seed42 train+val and test
    s42 = list(csv.DictReader((SPLIT_DIR / "full_30pct_seed42.csv").open("r", encoding="utf-8")))
    tr_ids = [(r["id"], r["label"]) for r in s42 if r["split"] in ("train", "val")]
    te_ids = [(r["id"], r["label"]) for r in s42 if r["split"] == "test"]

    # Load precomputed embeddings for 650M (L33 & L12) and 35M (L12)
    f_ids = json.loads((EMB_DIR / "full_ids.json").read_text(encoding="utf-8"))
    st_650 = load_file(str(EMB_DIR / "esm2_650m_full_layers.safetensors"))
    st_35 = load_file(str(EMB_DIR / "esm2_35m_full_layers.safetensors"))
    emb_650_33 = {sid: st_650["layer_33"].numpy()[i] for i, sid in enumerate(f_ids)}
    emb_650_12 = {sid: st_650["layer_12"].numpy()[i] for i, sid in enumerate(f_ids)}
    emb_35_12 = {sid: st_35["layer_12"].numpy()[i] for i, sid in enumerate(f_ids)}

    def fit_probe(emb_map: dict[str, np.ndarray]):
        X = np.vstack([emb_map[s] for s, _ in tr_ids])
        y = [lbl for _, lbl in tr_ids]
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42).fit(sc.transform(X), y)
        return sc, clf

    sc_650_33, clf_650_33 = fit_probe(emb_650_33)
    sc_650_12, clf_650_12 = fit_probe(emb_650_12)
    sc_35_12, clf_35_12 = fit_probe(emb_35_12)

    # Select balanced 20-protein panel (must have seq_len <= 1020 and clear non-domain flanking region >= 20 aa where possible, plus key PDBs)
    key_ids = ["PL_B3EWQ9", "PL_Q9ZTA9", "PL_P02866", "PL_P02872", "PL_P18670", "PL_P30617", "PL_P10968"]
    panel: list[str] = [k for k in key_ids if k in full_seqs and len(full_seqs[k]) <= 1020]
    # Add test proteins (both correct and incorrect if any) across families
    for sid, _ in te_ids:
        if sid not in panel and sid in full_seqs and len(full_seqs[sid]) <= 1020:
            panel.append(sid)
        if len(panel) >= 20:
            break
    # Top up from master if < 20
    for sid in sorted(full_seqs.keys()):
        if sid not in panel and len(full_seqs[sid]) <= 1020 and master[sid]["lectin_family"] in set(clf_650_33.classes_):
            dlen = int(master[sid]["domain_end"]) - int(master[sid]["domain_start"]) + 1
            if len(full_seqs[sid]) - dlen >= 20:
                panel.append(sid)
        if len(panel) >= 20:
            break

    tok_650 = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    mod_650 = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True).to(DEVICE).eval()
    tok_35 = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D", local_files_only=True)
    mod_35 = AutoModel.from_pretrained("facebook/esm2_t12_35M_UR50D", local_files_only=True).to(DEVICE).eval()

    def probe_prob(vec: np.ndarray, sc: StandardScaler, clf: LogisticRegression, cls_idx: int) -> float:
        return float(clf.predict_proba(sc.transform(vec.reshape(1, -1)))[0, cls_idx])

    def occlusion_map(model, tok, seq: str, sc, clf, layer_idx: int, win: int = 15, stride: int = 5) -> tuple[np.ndarray, int, bool]:
        L = len(seq)
        t_in = tok(seq, return_tensors="pt", add_special_tokens=True)
        t_in = {k: v.to(DEVICE) for k, v in t_in.items()}
        with torch.no_grad():
            out = model(**t_in, output_hidden_states=True)
            base_vec = out.hidden_states[layer_idx][0, 1 : L + 1].mean(dim=0).cpu().numpy()
        probs = clf.predict_proba(sc.transform(base_vec.reshape(1, -1)))[0]
        pred_idx = int(np.argmax(probs))
        base_p = float(probs[pred_idx])

        # Sliding-window <mask> occlusion
        mask_id = tok.mask_token_id
        res_scores = np.zeros(L, dtype=float)
        res_counts = np.zeros(L, dtype=float)
        starts = list(range(0, max(1, L - win + 1), stride))
        if starts[-1] + win < L:
            starts.append(max(0, L - win))

        batch_ids = []
        spans = []
        for s in starts:
            e = min(L, s + win)
            ids_c = t_in["input_ids"].clone()
            ids_c[0, s + 1 : e + 1] = mask_id
            batch_ids.append(ids_c)
            spans.append((s, e))

        # Run in batches of 16
        for b_s in range(0, len(batch_ids), 16):
            b_inp = torch.cat(batch_ids[b_s : b_s + 16], dim=0)
            b_att = torch.ones_like(b_inp)
            with torch.no_grad():
                bout = model(input_ids=b_inp, attention_mask=b_att, output_hidden_states=True)
                vecs = bout.hidden_states[layer_idx][:, 1 : L + 1].mean(dim=1).cpu().numpy()
            for j, vec in enumerate(vecs):
                dp = max(0.0, base_p - probe_prob(vec, sc, clf, pred_idx))
                s, e = spans[b_s + j]
                res_scores[s:e] += dp
                res_counts[s:e] += 1.0

        attr = res_scores / np.maximum(res_counts, 1.0)
        return attr, pred_idx, True

    def grad_norm_map(model, tok, seq: str, sc, clf, layer_idx: int, pred_idx: int) -> np.ndarray:
        L = len(seq)
        t_in = tok(seq, return_tensors="pt", add_special_tokens=True)
        input_ids = t_in["input_ids"].to(DEVICE)
        att = t_in["attention_mask"].to(DEVICE)
        emb_layer = model.embeddings.word_embeddings
        in_emb = emb_layer(input_ids).detach().requires_grad_(True)
        out = model(inputs_embeds=in_emb, attention_mask=att, output_hidden_states=True)
        vec = out.hidden_states[layer_idx][0, 1 : L + 1].mean(dim=0)
        # Linear probe logit direction in standardized space
        w_t = torch.tensor(clf.coef_[pred_idx] / sc.scale_, device=DEVICE, dtype=vec.dtype)
        score = torch.dot(vec, w_t)
        score.backward()
        gnorm = in_emb.grad[0, 1 : L + 1].norm(dim=-1).detach().cpu().numpy()
        return gnorm

    rng = np.random.default_rng(42)
    rows_out: list[dict[str, Any]] = []
    residue_maps: dict[str, dict[str, Any]] = {}

    for sid in panel:
        seq = full_seqs[sid]
        L = len(seq)
        d_start = int(master[sid]["domain_start"]) - 1
        d_end = int(master[sid]["domain_end"])
        dom_mask = np.zeros(L, dtype=bool)
        dom_mask[d_start:d_end] = True
        non_dom_mask = ~dom_mask

        attr_650_33, pred_idx, _ = occlusion_map(mod_650, tok_650, seq, sc_650_33, clf_650_33, 33)
        pred_lbl = str(clf_650_33.classes_[pred_idx])
        is_correct = (pred_lbl == master[sid]["lectin_family"])
        attr_650_12, _, _ = occlusion_map(mod_650, tok_650, seq, sc_650_12, clf_650_12, 12)
        attr_35_12, _, _ = occlusion_map(mod_35, tok_35, seq, sc_35_12, clf_35_12, 12)
        grad_650_33 = grad_norm_map(mod_650, tok_650, seq, sc_650_33, clf_650_33, 33, pred_idx)

        residue_maps[sid] = {
            "uniprot_acc": master[sid]["uniprot_acc"],
            "pdb_ids": master[sid]["pdb_ids"],
            "seq_len": L,
            "domain_start": d_start + 1,
            "domain_end": d_end,
            "occlusion_650_33": [round(float(x), 6) for x in attr_650_33],
            "grad_650_33": [round(float(x), 6) for x in grad_650_33],
        }

        def enrich(vec: np.ndarray) -> tuple[float, float, float]:
            mean_all = float(vec.mean()) + 1e-12
            mean_dom = float(vec[dom_mask].mean()) if dom_mask.any() else 0.0
            mean_non = float(vec[non_dom_mask].mean()) if non_dom_mask.any() else mean_all
            return mean_dom / mean_all, mean_non / mean_all, mean_dom / (mean_non + 1e-12)

        e_occ, e_non, e_ratio = enrich(attr_650_33)
        e_l12, _, _ = enrich(attr_650_12)
        e_35m, _, _ = enrich(attr_35_12)
        e_grad, _, _ = enrich(grad_650_33)

        # C1: 100 random same-length windows
        d_len = max(1, d_end - d_start)
        rand_es = []
        mean_all = float(attr_650_33.mean()) + 1e-12
        for _ in range(100):
            rs = int(rng.integers(0, max(1, L - d_len + 1)))
            rand_es.append(float(attr_650_33[rs : rs + d_len].mean()) / mean_all)

        rows_out.append(
            {
                "record_id": sid,
                "lectin_family": master[sid]["lectin_family"],
                "seq_len": L,
                "domain_len": d_len,
                "has_flanking_nondomain": bool(non_dom_mask.sum() >= 15),
                "correct_pred": is_correct,
                "E_dom_vs_all_occ_650_L33": round(e_occ, 4),
                "E_nondom_vs_all_occ_650_L33": round(e_non, 4),
                "E_dom_vs_nondom_ratio": round(e_ratio, 4),
                "C1_random_window_E_mean": round(float(np.mean(rand_es)), 4),
                "C3_grad_norm_E": round(e_grad, 4),
                "C5_layer12_650M_E": round(e_l12, 4),
                "C5_layer12_35M_E": round(e_35m, 4),
            }
        )

    with (OUT_TABLES / "xai_domain_enrichment_controls.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    (INTERIM_DIR / "xai_residue_maps.json").write_text(json.dumps(residue_maps), encoding="utf-8")
    print(json.dumps({"xai_panel_size": len(rows_out), "mean_E_occ_650_L33": round(float(np.mean([r["E_dom_vs_all_occ_650_L33"] for r in rows_out])), 4)}, indent=2))


def run_contacts_gemmi() -> None:
    import gemmi

    residue_maps = json.loads((INTERIM_DIR / "xai_residue_maps.json").read_text(encoding="utf-8"))
    # Map holo crystal structures from an earlier curation (read-only) to this study record_ids
    holo_specs = [
        ("PL_B3EWQ9", ROOT / "prior_curation" / "structures" / "3UJQ_tetramer_clean.pdb", "3UJQ"),
        ("PL_B3EWQ9", ROOT / "prior_curation" / "structures" / "3UJO_tetramer_clean.pdb", "3UJO"),
        ("PL_Q9ZTA9", ROOT / "prior_curation" / "structures" / "9VBW_tetramer_clean.pdb", "9VBW"),
    ]
    aa3to1 = {
        "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
        "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
        "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
        "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    }
    skip_ligs = {"HOH", "WAT", "SOL", "NA", "CL", "CA", "MN", "MG", "ZN", "SO4", "PO4", "GOL", "EDO", "ACT"}

    contact_rows: list[dict[str, Any]] = []
    for rid, pdb_path, pdb_code in holo_specs:
        if not pdb_path.exists() or rid not in residue_maps:
            continue
        st = gemmi.read_structure(str(pdb_path))
        model = st[0]
        ns = gemmi.NeighborSearch(model, st.cell, 6.0).populate()
        # Find ligand residues (non-protein, non-water/ion)
        chain_a = model[0]
        prot_res = [res for res in chain_a if res.name in aa3to1]
        contact_flags = []
        for res in prot_res:
            has_contact = False
            for atom in res:
                if atom.element.name == "H":
                    continue
                marks = ns.find_atoms(atom.pos, "\0", radius=5.0)
                for m in marks:
                    cra = m.to_cra(model)
                    if cra.residue.name not in aa3to1 and cra.residue.name not in skip_ligs and cra.atom.element.name != "H":
                        has_contact = True
                        break
                if has_contact:
                    break
            contact_flags.append(1 if has_contact else 0)

        # Align attribution map to chain_a length (truncate or pad to min len)
        occ = np.array(residue_maps[rid]["occlusion_650_33"], dtype=float)
        grad = np.array(residue_maps[rid]["grad_650_33"], dtype=float)
        # Map chain_a residues sequentially to domain or full sequence
        d_s = residue_maps[rid]["domain_start"] - 1
        n_use = min(len(contact_flags), len(occ) - d_s) if len(contact_flags) <= len(occ) else len(occ)
        y_c = np.array(contact_flags[:n_use])
        s_occ = occ[d_s : d_s + n_use] if len(contact_flags) <= len(occ) - d_s else occ[:n_use]
        s_grad = grad[d_s : d_s + n_use] if len(contact_flags) <= len(occ) - d_s else grad[:n_use]

        if y_c.sum() > 0 and (1 - y_c).sum() > 0:
            auroc_occ = float(roc_auc_score(y_c, s_occ))
            auroc_grad = float(roc_auc_score(y_c, s_grad))
            k15 = max(1, int(round(0.15 * len(y_c))))
            top15_occ = float(y_c[np.argsort(-s_occ)[:k15]].mean() / (y_c.mean() + 1e-12))
            top15_grad = float(y_c[np.argsort(-s_grad)[:k15]].mean() / (y_c.mean() + 1e-12))
        else:
            auroc_occ, auroc_grad, top15_occ, top15_grad = 0.5, 0.5, 1.0, 1.0

        contact_rows.append(
            {
                "record_id": rid,
                "pdb_id": pdb_code,
                "n_residues_mapped": int(n_use),
                "n_contact_residues_5A": int(y_c.sum()),
                "auroc_occlusion": round(auroc_occ, 4),
                "auroc_grad_norm": round(auroc_grad, 4),
                "top15_enrichment_occlusion": round(top15_occ, 3),
                "top15_enrichment_grad_norm": round(top15_grad, 3),
            }
        )

    with (OUT_TABLES / "xai_pdb_contact_mapping.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(contact_rows[0].keys()))
        w.writeheader()
        w.writerows(contact_rows)

    xai_rows = list(csv.DictReader((OUT_TABLES / "xai_domain_enrichment_controls.csv").open("r", encoding="utf-8")))
    flank = [r for r in xai_rows if r["has_flanking_nondomain"] == "True"]
    summary = {
        "panel_size": len(xai_rows),
        "flanking_subset_size": len(flank),
        "mean_E_occ_650_L33_all": round(float(np.mean([float(r["E_dom_vs_all_occ_650_L33"]) for r in xai_rows])), 4),
        "mean_E_occ_650_L33_flanking": round(float(np.mean([float(r["E_dom_vs_all_occ_650_L33"]) for r in flank])), 4) if flank else 0.0,
        "mean_C1_random_E": round(float(np.mean([float(r["C1_random_window_E_mean"]) for r in xai_rows])), 4),
        "mean_C3_grad_E": round(float(np.mean([float(r["C3_grad_norm_E"]) for r in xai_rows])), 4),
        "mean_C5_layer12_650M_E": round(float(np.mean([float(r["C5_layer12_650M_E"]) for r in xai_rows])), 4),
        "mean_C5_layer12_35M_E": round(float(np.mean([float(r["C5_layer12_35M_E"]) for r in xai_rows])), 4),
        "pdb_contact_structures": len(contact_rows),
        "mean_contact_auroc_grad": round(float(np.mean([r["auroc_grad_norm"] for r in contact_rows])), 4),
    }
    (OUT_METRICS / "xai_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["xai", "contacts"], required=True)
    args = parser.parse_args()
    if args.mode == "xai":
        run_xai_gpu()
    else:
        run_contacts_gemmi()


if __name__ == "__main__":
    main()

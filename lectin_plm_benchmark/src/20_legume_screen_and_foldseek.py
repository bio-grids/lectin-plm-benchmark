"""& Independent legume proteome screening and balanced Foldseek structural validation."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
RAW_DIR = P7 / "data" / "raw"
PROC_DIR = P7 / "data" / "processed"
MODELS_DIR = P7 / "models"
INTERIM_DIR = P7 / "data" / "interim"
OUT_TABLES = P7 / "outputs" / "tables"

FOLDSEEK_IMAGE = "firesimulations/foldseek:10-avx2-r1"

TARGET_LEGUMES = [
    ("Lablab purpureus", 35936),
    ("Glycine max", 3847),
    ("Phaseolus vulgaris", 3885),
    ("Vigna radiata", 157791),
    ("Cicer arietinum", 3827),
]


def uniprot_fetch(query: str, size: int = 50) -> list[dict[str, Any]]:
    params = {"query": query, "format": "json", "size": str(size)}
    url = f"https://rest.uniprot.org/uniprotkb/search?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "LablabResearchPaper7/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8")).get("results", [])
    except Exception:
        return []


def fetch_legume_candidates() -> None:
    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        train_accs = {r["uniprot_acc"] for r in csv.DictReader(f)}

    rows: list[dict[str, Any]] = []
    seen_accs: set[str] = set()
    for sp_name, tax_id in TARGET_LEGUMES:
        # Query unreviewed/reviewed lectin-like candidates + general non-lectin controls per species
        cands = uniprot_fetch(f"(taxonomy_id:{tax_id}) AND (lectin OR carbohydrate-binding) AND (reviewed:false)", size=40)
        if len(cands) < 15:
            cands += uniprot_fetch(f"(taxonomy_id:{tax_id}) AND (lectin OR carbohydrate-binding)", size=30)
        ctrls = uniprot_fetch(f"(taxonomy_id:{tax_id}) NOT (lectin) NOT (carbohydrate-binding)", size=20)
        for grp, entries in (("candidate", cands), ("control", ctrls)):
            for e in entries:
                acc = e.get("primaryAccession", "")
                if not acc or acc in train_accs or acc in seen_accs:
                    continue
                seq = (e.get("sequence", {}).get("value") or "").strip().upper()
                if len(seq) < 40 or len(seq) > 3000 or not all(c in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
                    continue
                seen_accs.add(acc)
                iprs = [x.get("id", "") for x in e.get("uniProtKBCrossReferences", []) if x.get("database") == "InterPro"]
                pname = (
                    e.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", "")
                    or (e.get("proteinDescription", {}).get("submissionNames", [{}])[0].get("fullName", {}).get("value", ""))
                )
                rows.append(
                    {
                        "legume_id": f"LEG_{tax_id}_{acc}",
                        "uniprot_acc": acc,
                        "species": sp_name,
                        "taxon_id": tax_id,
                        "query_group": grp,
                        "protein_name": pname,
                        "interpro_ids": ";".join(iprs[:10]),
                        "seq_len": len(seq),
                        "seq": seq,
                    }
                )
        time.sleep(0.15)

    (RAW_DIR / "legume_screen_metadata.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (RAW_DIR / "legume_screen_candidates.fasta").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(f">{r['legume_id']}\n{r['seq']}\n")
    print(json.dumps({"legume_candidates_fetched": len(rows)}, indent=2))


def score_legume_gpu() -> None:
    import joblib
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.loads((RAW_DIR / "legume_screen_metadata.json").read_text(encoding="utf-8"))
    gate_pipe = joblib.load(MODELS_DIR / "own_gate_esm2_650m_logreg.joblib")
    fam_pipe = joblib.load(MODELS_DIR / "own_family_esm2_650m_logreg.joblib")

    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
    mod = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True).to(DEVICE).eval()

    vecs = []
    with torch.no_grad():
        for r in rows:
            seq = r["seq"]
            if len(seq) <= 1022:
                t = {k: v.to(DEVICE) for k, v in tok(seq, return_tensors="pt", add_special_tokens=True).items()}
                vecs.append(mod(**t).last_hidden_state[0, 1 : len(seq) + 1].mean(dim=0).cpu().numpy())
            else:
                chunks = [seq[s : s + 1022] for s in range(0, len(seq) - 1022 + 1, 512)]
                if len(seq) - (len(chunks) - 1) * 512 > 1022:
                    chunks.append(seq[-1022:])
                cvecs = []
                for ch in chunks:
                    t = {k: v.to(DEVICE) for k, v in tok(ch, return_tensors="pt", add_special_tokens=True).items()}
                    cvecs.append(mod(**t).last_hidden_state[0, 1 : len(ch) + 1].mean(dim=0).cpu().numpy())
                vecs.append(np.mean(cvecs, axis=0))
    X = np.vstack(vecs)

    t0_probs = gate_pipe.predict_proba(X)[:, list(gate_pipe.classes_).index("1")]
    fam_probs = fam_pipe.predict_proba(X)
    fam_preds = fam_pipe.classes_[fam_probs.argmax(axis=1)]
    fam_maxp = fam_probs.max(axis=1)

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for r, t0p, fp, mp in zip(rows, t0_probs, fam_preds, fam_maxp):
        if t0p < 0.50:
            tier = "non_lectin_rejected"
            pred = "NON_LECTIN"
        elif mp >= 0.80:
            tier = "high_confidence"
            pred = str(fp)
        elif mp >= 0.50:
            tier = "borderline"
            pred = str(fp)
        else:
            tier = "abstain_ood"
            pred = "ABSTAIN"
        out_rows.append(
            {
                "legume_id": r["legume_id"],
                "uniprot_acc": r["uniprot_acc"],
                "species": r["species"],
                "query_group": r["query_group"],
                "seq_len": r["seq_len"],
                "interpro_ids": r["interpro_ids"],
                "protein_name": r["protein_name"],
                "gate_lectin_prob": round(float(t0p), 4),
                "pred_family": pred,
                "max_family_prob": round(float(mp), 4),
                "confidence_tier": tier,
            }
        )

    with (OUT_TABLES / "legume_proteome_screen_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(json.dumps({"legume_screened": len(out_rows)}, indent=2))


def run_foldseek_validation() -> None:
    leg_rows = list(csv.DictReader((OUT_TABLES / "legume_proteome_screen_results.csv").open("r", encoding="utf-8")))
    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    # Build balanced 20-case panel across 5 categories
    panel: list[dict[str, str]] = []
    hc = [r for r in leg_rows if r["confidence_tier"] == "high_confidence"][:5]
    bd = [r for r in leg_rows if r["confidence_tier"] == "borderline"][:4]
    nc = [r for r in leg_rows if r["confidence_tier"] == "non_lectin_rejected"][:4]
    for r in hc:
        panel.append({"panel_id": r["legume_id"], "uniprot_acc": r["uniprot_acc"], "category": "legume_high_conf", "own_pred": r["pred_family"], "interpro_ids": r["interpro_ids"]})
    for r in bd:
        panel.append({"panel_id": r["legume_id"], "uniprot_acc": r["uniprot_acc"], "category": "legume_borderline", "own_pred": r["pred_family"], "interpro_ids": r["interpro_ids"]})
    for r in nc:
        panel.append({"panel_id": r["legume_id"], "uniprot_acc": r["uniprot_acc"], "category": "negative_control", "own_pred": r["pred_family"], "interpro_ids": r["interpro_ids"]})

    # Add rare/below-floor & key plant lectins from master (excluding self-match in Foldseek)
    rare_ids = [rid for rid, r in master.items() if r["lectin_family"] in ("Ricin-B", "Malectin", "LysM", "Phloem protein 2 (PP2)")][:4]
    for rid in rare_ids:
        panel.append({"panel_id": rid, "uniprot_acc": master[rid]["uniprot_acc"], "category": "rare_below_floor", "own_pred": master[rid]["lectin_family"], "interpro_ids": ""})

    # Add 3 Legume/GNA/Jacalin disagreements or representative test cases
    for rid in ("PL_B3EWQ9", "PL_Q9ZTA9", "PL_P18670"):
        if rid in master and len(panel) < 20:
            panel.append({"panel_id": rid, "uniprot_acc": master[rid]["uniprot_acc"], "category": "reference_lectin", "own_pred": master[rid]["lectin_family"], "interpro_ids": ""})

    # Fetch AFDB structures for panel
    q_dir = INTERIM_DIR / "t24_foldseek_q"
    q_dir.mkdir(parents=True, exist_ok=True)
    afdb_cache = RAW_DIR / "afdb_structures"
    fetched_ids = set()
    for p in panel:
        pid = p["panel_id"]
        acc = p["uniprot_acc"]
        out_cif = q_dir / f"{pid}.cif"
        if out_cif.exists() and out_cif.stat().st_size > 100:
            fetched_ids.add(pid)
            continue
        if (afdb_cache / f"{pid}.cif").exists():
            out_cif.write_bytes((afdb_cache / f"{pid}.cif").read_bytes())
            fetched_ids.add(pid)
            continue
        for url in (
            f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.cif",
            f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.cif",
        ):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LablabResearchPaper7/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                if len(data) > 200:
                    out_cif.write_bytes(data)
                    fetched_ids.add(pid)
                    break
            except Exception:
                continue

    uid = subprocess.check_output(["id", "-u"]).decode().strip()
    gid = subprocess.check_output(["id", "-g"]).decode().strip()
    fs_out = INTERIM_DIR / "t24_foldseek_hits.tsv"
    if fetched_ids:
        subprocess.run(
            [
                "docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace",
                FOLDSEEK_IMAGE, "sh", "-c",
                "mkdir -p lectin_plm_benchmark/data/interim/t24_fs_tmp && "
                "foldseek easy-search lectin_plm_benchmark/data/interim/t24_foldseek_q "
                "lectin_plm_benchmark/data/raw/afdb_structures "
                "lectin_plm_benchmark/data/interim/t24_foldseek_hits.tsv "
                "lectin_plm_benchmark/data/interim/t24_fs_tmp "
                "--threads 4 --format-output query,target,evalue,bits,alntmscore >/dev/null && "
                "rm -rf lectin_plm_benchmark/data/interim/t24_fs_tmp",
            ],
            check=True,
        )

    best_hit: dict[str, tuple[str, str, float, float]] = {}
    if fs_out.exists():
        for line in fs_out.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            q = parts[0].split(".")[0]
            t = parts[1].split(".")[0]
            # Strictly exclude self-matches (by panel_id or UniProt accession)
            q_acc = q.split("_")[-1]
            t_acc = t.split("_")[-1]
            if q == t or q_acc == t_acc:
                continue
            ev = float(parts[2])
            tm = float(parts[4])
            if q not in best_hit or ev < best_hit[q][2]:
                tfam = master.get(t, {}).get("lectin_family", "Unknown")
                best_hit[q] = (t, tfam, ev, tm)

    val_rows = []
    for p in panel:
        pid = p["panel_id"]
        hit = best_hit.get(pid)
        val_rows.append(
            {
                "panel_id": pid,
                "uniprot_acc": p["uniprot_acc"],
                "category": p["category"],
                "own_prediction": p["own_pred"],
                "afdb_available": pid in fetched_ids,
                "foldseek_top_hit_excl_self": hit[0] if hit else "NO_HIT",
                "foldseek_hit_family": hit[1] if hit else "NO_HIT",
                "foldseek_evalue": f"{hit[2]:.2e}" if hit else "",
                "foldseek_tmscore": round(hit[3], 4) if hit else 0.0,
                "interpro_ids": p["interpro_ids"],
            }
        )

    with (OUT_TABLES / "structural_validation_foldseek.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(val_rows[0].keys()))
        w.writeheader()
        w.writerows(val_rows)
    print(json.dumps({"structural_validation_panel": len(val_rows), "afdb_fetched": len(fetched_ids)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fetch", "score", "foldseek"], required=True)
    args = parser.parse_args()
    if args.mode == "fetch":
        fetch_legume_candidates()
    elif args.mode == "score":
        score_legume_gpu()
    else:
        run_foldseek_validation()


if __name__ == "__main__":
    main()

"""re-audit the 40-protein legume panel by architecture, using the criteria in panel_criteria.json (NOT blind: stage 3 outcomes were known).

Kinase-containing proteins: the lectin region (Pfam lectin profile, --cut_ga) is cropped from the AlphaFold model and searched alone against the
PDB Foldseek database; the family call is judged on that crop. Lectin-only proteins: the stage 3 full-model hits are re-scored with the extended lexicon.
Host python (stdlib); HMMER and Foldseek run in Docker images.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2, R3 = P7 / "stage2/outputs", P7 / "stage3", P7 / "stage4"
PF_HMM = ROOT / "prior_curation/hmm_baseline/pfam_profiles.hmm"
CRIT2 = json.loads((R3 / "reproducibility/panel_criteria_panel_criteria.json").read_text())
CRIT1 = json.loads((R2 / "reproducibility/legume_structural_criteria.json").read_text())
PHY, FS = "firesimulations/phylo:1.0-hmmer-r1", "firesimulations/foldseek:10-avx2-r1"
ACC_FAM = {"PF00139": "Legume lectin (L-type)", "PF01453": "GNA-like (monocot)", "PF01419": "Jacalin-related", "PF00187": "Hevein / chitin-binding", "PF00652": "Ricin-B"}


def docker(image: str, cmd: str, entry: str | None = None) -> None:
    uid, gid = subprocess.check_output(["id", "-u"]).decode().strip(), subprocess.check_output(["id", "-g"]).decode().strip()
    a = ["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace"]
    if entry:
        a += ["--entrypoint", entry]
    subprocess.run(a + [image] + (cmd.split() if entry else ["sh", "-c", cmd]), check=True)


def main() -> None:
    rel = lambda p: str(p.relative_to(ROOT))
    out = R3 / "data" / "panel"
    out.mkdir(parents=True, exist_ok=True)
    panel = list(csv.DictReader((R1 / "tables/s2_legume_reaudit_panel40.csv").open(encoding="utf-8")))
    arch = {r["id"]: r for r in csv.DictReader((R3 / "outputs/tables/s4_architecture_table.csv").open()) if r["set"] == "legume_screen"}
    # fasta ids of the screen set are 'LEG_<taxon>_<acc>'
    by_acc = {i.split("_")[-1]: r for i, r in arch.items()}
    fa = out / "panel.fasta"
    seqs = {}
    cur = ""
    for l in (P7 / "data/raw/legume_screen_candidates.fasta").read_text().splitlines():
        if l.startswith(">"):
            cur = l[1:].split()[0].split("_")[-1]
            seqs[cur] = ""
        else:
            seqs[cur] += l.strip()
    fa.write_text("".join(f">{p['uniprot_acc']}\n{seqs[p['uniprot_acc']]}\n" for p in panel if p["uniprot_acc"] in seqs))
    if not (out / "lec.domtbl").exists():
        docker(PHY, f"hmmsearch --cut_ga --domtblout {rel(out / 'lec.domtbl')} {rel(PF_HMM)} {rel(fa)} >/dev/null")
    lec = defaultdict(list)
    for l in (out / "lec.domtbl").read_text().splitlines():
        if not l.startswith("#") and l.strip():
            p = l.split()
            lec[p[0]].append((p[4].split(".")[0], int(p[19]), int(p[20]), float(p[13])))
    crops = out / "crops"
    crops.mkdir(exist_ok=True)
    info = {}
    for p in panel:
        acc = p["uniprot_acc"]
        a = by_acc.get(acc, {})
        has_kin = bool(a) and a.get("n_kinase_domains", "0") != "0"
        best = max(lec.get(acc, []), key=lambda x: x[3], default=None)
        info[acc] = {"kinase": has_kin, "lectin_region": (best[1], best[2]) if best else None, "lectin_pfam": best[0] if best else ""}
        if has_kin and best:
            lines = []
            for l in (R2 / "data/afdb_panel" / f"{acc}.pdb").read_text().splitlines():
                if l.startswith(("ATOM", "HETATM")) and best[1] <= int(l[22:26]) <= best[2]:
                    lines.append(l)
            (crops / f"{acc}.pdb").write_text("\n".join(lines) + "\nEND\n")
    hits_f = out / "crop_hits.tsv"
    if not hits_f.exists() and any(info[a]["kinase"] and info[a]["lectin_region"] for a in info):
        docker(FS, f"easy-search {rel(crops)} {rel(R2 / 'data/foldseek_pdb/pdb')} {rel(hits_f)} {rel(out / 'tmp')} --format-output query,target,evalue,bits,alntmscore,theader --threads 4", entry="foldseek")
    train_pdbs = set()
    for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8")):
        train_pdbs |= {x.strip().lower() for x in r["pdb_ids"].split(";") if x.strip()}

    def load(path: Path) -> dict[str, list]:
        d: dict[str, list] = defaultdict(list)
        if path.exists():
            for l in path.read_text().splitlines():
                p = l.split("\t")
                if len(p) < 6:
                    continue
                q = p[0].split(".")[0].replace("AF-", "").split("-F1")[0]
                if p[1].split("_")[0].lower()[:4] in train_pdbs:
                    continue
                d[q].append((float(p[3]), float(p[2]), float(p[4]), p[5].lower(), p[1]))
        return d

    full_hits, crop_hits = load(R2 / "data/legume_foldseek/hits.tsv"), load(hits_f)
    lex = {f: list(k) for f, k in CRIT1["lexicon"].items()}
    lex["Legume lectin (L-type)"] += CRIT2["lexicon_changes_vs_first_audit"]["Legume lectin (L-type)"]
    kin_terms = CRIT2["lexicon_changes_vs_first_audit"]["kinase_or_receptor"]
    r2 = {r["uniprot_acc"]: r for r in csv.DictReader((R2 / "outputs/tables/s3_legume_foldseek_independent.csv").open())}

    def judge(pred: str, hits_: list) -> tuple[str, str, str, str]:
        q = [h for h in sorted(hits_, reverse=True) if h[2] >= 0.5 and h[1] <= 1e-3]
        best = q[0] if q else None
        fam = None
        if best:
            for f_, ks in lex.items():
                if any(k in best[3] for k in ks):
                    fam = f_
                    break
        kin = bool(best) and any(k in best[3] for k in kin_terms)
        if pred == "NON_LECTIN":
            o = "supported" if fam is None else "contradicted"
        elif best is None:
            o = "unresolved"
        elif fam is None:
            o = "unresolved"
        else:
            o = "supported" if fam == pred else "contradicted"
        return o, (best[4] if best else ""), (fam or ""), ("kinase_hit" if kin else "")

    rows = []
    for p in panel:
        acc = p["uniprot_acc"]
        i = info[acc]
        use_crop = i["kinase"] and i["lectin_region"] is not None
        o, hit, fam, kin = judge(p["pred_family"], crop_hits.get(acc, []) if use_crop else full_hits.get(acc, []))
        of, hitf, famf, kinf = judge(p["pred_family"], full_hits.get(acc, []))
        rows.append({"uniprot_acc": acc, "protein_name": p["protein_name"], "query_group": p["query_group"], "predicted": p["pred_family"], "architecture": "kinase_containing" if i["kinase"] else "lectin_only",
                     "lectin_region": f"{i['lectin_region'][0]}-{i['lectin_region'][1]}" if i["lectin_region"] else "", "judged_on": "lectin_region_crop" if use_crop else "full_model",
                     "outcome_architecture_audit": o, "hit_architecture_audit": hit, "lexicon_family_architecture_audit": fam, "full_model_outcome_extended_lexicon": of, "full_model_kinase_hit": kinf, "outcome_first_audit": r2[acc]["outcome"]})
    with (R3 / "outputs/tables/s4_panel_reaudit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for arch_ in ("lectin_only", "kinase_containing"):
        rs = [r for r in rows if r["architecture"] == arch_]
        summ[arch_] = {"n": len(rs), **{o: sum(1 for r in rs if r["outcome_architecture_audit"] == o) for o in ("supported", "contradicted", "unresolved")},
                       "R2_outcomes": {o: sum(1 for r in rs if r["outcome_first_audit"] == o) for o in ("supported", "contradicted", "unresolved")},
                       "predicted_lectin": sum(1 for r in rs if r["predicted"] != "NON_LECTIN")}
    (R3 / "outputs/metrics/s4_panel_reaudit_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

"""Foldseek of the 40-protein legume panel against the PDB (benchmark PDB entries removed), scored with the structural-support criteria.

Host python (stdlib only); Foldseek runs in the foldseek image. Needs stage3/data/foldseek_pdb/pdb (downloaded with `foldseek databases PDB`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2 = P7 / "stage2" / "outputs", P7 / "stage3"
CRIT = json.loads((R2 / "reproducibility/legume_structural_criteria.json").read_text())
IMAGE = "firesimulations/foldseek:10-avx2-r1"


def main() -> None:
    text = json.dumps(CRIT, indent=2, sort_keys=True)
    out = R2 / "data" / "legume_foldseek"
    out.mkdir(parents=True, exist_ok=True)
    uid, gid = subprocess.check_output(["id", "-u"]).decode().strip(), subprocess.check_output(["id", "-g"]).decode().strip()
    res = out / "hits.tsv"
    if not res.exists():
        rel = lambda p: str(p.relative_to(ROOT))
        subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "--entrypoint", "foldseek", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE,
                        "easy-search", rel(R2 / "data/afdb_panel"), rel(R2 / "data/foldseek_pdb/pdb"), rel(res), rel(out / "tmp"),
                        "--format-output", "query,target,evalue,bits,alntmscore,theader", "--threads", "4"], check=True)
    train_pdbs = set()
    for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8")):
        train_pdbs |= {p.strip().lower() for p in r["pdb_ids"].split(";") if p.strip()}
    hits: dict[str, list[tuple[float, float, float, str, str]]] = {}
    n_removed = 0
    for line in res.read_text().splitlines():
        p = line.split("\t")
        if len(p) < 6:
            continue
        q = p[0].split(".")[0].replace("AF-", "").split("-F1")[0]
        tgt = p[1].split("_")[0].lower()[:4]
        if tgt in train_pdbs:
            n_removed += 1
            continue
        hits.setdefault(q, []).append((float(p[3]), float(p[2]), float(p[4]), p[5].lower(), p[1]))
    rows, counts = [], {"supported": 0, "contradicted": 0, "unresolved": 0}
    for r in csv.DictReader((R1 / "tables/s2_legume_reaudit_panel40.csv").open(encoding="utf-8")):
        acc, pred = r["uniprot_acc"], r["pred_family"]
        qual = [h for h in sorted(hits.get(acc, []), reverse=True) if h[2] >= 0.5 and h[1] <= 1e-3]
        best = qual[0] if qual else None
        matched = None
        if best:
            for fam, kws in CRIT["lexicon"].items():
                if any(k in best[3] for k in kws):
                    matched = fam
                    break
        if pred == "NON_LECTIN":
            outcome = "supported" if matched is None else "contradicted"
        elif best is None:
            outcome = "unresolved"
        elif matched is None:
            outcome = "unresolved"
        elif matched == pred:
            outcome = "supported"
        else:
            outcome = "contradicted"
        counts[outcome] += 1
        rows.append({"uniprot_acc": acc, "protein_name": r["protein_name"], "query_group": r["query_group"], "predicted": pred, "best_hit": best[4] if best else "",
                     "best_hit_header": best[3][:80] if best else "", "tm_score": best[2] if best else "", "evalue": best[1] if best else "", "lexicon_family": matched or "", "outcome": outcome})
    with (R2 / "outputs/tables/s3_legume_foldseek_independent.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {"n": len(rows), "hits_removed_as_benchmark_pdb": n_removed, **counts}
    (R2 / "outputs/metrics/s3_legume_foldseek_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(summ)


if __name__ == "__main__":
    main()

"""write the independent structural-support criteria and download AFDB models for the 40-protein panel."""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2 = P7 / "stage2", P7 / "stage3"

CRITERIA = {
    "purpose": "Independent structural evidence for legume lectin predictions, using a structure database that is not the P7 training set.",
    "database": "Foldseek PDB database (all PDB chains), hits to PDB entries listed in P7 lectin_master.csv pdb_ids are removed before scoring",
    "search": "foldseek easy-search, query = AlphaFold DB model of the protein, default sensitivity, --format-output query,target,evalue,bits,alntmscore,theader",
    "hit_rule": "best hit by bit score after exclusion with alntmscore >= 0.5 and evalue <= 1e-3",
    "lexicon_applied_to": "theader of the best hit (lower-cased)",
    "lexicon": {
        "Legume lectin (L-type)": ["concanavalin", "legume lectin", "phytohemagglutinin", "erythroagglutinin", "peanut agglutinin", "soybean agglutinin", "arcelin", "lima bean", "pea lectin", "lentil lectin", "dolichos", "griffonia", "erythrina", "canavalia", "vicia", "lectin-like receptor"],
        "GNA-like (monocot)": ["galanthus", "snowdrop", "bulb-type", "mannose-binding lectin", "narcissus", "allium", "orchid"],
        "Jacalin-related": ["jacalin", "artocarpus", "calsepa", "heltuba", "banana lectin", "morniga", "artin"],
        "Hevein / chitin-binding": ["hevein", "chitin-binding", "wheat germ agglutinin", "urtica", "pokeweed"],
    },
    "outcomes": {
        "supported": "best qualifying hit matches the lexicon of the PREDICTED family",
        "contradicted": "best qualifying hit matches the lexicon of a DIFFERENT family",
        "unresolved": "qualifying hit exists but matches no lexicon entry, or no qualifying hit",
    },
    "non_lectin_controls": "a NON_LECTIN prediction is supported if no qualifying hit matches any lectin lexicon entry",
    "success_criterion": "reported as counts; no pass/fail threshold; every contradicted/unresolved case is listed",
}


def main() -> None:
    out = R2 / "reproducibility"
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(CRITERIA, indent=2, sort_keys=True)
    (out / "legume_structural_criteria.json").write_text(text + "\n")
    d = R2 / "data" / "afdb_panel"
    d.mkdir(parents=True, exist_ok=True)
    ok = 0
    for r in csv.DictReader((R1 / "outputs/tables/s2_legume_reaudit_panel40.csv").open(encoding="utf-8")):
        acc = r["uniprot_acc"]
        p = d / f"{acc}.pdb"
        if not p.exists():
            try:
                meta = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", headers={"User-Agent": "research-script"}), timeout=30).read())
                p.write_bytes(urllib.request.urlopen(urllib.request.Request(meta[0]["pdbUrl"], headers={"User-Agent": "research-script"}), timeout=60).read())
            except Exception as e:
                print("fail", acc, e)
                continue
        ok += 1
    print("criteria sha256", h, "afdb models", ok)


if __name__ == "__main__":
    main()

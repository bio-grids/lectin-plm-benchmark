"""choose and download one sugar-bound PDB entry per P7 record (host python, stdlib only; the ESM container is offline)."""
from __future__ import annotations

import csv
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
OUT = P7 / "stage3" / "data" / "holo_pdbs"
SUGAR = {"MAN", "BMA", "AMA", "NAG", "GAL", "GLC", "FUC", "SIA", "NGA", "NDG", "XYP", "XYS", "GCU", "FUL", "RAM", "LAT", "BGC", "A2G", "MMA", "GLA", "NAA", "BGP", "B6D", "GAF", "FRU", "SUC", "LMT", "MAL", "MTL", "BMA"}
HET = re.compile(r"^HETATM\s+\S+\s+\S+\s+\S*\s*(\w{1,3})\s", re.M)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ids = [l[1:].split()[0] for l in (P7 / "data/processed/lectin_full_dedup.fasta").read_text().splitlines() if l.startswith(">")]
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8"))}
    chosen, tried = {}, 0
    for rid in ids:
        pdbs = [p.strip().upper() for p in master[rid]["pdb_ids"].split(";") if p.strip()]
        for pdb in pdbs[:8]:
            path = OUT / f"{pdb}.cif"
            if not path.exists():
                try:
                    req = urllib.request.Request(f"https://files.rcsb.org/download/{pdb}.cif", headers={"User-Agent": "research-script"})
                    path.write_bytes(urllib.request.urlopen(req, timeout=30).read())
                    tried += 1
                except Exception:
                    continue
            text = path.read_text(errors="ignore")
            names = set(re.findall(r"^HETATM\s+\d+\s+\S+\s+\S+\s+(?:\.|\S)\s+(\w{1,3})\s", text, re.M))
            if names & SUGAR:
                chosen[rid] = {"pdb": pdb, "sugar_residues": sorted(names & SUGAR)}
                break
    (P7 / "stage3" / "data" / "holo_choice.json").write_text(json.dumps(chosen, indent=1) + "\n")
    print("records", len(ids), "with sugar-bound pdb", len(chosen), "downloaded", tried)


if __name__ == "__main__":
    main()

"""& Extract lectin-domain coordinates, assemble lectin_master.csv, enforce QC & deduplication."""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
STUDY_CFG = yaml.safe_load((P7 / "configs" / "study.yaml").read_text(encoding="utf-8"))
DOMAIN_MAP = yaml.safe_load((P7 / "configs" / "domain_to_family_map.yaml").read_text(encoding="utf-8"))

RAW_DIR = P7 / "data" / "raw"
PROC_DIR = P7 / "data" / "processed"
INTERPRO_CACHE = RAW_DIR / "interpro_cache"

STANDARD_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
MIN_LEN = STUDY_CFG["sequence_qc"]["min_len"]
MAX_LEN = STUDY_CFG["sequence_qc"]["max_len"]
SW_THRESH = STUDY_CFG["sequence_qc"]["sliding_window_threshold"]


def load_unilectin_map() -> dict[str, dict[str, Any]]:
    raw = json.loads((RAW_DIR / "unilectin3d_plant_lectins.json").read_text(encoding="utf-8"))
    if raw and isinstance(raw[0], list):
        header = raw[0]
        rows = [dict(zip(header, r)) for r in raw[1:]]
    else:
        rows = raw

    by_acc: dict[str, dict[str, Any]] = {}
    for row in rows:
        acc_field = (row.get("uniprot") or "").strip()
        if not acc_field or acc_field.upper() in ("NULL", "NONE", "NA"):
            continue
        for part in acc_field.replace(";", ",").split(","):
            acc = part.strip()
            if not acc:
                continue
            entry = by_acc.setdefault(
                acc,
                {
                    "pdbs": set(),
                    "folds": set(),
                    "classes": set(),
                    "families": set(),
                    "species": set(),
                },
            )
            if row.get("pdb"):
                entry["pdbs"].add(str(row["pdb"]).strip().upper())
            if row.get("fold"):
                entry["folds"].add(str(row["fold"]).strip())
            if row.get("class"):
                entry["classes"].add(str(row["class"]).strip())
            if row.get("family"):
                entry["families"].add(str(row["family"]).strip())
            if row.get("species"):
                entry["species"].add(str(row["species"]).strip())
    return by_acc


def fetch_interpro_locations(acc: str) -> list[dict[str, Any]]:
    INTERPRO_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = INTERPRO_CACHE / f"{acc}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        url = f"https://www.ebi.ac.uk/interpro/api/entry/interpro/protein/uniprot/{acc}"
        req = urllib.request.Request(url, headers={"User-Agent": "LablabResearchPaper7/1.0", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cache_file.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.08)
        except Exception:
            data = {"results": []}
            cache_file.write_text(json.dumps(data), encoding="utf-8")

    domains: list[dict[str, Any]] = []
    ipr_map = DOMAIN_MAP["interpro_to_hierarchy"]
    for res in data.get("results", []):
        ipr_acc = res.get("metadata", {}).get("accession", "")
        if ipr_acc not in ipr_map:
            continue
        for prot in res.get("proteins", []):
            for loc in prot.get("entry_protein_locations", []):
                for frag in loc.get("fragments", []):
                    start = int(frag.get("start", 0))
                    end = int(frag.get("end", 0))
                    if start > 0 and end >= start:
                        domains.append(
                            {
                                "start": start,
                                "end": end,
                                "interpro_id": ipr_acc,
                                "pfam_id": "",
                                "crop_source": "InterPro_API",
                            }
                        )
    return domains


def extract_domains_from_uniprot(entry: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    pfam_map = DOMAIN_MAP["pfam_to_hierarchy"]
    ipr_map = DOMAIN_MAP["interpro_to_hierarchy"]

    pfam_ids: list[str] = []
    ipr_ids: list[str] = []
    for xref in entry.get("uniProtKBCrossReferences", []):
        db = xref.get("database")
        xid = xref.get("id", "")
        if db == "Pfam" and xid in pfam_map:
            pfam_ids.append(xid)
        elif db == "InterPro" and xid in ipr_map:
            ipr_ids.append(xid)

    # Check UniProt feature table for Domain / Region matching lectin keywords
    domains: list[dict[str, Any]] = []
    lectin_kw = ("lectin", "jacalin", "ricin", "chitin-binding", "hevein", "lysm", "malectin", "mannose-binding", "b-lectin")
    for feat in entry.get("features", []):
        if feat.get("type") not in ("Domain", "Region"):
            continue
        desc = (feat.get("description") or "").lower()
        if not any(kw in desc for kw in lectin_kw):
            continue
        loc = feat.get("location", {})
        start = loc.get("start", {}).get("value")
        end = loc.get("end", {}).get("value")
        if isinstance(start, int) and isinstance(end, int) and start > 0 and end >= start:
            domains.append(
                {
                    "start": start,
                    "end": end,
                    "interpro_id": ipr_ids[0] if ipr_ids else "",
                    "pfam_id": pfam_ids[0] if pfam_ids else "",
                    "crop_source": "UniProt_feature",
                }
            )
    return domains, sorted(set(pfam_ids)), sorted(set(ipr_ids))


def get_lineage_order(entry: dict[str, Any]) -> str:
    lineage = entry.get("organism", {}).get("lineage", [])
    for tax in lineage:
        if tax.endswith("ales"):
            return tax
    return lineage[-1] if lineage else "Unknown"


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    ul_map = load_unilectin_map()

    up_reviewed = json.loads((RAW_DIR / "uniprot_viridiplantae_reviewed_lectins.json").read_text(encoding="utf-8"))["results"]
    up_linked = json.loads((RAW_DIR / "uniprot_unilectin_linked.json").read_text(encoding="utf-8"))["results"]

    entries_by_acc: dict[str, dict[str, Any]] = {}
    for e in up_reviewed + up_linked:
        acc = e.get("primaryAccession", "")
        if acc and acc not in entries_by_acc:
            entries_by_acc[acc] = e

    master_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, str]] = []

    pfam_map = DOMAIN_MAP["pfam_to_hierarchy"]
    ipr_map = DOMAIN_MAP["interpro_to_hierarchy"]
    ul_class_map = DOMAIN_MAP["unilectin_class_to_canonical_family"]

    for acc, entry in sorted(entries_by_acc.items()):
        seq = (entry.get("sequence", {}).get("value") or "").strip().upper()
        seq_len = len(seq)
        taxon_id = entry.get("organism", {}).get("taxonId", "")
        lineage = entry.get("organism", {}).get("lineage", [])

        # Confirm Viridiplantae (or UniLectin3D plant lectin)
        is_plant = "Viridiplantae" in lineage or acc in ul_map
        if not is_plant:
            exclusion_rows.append({"uniprot_acc": acc, "reason": "non_viridiplantae", "detail": str(taxon_id)})
            continue

        # Sequence QC ()
        if seq_len < MIN_LEN or seq_len > MAX_LEN:
            exclusion_rows.append({"uniprot_acc": acc, "reason": "seq_len_out_of_range", "detail": str(seq_len)})
            continue
        if not STANDARD_AA_RE.match(seq):
            exclusion_rows.append({"uniprot_acc": acc, "reason": "non_standard_aa", "detail": "contains non-20AA character"})
            continue

        # PDBs
        pdb_refs = {x.get("id", "").upper() for x in entry.get("uniProtKBCrossReferences", []) if x.get("database") == "PDB"}
        if acc in ul_map:
            pdb_refs |= ul_map[acc]["pdbs"]
        pdb_ids_str = ";".join(sorted(p for p in pdb_refs if p))

        # Hierarchy & Label Source
        domains, pfam_ids, ipr_ids = extract_domains_from_uniprot(entry)
        reviewed = entry.get("entryType", "") == "UniProtKB reviewed (Swiss-Prot)"

        label_source = ""
        fold = ""
        lclass = ""
        family = ""

        if acc in ul_map and ul_map[acc]["classes"]:
            label_source = "UniLectin3D"
            fold = sorted(ul_map[acc]["folds"])[0] if ul_map[acc]["folds"] else ""
            lclass = sorted(ul_map[acc]["classes"])[0]
            family = ul_class_map.get(lclass, sorted(ul_map[acc]["families"])[0] if ul_map[acc]["families"] else lclass)
        elif pfam_ids:
            label_source = "InterPro"
            info = pfam_map[pfam_ids[0]]
            fold, lclass, family = info["lectin_fold"], info["lectin_class"], info["lectin_family"]
        elif ipr_ids:
            label_source = "InterPro"
            info = ipr_map[ipr_ids[0]]
            fold, lclass, family = info["lectin_fold"], info["lectin_class"], info["lectin_family"]
        else:
            exclusion_rows.append({"uniprot_acc": acc, "reason": "unmapped_lectin_family", "detail": "no UniLectin3D or mapped Pfam/InterPro"})
            continue

        # Evidence tier
        if acc in ul_map or pdb_refs:
            evidence_tier = "experimental"
        elif reviewed:
            evidence_tier = "curated"
        else:
            evidence_tier = "predicted"

        # Domain coordinates (fallback to InterPro API if UniProt feature missing)
        if not domains:
            domains = fetch_interpro_locations(acc)

        if not domains:
            # If whole protein is <= 350 aa and has a single lectin domain in UniLectin3D/Pfam, flag full-seq fallback or exclude
            if seq_len <= 350:
                domains = [{"start": 1, "end": seq_len, "interpro_id": ipr_ids[0] if ipr_ids else "", "pfam_id": pfam_ids[0] if pfam_ids else "", "crop_source": "FullLength_SingleDomainFallback"}]
            else:
                exclusion_rows.append({"uniprot_acc": acc, "reason": "missing_domain_coordinates", "detail": f"len={seq_len}"})
                continue

        # Keep valid domains within sequence bounds and >= 25 aa
        valid_domains = [d for d in domains if 1 <= d["start"] <= d["end"] <= seq_len and (d["end"] - d["start"] + 1) >= 25]
        if not valid_domains:
            exclusion_rows.append({"uniprot_acc": acc, "reason": "invalid_domain_bounds", "detail": str(domains)})
            continue

        # Deduplicate identical domain spans
        seen_spans: set[tuple[int, int]] = set()
        uniq_domains: list[dict[str, Any]] = []
        for d in sorted(valid_domains, key=lambda x: (x["start"], x["end"])):
            span = (d["start"], d["end"])
            if span not in seen_spans:
                seen_spans.add(span)
                uniq_domains.append(d)

        primary_dom = uniq_domains[0]
        record_id = f"PL_{acc}"
        sw_flag = seq_len > SW_THRESH

        master_rows.append(
            {
                "record_id": record_id,
                "uniprot_acc": acc,
                "pdb_ids": pdb_ids_str,
                "organism": entry.get("organism", {}).get("scientificName", ""),
                "taxon_id": taxon_id,
                "lineage_order": get_lineage_order(entry),
                "lectin_fold": fold,
                "lectin_class": lclass,
                "lectin_family": family,
                "evidence_tier": evidence_tier,
                "seq_len": seq_len,
                "domain_start": primary_dom["start"],
                "domain_end": primary_dom["end"],
                "source_release": f"UniProt_2026_11|{label_source}",
                "_seq": seq,
                "_first_public": entry.get("entryAudit", {}).get("firstPublicDate", ""),
            }
        )

        for idx, d in enumerate(uniq_domains, start=1):
            d_seq = seq[d["start"] - 1 : d["end"]]
            domain_rows.append(
                {
                    "record_id": record_id,
                    "uniprot_acc": acc,
                    "domain_index": idx,
                    "domain_start": d["start"],
                    "domain_end": d["end"],
                    "domain_len": len(d_seq),
                    "multidomain_flag": len(uniq_domains) > 1 or seq_len > (len(d_seq) + 120),
                    "label_source": label_source,
                    "crop_source": d["crop_source"],
                    "interpro_id": d["interpro_id"],
                    "pfam_id": d["pfam_id"],
                    "requires_sliding_window": sw_flag,
                    "_dom_seq": d_seq,
                }
            )

    # Write lectin_master.csv (strictly 14 schema columns)
    master_cols = STUDY_CFG["schema"]["lectin_master_columns"]
    with (PROC_DIR / "lectin_master.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=master_cols)
        w.writeheader()
        for r in master_rows:
            w.writerow({c: r[c] for c in master_cols})

    # Write auxiliary metadata with sequences + firstPublicDate for downstream scripts
    with (PROC_DIR / "lectin_master_with_meta.json").open("w", encoding="utf-8") as f:
        json.dump(master_rows, f)

    # Write domain_instances.csv
    dom_cols = STUDY_CFG["schema"]["domain_instances_columns"]
    with (PROC_DIR / "domain_instances.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=dom_cols)
        w.writeheader()
        for r in domain_rows:
            w.writerow({c: r[c] for c in dom_cols})

    # Write exclusion_log.csv
    with (PROC_DIR / "exclusion_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["uniprot_acc", "reason", "detail"])
        w.writeheader()
        w.writerows(exclusion_rows)

    # Write FASTAs and exact deduplication ()
    dedup_rows: list[dict[str, str]] = []
    seen_full: dict[str, str] = {}
    with (PROC_DIR / "lectin_full_length.fasta").open("w", encoding="utf-8") as f_all, (
        PROC_DIR / "lectin_full_dedup.fasta"
    ).open("w", encoding="utf-8") as f_dedup:
        for r in master_rows:
            rid = r["record_id"]
            seq = r["_seq"]
            f_all.write(f">{rid}\n{seq}\n")
            if seq not in seen_full:
                seen_full[seq] = rid
                f_dedup.write(f">{rid}\n{seq}\n")
                dedup_rows.append({"level": "full_length", "record_id": rid, "canonical_id": rid})
            else:
                dedup_rows.append({"level": "full_length", "record_id": rid, "canonical_id": seen_full[seq]})

    seen_dom: dict[str, str] = {}
    with (PROC_DIR / "lectin_domains.fasta").open("w", encoding="utf-8") as d_all, (
        PROC_DIR / "lectin_domain_dedup.fasta"
    ).open("w", encoding="utf-8") as d_dedup:
        for r in domain_rows:
            did = f"{r['record_id']}_D{r['domain_index']}"
            dseq = r["_dom_seq"]
            d_all.write(f">{did}\n{dseq}\n")
            if dseq not in seen_dom:
                seen_dom[dseq] = did
                d_dedup.write(f">{did}\n{dseq}\n")
                dedup_rows.append({"level": "domain", "record_id": did, "canonical_id": did})
            else:
                dedup_rows.append({"level": "domain", "record_id": did, "canonical_id": seen_dom[dseq]})

    with (PROC_DIR / "dedup_map.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["level", "record_id", "canonical_id"])
        w.writeheader()
        w.writerows(dedup_rows)

    print(
        json.dumps(
            {
                "master_records": len(master_rows),
                "full_dedup_records": len(seen_full),
                "domain_instances": len(domain_rows),
                "domain_dedup_records": len(seen_dom),
                "excluded_records": len(exclusion_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

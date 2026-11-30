"""Label-circularity audit, hard-negative/decoy set, and temporal hold-out."""

from __future__ import annotations

import csv
import json
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
STUDY_CFG = yaml.safe_load((P7 / "configs" / "study.yaml").read_text(encoding="utf-8"))

RAW_DIR = P7 / "data" / "raw"
PROC_DIR = P7 / "data" / "processed"
OUT_TABLES = P7 / "outputs" / "tables"
OUT_METRICS = P7 / "outputs" / "metrics"

STANDARD_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
MIN_LEN = STUDY_CFG["sequence_qc"]["min_len"]
MAX_LEN = STUDY_CFG["sequence_qc"]["max_len"]
CUTOFF_DATE = STUDY_CFG["temporal_cutoff"]["esm2_uniref50_cutoff"]


def uniprot_search_limited(query: str, max_records: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    params = {"query": query, "format": "json", "size": "500"}
    next_url: str | None = f"https://rest.uniprot.org/uniprotkb/search?{urllib.parse.urlencode(params)}"
    while next_url and len(results) < max_records:
        req = urllib.request.Request(next_url, headers={"User-Agent": "LablabResearchPaper7/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            link_header = resp.headers.get("Link", "")
            payload = json.loads(resp.read().decode("utf-8"))
        results.extend(payload.get("results", []))
        next_url = None
        if 'rel="next"' in link_header:
            for part in link_header.split(","):
                if 'rel="next"' in part:
                    next_url = part.split(";")[0].strip().strip("<>")
                    break
        time.sleep(0.15)
    return results[:max_records]


def fetch_rcsb_release_dates(pdb_ids: list[str]) -> dict[str, str]:
    cache_path = RAW_DIR / "rcsb_release_dates_cache.json"
    cache: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    missing = [p for p in sorted(set(pdb_ids)) if p and p not in cache]
    for pdb_id in missing:
        url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "LablabResearchPaper7/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rel = data.get("rcsb_accession_info", {}).get("initial_release_date", "")
            cache[pdb_id] = rel[:10] if rel else ""
        except Exception:
            cache[pdb_id] = ""
        time.sleep(0.05)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return cache


def run_t30(master: list[dict[str, Any]], domains: list[dict[str, str]]) -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    # 1. Label-circularity table
    dom_by_rec: dict[str, dict[str, str]] = {}
    for d in domains:
        if d["record_id"] not in dom_by_rec:
            dom_by_rec[d["record_id"]] = d

    circ_counts: Counter[tuple[str, str, str]] = Counter()
    for r in master:
        d = dom_by_rec.get(r["record_id"], {})
        circ_counts[(r["lectin_family"], d.get("label_source", "Unknown"), d.get("crop_source", "Unknown"))] += 1

    with (OUT_TABLES / "label_circularity_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lectin_family", "label_source", "crop_source", "count"])
        for (fam, lsrc, csrc), cnt in sorted(circ_counts.items()):
            w.writerow([fam, lsrc, csrc, cnt])

    # 2. Label-free crops (central 250 aa window, independent of InterPro boundaries)
    with (PROC_DIR / "lectin_labelfree_crops.fasta").open("w", encoding="utf-8") as f:
        for r in master:
            seq = r["_seq"]
            if len(seq) <= 250:
                crop = seq
            else:
                mid = len(seq) // 2
                start = max(0, mid - 125)
                crop = seq[start : start + 250]
            f.write(f">{r['record_id']}_LF\n{crop}\n")

    # 3. Stratified >=50-record adjudication sample
    rng = random.Random(42)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in master:
        by_fam[r["lectin_family"]].append(r)

    sample: list[dict[str, Any]] = []
    # Take proportional stratified sample up to 60 records
    target_n = min(60, len(master))
    fams = sorted(by_fam.keys())
    while len(sample) < target_n:
        added = False
        for fam in fams:
            pool = [x for x in by_fam[fam] if x not in sample]
            if pool and len(sample) < target_n:
                sample.append(rng.choice(pool))
                added = True
        if not added:
            break

    # Cross-check against UniProt protein names & UniLectin3D annotations
    up_reviewed = json.loads((RAW_DIR / "uniprot_viridiplantae_reviewed_lectins.json").read_text(encoding="utf-8"))["results"]
    up_linked = json.loads((RAW_DIR / "uniprot_unilectin_linked.json").read_text(encoding="utf-8"))["results"]
    up_name_map: dict[str, str] = {}
    for e in up_reviewed + up_linked:
        acc = e.get("primaryAccession", "")
        pname = (
            e.get("proteinDescription", {})
            .get("recommendedName", {})
            .get("fullName", {})
            .get("value", "")
        )
        if not pname:
            sub = e.get("proteinDescription", {}).get("submissionNames", [])
            if sub:
                pname = sub[0].get("fullName", {}).get("value", "")
        up_name_map[acc] = pname

    adj_rows: list[dict[str, str]] = []
    discrepancies = 0
    for r in sample:
        acc = r["uniprot_acc"]
        pname = up_name_map.get(acc, "")
        d = dom_by_rec.get(r["record_id"], {})
        # Check for obvious non-lectin protein name conflicts
        pname_l = pname.lower()
        is_discrepancy = any(bad in pname_l for bad in ("arcelin", "alpha-amylase inhibitor")) and "lectin" not in pname_l
        if is_discrepancy:
            discrepancies += 1
        adj_rows.append(
            {
                "record_id": r["record_id"],
                "uniprot_acc": acc,
                "lectin_family": r["lectin_family"],
                "evidence_tier": r["evidence_tier"],
                "label_source": d.get("label_source", ""),
                "pdb_ids": r["pdb_ids"],
                "uniprot_protein_name": pname,
                "adjudication_status": "discrepancy" if is_discrepancy else "confirmed",
            }
        )

    with (OUT_TABLES / "label_adjudication_sample_50.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(adj_rows[0].keys()))
        w.writeheader()
        w.writerows(adj_rows)

    (OUT_METRICS / "label_adjudication_summary.json").write_text(
        json.dumps(
            {
                "sample_size": len(adj_rows),
                "discrepancies": discrepancies,
                "observed_label_error_rate": round(discrepancies / max(1, len(adj_rows)), 4),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_t31(master: list[dict[str, Any]]) -> dict[str, int]:
    pos_accs = {r["uniprot_acc"] for r in master}
    pos_seqs = {r["_seq"] for r in master}

    # Fetch 1) general reviewed Viridiplantae non-lectins, 2) arcelins/alpha-amylase inhibitors, 3) LecRK kinase domains
    non_lectins = uniprot_search_limited('(taxonomy_id:33090) AND (reviewed:true) NOT (lectin) NOT ("carbohydrate-binding")', 1000)
    hard_decoys = uniprot_search_limited('(taxonomy_id:33090) AND (reviewed:true) AND ("arcelin" OR "alpha-amylase inhibitor")', 250)
    lecrk_entries = uniprot_search_limited('(taxonomy_id:33090) AND (reviewed:true) AND ("lectin") AND ("protein kinase")', 250)

    neg_rows: list[dict[str, Any]] = []
    seen_neg_seqs: set[str] = set()

    def add_neg(acc: str, seq: str, org: str, tax: Any, neg_type: str) -> None:
        if acc in pos_accs or seq in pos_seqs or seq in seen_neg_seqs:
            return
        if len(seq) < MIN_LEN or len(seq) > MAX_LEN or not STANDARD_AA_RE.match(seq):
            return
        seen_neg_seqs.add(seq)
        neg_rows.append(
            {
                "neg_id": f"NEG_{neg_type}_{acc}",
                "uniprot_acc": acc,
                "organism": org,
                "taxon_id": tax,
                "neg_type": neg_type,
                "seq_len": len(seq),
                "seq": seq,
            }
        )

    # 1. Hard decoys (arcelin / alpha-amylase inhibitor)
    for e in hard_decoys:
        acc = e.get("primaryAccession", "")
        seq = (e.get("sequence", {}).get("value") or "").strip().upper()
        add_neg(acc, seq, e.get("organism", {}).get("scientificName", ""), e.get("organism", {}).get("taxonId", ""), "arcelin_amylase_inh")

    # 2. LecRK kinase domains (strictly kinase domain only)
    for e in lecrk_entries:
        acc = e.get("primaryAccession", "")
        full_seq = (e.get("sequence", {}).get("value") or "").strip().upper()
        for feat in e.get("features", []):
            if feat.get("type") == "Domain" and "kinase" in (feat.get("description") or "").lower():
                loc = feat.get("location", {})
                s = loc.get("start", {}).get("value")
                en = loc.get("end", {}).get("value")
                if isinstance(s, int) and isinstance(en, int) and 1 <= s <= en <= len(full_seq):
                    kseq = full_seq[s - 1 : en]
                    add_neg(acc, kseq, e.get("organism", {}).get("scientificName", ""), e.get("organism", {}).get("taxonId", ""), "lecrk_kinase_dom")
                    break

    # 3. General Viridiplantae non-lectins (until >= 1.2x positives or exhausted)
    target_total = max(len(pos_seqs) + 200, int(len(pos_seqs) * 1.2))
    for e in non_lectins:
        if len(neg_rows) >= target_total:
            break
        acc = e.get("primaryAccession", "")
        seq = (e.get("sequence", {}).get("value") or "").strip().upper()
        add_neg(acc, seq, e.get("organism", {}).get("scientificName", ""), e.get("organism", {}).get("taxonId", ""), "viridiplantae_nonlectin")

    with (PROC_DIR / "hard_negatives.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["neg_id", "uniprot_acc", "organism", "taxon_id", "neg_type", "seq_len"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in neg_rows:
            w.writerow({c: r[c] for c in cols})

    with (PROC_DIR / "hard_negatives.fasta").open("w", encoding="utf-8") as f:
        for r in neg_rows:
            f.write(f">{r['neg_id']}\n{r['seq']}\n")

    counts = dict(Counter(r["neg_type"] for r in neg_rows))
    counts["total_negatives"] = len(neg_rows)
    return counts


def run_t32(master: list[dict[str, Any]]) -> dict[str, Any]:
    all_pdbs = [p for r in master for p in (r["pdb_ids"].split(";") if r["pdb_ids"] else []) if p]
    pdb_dates = fetch_rcsb_release_dates(all_pdbs)

    temporal_rows: list[dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    fam_total: Counter[str] = Counter()

    for r in master:
        fam = r["lectin_family"]
        fam_total[fam] += 1
        up_date = r.get("_first_public", "")
        pdbs = [p for p in r["pdb_ids"].split(";") if p]
        pdb_rel_dates = [pdb_dates.get(p, "") for p in pdbs if pdb_dates.get(p, "")]
        earliest_pdb = min(pdb_rel_dates) if pdb_rel_dates else ""
        latest_pdb = max(pdb_rel_dates) if pdb_rel_dates else ""

        post_uniprot = bool(up_date and up_date > CUTOFF_DATE)
        post_pdb = bool(latest_pdb and latest_pdb > CUTOFF_DATE)
        if post_uniprot or post_pdb:
            fam_counts[fam] += 1
            temporal_rows.append(
                {
                    "record_id": r["record_id"],
                    "uniprot_acc": r["uniprot_acc"],
                    "lectin_fold": r["lectin_fold"],
                    "lectin_class": r["lectin_class"],
                    "lectin_family": fam,
                    "uniprot_first_public": up_date,
                    "earliest_pdb_release": earliest_pdb,
                    "latest_pdb_release": latest_pdb,
                    "post_cutoff_reason": "uniprot_and_pdb" if (post_uniprot and post_pdb) else ("uniprot" if post_uniprot else "pdb"),
                }
            )

    with (PROC_DIR / "temporal_holdout.csv").open("w", newline="", encoding="utf-8") as f:
        cols = [
            "record_id",
            "uniprot_acc",
            "lectin_fold",
            "lectin_class",
            "lectin_family",
            "uniprot_first_public",
            "earliest_pdb_release",
            "latest_pdb_release",
            "post_cutoff_reason",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(temporal_rows)

    min_t = STUDY_CFG["adequacy"]["min_temporal_family_sequences"]
    with (OUT_TABLES / "temporal_holdout_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lectin_family", "total_sequences", "post_cutoff_sequences", "temporal_status"])
        for fam in sorted(fam_total.keys()):
            c = fam_counts[fam]
            status = "testable" if c >= min_t else "untestable"
            w.writerow([fam, fam_total[fam], c, status])

    return {
        "cutoff_date": CUTOFF_DATE,
        "total_post_cutoff_records": len(temporal_rows),
        "testable_families": sum(1 for f in fam_total if fam_counts[f] >= min_t),
        "untestable_families": sum(1 for f in fam_total if fam_counts[f] < min_t),
    }


def main() -> None:
    master = json.loads((PROC_DIR / "lectin_master_with_meta.json").read_text(encoding="utf-8"))
    with (PROC_DIR / "domain_instances.csv").open("r", encoding="utf-8") as f:
        domains = list(csv.DictReader(f))

    run_t30(master, domains)
    neg_summary = run_t31(master)
    temp_summary = run_t32(master)
    print(json.dumps({"negatives": neg_summary, "temporal": temp_summary}, indent=2))


if __name__ == "__main__":
    main()

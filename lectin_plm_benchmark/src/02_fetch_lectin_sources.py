"""& Retrieve UniLectin3D plant lectins and UniProtKB reviewed Viridiplantae lectins."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "lectin_plm_benchmark" / "data" / "raw"
P3_UNILECTIN_CACHE = ROOT / "shared" / "protein_registry" / "downloads" / "atlas_sequences" / "unilectin3d_plant_lectins.json"

TZ_DHAKA = timezone(timedelta(hours=6))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_unilectin3d(out_path: Path) -> dict[str, Any]:
    url = "https://unilectin.unige.ch/api/getlectins"
    payload = {
        "getcolumns": "lectin.lectin_id,lectin.pdb,chain,fold,class,family,origin,species,resolution,uniprot,protein_name",
        "wherecolumn": "origin",
        "isvalue": "Plant lectins",
        "limit": "-1",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "LablabResearchPaper7/1.0"},
        method="POST",
    )
    source_mode = "live_api"
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_bytes = resp.read()
        rows = json.loads(raw_bytes.decode("utf-8"))
        out_path.write_bytes(raw_bytes)
    except Exception as exc:
        if P3_UNILECTIN_CACHE.exists():
            source_mode = f"atlas_cache_fallback ({type(exc).__name__}: {exc})"
            shutil.copy2(P3_UNILECTIN_CACHE, out_path)
            rows = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            raise
    return {
        "source": "UniLectin3D REST API",
        "url": url,
        "payload": payload,
        "source_mode": source_mode,
        "row_count": len(rows),
        "file": str(out_path.relative_to(ROOT)),
        "sha256": sha256_file(out_path),
    }


def fetch_uniprot_search(query: str, out_path: Path) -> dict[str, Any]:
    base_url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": query,
        "format": "json",
        "size": "500",
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    all_results: list[dict[str, Any]] = []
    next_url: str | None = url
    pages = 0
    while next_url:
        req = urllib.request.Request(next_url, headers={"User-Agent": "LablabResearchPaper7/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            link_header = resp.headers.get("Link", "")
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("results", [])
        all_results.extend(batch)
        pages += 1
        next_url = None
        if 'rel="next"' in link_header:
            for part in link_header.split(","):
                if 'rel="next"' in part:
                    next_url = part.split(";")[0].strip().strip("<>")
                    break
        time.sleep(0.15)

    out_path.write_text(json.dumps({"results": all_results}, indent=2), encoding="utf-8")
    return {
        "source": "UniProtKB REST Search",
        "url": url,
        "query": query,
        "pages": pages,
        "entry_count": len(all_results),
        "file": str(out_path.relative_to(ROOT)),
        "sha256": sha256_file(out_path),
    }


def fetch_uniprot_accessions(accessions: list[str], out_path: Path) -> dict[str, Any]:
    import re
    acc_re = re.compile(r"^[A-Z0-9]{6,10}$")
    unique_accs = sorted({a.strip().upper() for a in accessions if a and acc_re.match(a.strip().upper())})
    all_results: list[dict[str, Any]] = []
    failed: list[str] = []
    batch_size = 25
    for i in range(0, len(unique_accs), batch_size):
        chunk = unique_accs[i : i + batch_size]
        query = " OR ".join(f"accession:{acc}" for acc in chunk)
        params = {"query": query, "format": "json", "size": str(batch_size)}
        url = f"https://rest.uniprot.org/uniprotkb/search?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "LablabResearchPaper7/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            all_results.extend(payload.get("results", []))
        except Exception:
            for acc in chunk:
                try:
                    u = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
                    r = urllib.request.Request(u, headers={"User-Agent": "LablabResearchPaper7/1.0"})
                    with urllib.request.urlopen(r, timeout=20) as resp2:
                        all_results.append(json.loads(resp2.read().decode("utf-8")))
                except Exception:
                    failed.append(acc)
                time.sleep(0.05)
        time.sleep(0.15)

    out_path.write_text(json.dumps({"results": all_results}, indent=2), encoding="utf-8")
    return {
        "source": "UniProtKB Linked UniLectin3D Accessions",
        "requested_accessions": len(unique_accs),
        "returned_entries": len(all_results),
        "failed_accessions": failed,
        "file": str(out_path.relative_to(ROOT)),
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(TZ_DHAKA).isoformat()

    ul_path = RAW_DIR / "unilectin3d_plant_lectins.json"
    ul_meta = fetch_unilectin3d(ul_path)
    ul_raw = json.loads(ul_path.read_text(encoding="utf-8"))
    if ul_raw and isinstance(ul_raw[0], list):
        header = ul_raw[0]
        ul_rows = [dict(zip(header, r)) for r in ul_raw[1:]]
        ul_meta["row_count"] = len(ul_rows)
    else:
        ul_rows = ul_raw

    up_query = "(lectin) AND (taxonomy_id:33090) AND (reviewed:true)"
    up_path = RAW_DIR / "uniprot_viridiplantae_reviewed_lectins.json"
    up_meta = fetch_uniprot_search(up_query, up_path)

    up_linked_accs = []
    for row in ul_rows:
        acc = (row.get("uniprot") or "").strip()
        if acc:
            # Handle occasional comma/semicolon separated accessions
            for part in acc.replace(";", ",").split(","):
                p = part.strip()
                if p and p.upper() not in ("NULL", "NONE", "NA"):
                    up_linked_accs.append(p)

    up_linked_path = RAW_DIR / "uniprot_unilectin_linked.json"
    up_linked_meta = fetch_uniprot_accessions(up_linked_accs, up_linked_path)

    metadata = {
        "retrieved_at_utc06": ts,
        "sources": [ul_meta, up_meta, up_linked_meta],
    }
    meta_path = RAW_DIR / "download_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

"""independent 30%-identity clusters among UNREVIEWED (TrEMBL) Viridiplantae receptor kinases with a lectin Pfam + kinase Pfam.
Evidence tier would be 'predicted' (labels follow the lectin Pfam, so family labels are Pfam-defined). No modelling is done here."""
from __future__ import annotations

import json
import subprocess
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R3 = ROOT / "lectin_plm_benchmark" / "stage4"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"


def main() -> None:
    out = {}
    uid, gid = subprocess.check_output(["id", "-u"]).decode().strip(), subprocess.check_output(["id", "-g"]).decode().strip()
    rel = lambda p: str(p.relative_to(ROOT))
    for pf, name in (("PF00139", "L-type"), ("PF01453", "G-type")):
        q = f"(taxonomy_id:33090) AND (reviewed:false) AND (xref:pfam-{pf}) AND (xref:pfam-PF00069) AND (length:[400 TO 1100])"
        url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode({"query": q, "format": "fasta", "compressed": "false"})
        fa = R3 / "data" / f"trembl_{name}.fasta"
        if not fa.exists():
            fa.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=600).read())
        n = sum(1 for l in fa.read_text().splitlines() if l.startswith(">"))
        orgs = Counter(l.split("OS=")[1].split(" OX=")[0] for l in fa.read_text().splitlines() if l.startswith(">") and "OS=" in l)
        pref = R3 / "data" / f"trembl_{name}_clu"
        subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c",
                        f"mkdir -p {rel(R3)}/data/tmp_t && mmseqs easy-cluster {rel(fa)} {rel(pref)} {rel(R3)}/data/tmp_t --min-seq-id 0.3 -c 0.8 --cov-mode 0 --threads 4 >/dev/null 2>&1 && rm -rf {rel(R3)}/data/tmp_t"], check=True)
        reps = {l.split("\t")[0] for l in (R3 / "data" / f"trembl_{name}_clu_cluster.tsv").read_text().splitlines()}
        out[name] = {"n_sequences_400_1100aa": n, "n_species": len(orgs), "n_clusters_30pct_cov80": len(reps)}
        print(name, out[name], flush=True)
    (R3 / "outputs/metrics/s4_trembl_extension_count.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

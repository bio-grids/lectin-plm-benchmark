"""how many independent receptor-kinase clusters would reviewed UniProt records add?

Queries Swiss-Prot (reviewed) Viridiplantae entries that carry both a lectin-domain Pfam and a kinase Pfam, removes accessions already in the
benchmark, and clusters new + existing receptor kinases at 30% identity / 0.8 coverage. Output: counts per family. Host python; MMseqs2 in the phylo image.
The go/no-go for modelling is made on these counts before any new sequence enters an analysis.
"""

from __future__ import annotations

import csv
import json
import subprocess
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R3 = P7 / "stage4"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
LECTIN_PFAM = {"PF00139": "Legume lectin (L-type) receptor kinase", "PF01453": "GNA-like (G-type) receptor kinase", "PF00059": "C-type lectin receptor kinase", "PF01476": "LysM receptor kinase", "PF11721": "Malectin receptor kinase", "PF12819": "Malectin-like receptor kinase"}


def fetch(query: str) -> str:
    out, url = [], "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({"query": query, "format": "fasta", "size": 500})
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out.append(r.read().decode())
            link = r.headers.get("Link", "")
        url = link.split(">")[0].lstrip("<") if 'rel="next"' in link else ""
    return "".join(out)


def parse(txt: str) -> dict[str, str]:
    d, cur, buf = {}, "", []
    for l in txt.splitlines():
        if l.startswith(">"):
            if cur:
                d[cur] = "".join(buf)
            cur, buf = l.split("|")[1], []
        elif l.strip():
            buf.append(l.strip())
    if cur:
        d[cur] = "".join(buf)
    return d


def main() -> None:
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open())}
    have = {m["uniprot_acc"] for m in master.values()}
    seqs = {}
    fam_of = {}
    for pf, label in LECTIN_PFAM.items():
        d = parse(fetch(f"(taxonomy_id:33090) AND (reviewed:true) AND (xref:pfam-{pf}) AND (xref:pfam-PF00069)"))
        for acc, s in d.items():
            if 40 <= len(s) <= 3000 and set(s) <= set("ACDEFGHIKLMNPQRSTVWY"):
                seqs[acc] = s
                fam_of[acc] = label
    existing = {m["uniprot_acc"]: m for m in master.values()}
    arch = {r["id"]: r for r in csv.DictReader((R3 / "outputs/tables/s4_architecture_table.csv").open()) if r["set"] == "benchmark" and r["n_kinase_domains"] != "0"}
    old = {master[i]["uniprot_acc"]: i for i in arch}
    new = {a: s for a, s in seqs.items() if a not in have}
    fa = R3 / "data/extension_candidates.fasta"
    bench_seq = {}
    cur = ""
    for l in (P7 / "data/processed/lectin_full_dedup.fasta").read_text().splitlines():
        if l.startswith(">"):
            cur = l[1:].split()[0]
            bench_seq[cur] = ""
        else:
            bench_seq[cur] += l.strip()
    fa.write_text("".join(f">NEW_{a}\n{s}\n" for a, s in new.items()) + "".join(f">OLD_{i}\n{bench_seq[i]}\n" for i in arch.values() if False) + "".join(f">OLD_{i}\n{bench_seq[i]}\n" for i in arch))
    uid, gid = subprocess.check_output(["id", "-u"]).decode().strip(), subprocess.check_output(["id", "-g"]).decode().strip()
    rel = lambda p: str(p.relative_to(ROOT))
    pref = R3 / "data/ext_cluster"
    subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c",
                    f"mkdir -p {rel(R3)}/data/ext_tmp && mmseqs easy-cluster {rel(fa)} {rel(pref)} {rel(R3)}/data/ext_tmp --min-seq-id 0.3 -c 0.8 --cov-mode 0 --threads 4 >/dev/null 2>&1 && rm -rf {rel(R3)}/data/ext_tmp"], check=True)
    members = defaultdict(list)
    for l in (R3 / "data/ext_cluster_cluster.tsv").read_text().splitlines():
        rep, m = l.split("\t")
        members[rep].append(m)
    rows = []
    cl_new = defaultdict(set)
    for rep, ms in members.items():
        n_new = [m for m in ms if m.startswith("NEW_")]
        n_old = [m for m in ms if m.startswith("OLD_")]
        fams = Counter(fam_of[m[4:]] for m in n_new)
        old_fams = Counter(master[m[4:]]["lectin_family"] for m in n_old)
        rows.append({"cluster_rep": rep, "n_new": len(n_new), "n_existing": len(n_old), "new_families": dict(fams), "existing_families": dict(old_fams)})
    summ = {"n_new_reviewed_candidates_not_in_benchmark": len(new), "new_by_label": dict(Counter(fam_of[a] for a in new)),
            "existing_receptor_kinases": len(arch), "n_clusters_total": len(members),
            "clusters_with_new_only": sum(1 for r in rows if r["n_new"] and not r["n_existing"]), "clusters_with_existing": sum(1 for r in rows if r["n_existing"]),
            "new_clusters_by_label": dict(Counter(lbl for r in rows if r["n_new"] and not r["n_existing"] for lbl in (max(r["new_families"], key=r["new_families"].get),)))}
    (R3 / "outputs/metrics/s4_extension_count.json").write_text(json.dumps(summ, indent=2) + "\n")
    (R3 / "outputs/tables/s4_extension_clusters.csv").write_text("cluster_rep,n_new,n_existing,new_families,existing_families\n" + "\n".join(f"{r['cluster_rep']},{r['n_new']},{r['n_existing']},\"{r['new_families']}\",\"{r['existing_families']}\"" for r in rows) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

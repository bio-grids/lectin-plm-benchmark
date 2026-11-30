"""All-against-all MMseqs2 search of the legume L-type and GNA-like benchmark sequences, with whole sequences and with the receptor kinases reduced to their lectin region.
Host script (standard library only); runs MMseqs2 in the pinned phylo container. Output: stage6/data/network/*.tsv"""
from __future__ import annotations
import csv, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; P7 = ROOT / "lectin_plm_benchmark"; D = P7 / "stage6/data/network"; D.mkdir(parents=True, exist_ok=True)
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"; FAMS = ("Legume lectin (L-type)", "GNA-like (monocot)")

def fasta(p: Path) -> dict[str, str]:
    d, cur = {}, None
    for l in p.read_text().splitlines():
        if l.startswith(">"): cur = l[1:].split()[0]; d[cur] = ""
        elif cur: d[cur] += l.strip()
    return d

def main() -> None:
    lab = {r["record_id"]: r["lectin_family"] for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8"))}
    seq = fasta(P7 / "data/processed/lectin_full_dedup.fasta"); var = fasta(P7 / "stage4/data/variants.fasta")
    ids = sorted(i for i in seq if lab.get(i) in FAMS)
    (D / "full.fasta").write_text("".join(f">{i}\n{seq[i]}\n" for i in ids))
    (D / "lectin_only.fasta").write_text("".join(f">{i}\n{var.get(i + '|a', seq[i])}\n" for i in ids))
    (D / "nodes.tsv").write_text("id\tfamily\n" + "".join(f"{i}\t{lab[i]}\n" for i in ids))
    uid = subprocess.check_output(["id", "-u"]).decode().strip(); gid = subprocess.check_output(["id", "-g"]).decode().strip()
    rel = lambda p: p.relative_to(ROOT).as_posix()
    for name in ("full", "lectin_only"):
        cmd = (f"mkdir -p {rel(D)}/tmp_{name} && mmseqs easy-search {rel(D / (name + '.fasta'))} {rel(D / (name + '.fasta'))} {rel(D / (name + '_hits.tsv'))} {rel(D)}/tmp_{name} "
               f"-e 1e-5 --min-seq-id 0.3 -c 0 --cov-mode 0 -s 7.5 --max-seqs 1000 --format-output query,target,pident,bits,evalue,qcov,tcov && rm -rf {rel(D)}/tmp_{name}")
        subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c", cmd], check=True)
    print(len(ids), "nodes")

if __name__ == "__main__": main()

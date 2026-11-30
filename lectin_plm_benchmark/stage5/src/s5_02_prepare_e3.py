"""E3 () host step: build profiles for ablated training sets and search the independent representatives; reps-vs-reps MMseqs2 for the dosage curve.
Uses the E2 inputs (stage4/data/e2). Runs MMseqs2/HMMER in the phylo image."""
from __future__ import annotations
import csv, json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
E2 = P7 / "stage4/data/e2"
D = P7 / "stage5/data/e3"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
rel = lambda p: str(p.relative_to(ROOT))

def docker(cmd):
    uid = subprocess.check_output(["id", "-u"]).decode().strip(); gid = subprocess.check_output(["id", "-g"]).decode().strip()
    subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c", cmd], check=True)

def fasta(p):
    d, cur = {}, None
    for l in p.read_text().splitlines():
        if l.startswith(">"): cur = l[1:].split()[0]; d[cur] = ""
        elif cur: d[cur] += l.strip()
    return d

def main():
    D.mkdir(parents=True, exist_ok=True)
    lab = json.loads((E2 / "ref_labels.json").read_text())
    arch = [r for r in csv.DictReader((P7 / "stage4/outputs/tables/s4_architecture_table.csv").open()) if r["set"] == "benchmark"]
    rk = {r["id"] for r in arch if r["n_kinase_domains"] not in ("0", "")}
    L_rk = sorted(i for i in rk if lab.get(i) == "Legume lectin (L-type)"); G_rk = sorted(i for i in rk if lab.get(i) == "GNA-like (monocot)")
    json.dump({"L_rk": L_rk, "G_rk": G_rk}, (D / "rk_ids.json").open("w"))
    seq = fasta(E2 / "ref_all.fasta")
    for slug, fam, rem in (("legume_l", "Legume lectin (L-type)", L_rk), ("gna_like", "GNA-like (monocot)", G_rk)):
        keep = [i for i in seq if lab[i] == fam and i not in set(rem)]
        (D / f"ref_{slug}_noRK.fasta").write_text("".join(f">{i}\n{seq[i]}\n" for i in keep))
        print(slug, "noRK", len(keep))
    cmds = []
    for slug in ("legume_l", "gna_like"):
        a = D / f"ref_{slug}_noRK"
        cmds.append(f"mafft --auto --quiet {rel(a)}.fasta > {rel(a)}.aln && hmmbuild -n {slug} {rel(a)}.hmm {rel(a)}.aln >/dev/null")
    full = {s: E2 / f"ref_{s}.hmm" for s in ("legume_l", "gna_like", "jacalin", "hevein")}
    no = {s: D / f"ref_{s}_noRK.hmm" for s in ("legume_l", "gna_like")}
    cond = {"none": [no["legume_l"], no["gna_like"], full["jacalin"], full["hevein"]],
            "G": [no["legume_l"], full["gna_like"], full["jacalin"], full["hevein"]],   # G-type RK kept, L-type RK removed
            "L": [full["legume_l"], no["gna_like"], full["jacalin"], full["hevein"]]}   # L-type RK kept, G-type RK removed
    for c, ps in cond.items():
        cmds.append(f"cat {' '.join(rel(p) for p in ps)} > {rel(D / f'ref_{c}.hmm')} && hmmpress -f {rel(D / f'ref_{c}.hmm')} >/dev/null && hmmsearch --domtblout {rel(D / f'hmm_{c}.domtbl')} {rel(D / f'ref_{c}.hmm')} {rel(E2 / 'inputs.fasta')} >/dev/null")
    docker(" && ".join(cmds))
    # reps-vs-reps (full-length only) for the dosage curve
    s = fasta(E2 / "inputs.fasta")
    (D / "reps_full.fasta").write_text("".join(f">{k}\n{v}\n" for k, v in s.items() if k.endswith("|full")))
    docker(f"mkdir -p {rel(D)}/tmp && mmseqs easy-search {rel(D / 'reps_full.fasta')} {rel(D / 'reps_full.fasta')} {rel(D / 'reps_vs_reps.tsv')} {rel(D)}/tmp --format-output query,target,pident,bits,qcov,tcov -s 7.5 --max-seqs 1000 --threads 4 >/dev/null 2>&1; rm -rf {rel(D)}/tmp")
    print("done", len(L_rk), len(G_rk))

if __name__ == "__main__":
    main()

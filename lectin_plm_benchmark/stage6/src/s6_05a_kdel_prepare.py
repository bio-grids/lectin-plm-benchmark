"""External receptor-kinase panel with the kinase region deleted: (1) build the kinase-deleted inputs,
(2) run the searches (MMseqs2 against the benchmark, hmmsearch against the profile sets of the four training compositions) in the pinned phylo container. Host script, standard library only."""
from __future__ import annotations
import csv, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; P7 = ROOT / "lectin_plm_benchmark"
E2, E3, D = P7 / "stage4/data/e2", P7 / "stage5/data/e3", P7 / "stage6/data/kdel"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"


def fasta(p: Path) -> dict[str, str]:
    d, cur = {}, None
    for l in p.read_text().splitlines():
        if l.startswith(">"): cur = l[1:].split()[0]; d[cur] = ""
        elif cur: d[cur] += l.strip()
    return d

def main() -> None:
    reps = {r["id"]: r for r in csv.DictReader((P7 / "stage4/outputs/tables/s4_e2_representatives.csv").open()) if r["status"] == "ok"}
    seq = fasta(E2 / "inputs.fasta"); out, lost = [], 0
    for k, r in reps.items():
        s = seq[f"{k}|full"]; ks, ke = int(r["kinase_start"]), int(r["kinase_end"]); d = s[: ks - 1] + s[ke:]
        if len(d) < 40: lost += 1; continue
        out.append((f"{k}|kdel", d))
    D.mkdir(parents=True, exist_ok=True); (D / "inputs_kdel.fasta").write_text("".join(f">{i}\n{s}\n" for i, s in out)); print(len(out), "kinase-deleted inputs;", lost, "dropped (<40 residues)")
    uid = subprocess.check_output(["id", "-u"]).decode().strip(); gid = subprocess.check_output(["id", "-g"]).decode().strip(); rel = lambda p: p.relative_to(ROOT).as_posix()
    cmds = [f"mkdir -p {rel(D)}/tmp && mmseqs easy-search {rel(D / 'inputs_kdel.fasta')} {rel(E2 / 'ref_all.fasta')} {rel(D / 'mm1_kdel.tsv')} {rel(D)}/tmp --format-output query,target,pident,bits -s 7.5 --threads 4 >/dev/null 2>&1; rm -rf {rel(D)}/tmp"]
    for c, hmm in (("none", E3 / "ref_none.hmm"), ("G", E3 / "ref_G.hmm"), ("L", E3 / "ref_L.hmm"), ("both", E2 / "ref.hmm")):
        cmds.append(f"hmmsearch --domtblout {rel(D / f'hmm_{c}_kdel.domtbl')} {rel(hmm)} {rel(D / 'inputs_kdel.fasta')} >/dev/null")
    subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c", " && ".join(cmds)], check=True)
    print("searches done")

if __name__ == "__main__": main()

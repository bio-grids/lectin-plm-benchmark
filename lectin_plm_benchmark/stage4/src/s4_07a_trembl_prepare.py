"""E2: prepare the TrEMBL receptor-kinase replication. Host python; MMseqs2/HMMER in the phylo image.

Steps: cluster representatives (30% identity, coverage 0.8) of unreviewed Viridiplantae L-type and G-type receptor kinases -> locate lectin region
(Pfam PF00139 / PF01453) and kinase region (PF00069 / PF07714) with --cut_ga -> remove representatives >= 90% identical to a benchmark sequence ->
build lectin-region crops -> search full-length and crop inputs against ALL benchmark sequences (MMseqs2 1-NN) and against profiles built from ALL
benchmark sequences (HMMER3). The ESM-2 arm is run in the container (s4_07b).
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R3 = P7 / "stage4"
D = R3 / "data" / "e2"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
PF_HMM = ROOT / "prior_curation/hmm_baseline/pfam_profiles.hmm"
FAM = {"L-type": "Legume lectin (L-type)", "G-type": "GNA-like (monocot)"}
LECTIN_ACC = {"L-type": "PF00139", "G-type": "PF01453"}
SLUG = {"gna_like": "GNA-like (monocot)", "hevein": "Hevein / chitin-binding", "jacalin": "Jacalin-related", "legume_l": "Legume lectin (L-type)"}


def read_fasta(p: Path) -> dict[str, str]:
    d, cur, buf = {}, "", []
    for l in p.read_text().splitlines():
        if l.startswith(">"):
            if cur:
                d[cur] = "".join(buf)
            cur, buf = l[1:].split()[0], []
        elif l.strip():
            buf.append(l.strip())
    if cur:
        d[cur] = "".join(buf)
    return d


def docker(cmd: str) -> None:
    uid, gid = subprocess.check_output(["id", "-u"]).decode().strip(), subprocess.check_output(["id", "-g"]).decode().strip()
    subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c", cmd], check=True)


def main() -> None:
    D.mkdir(parents=True, exist_ok=True)
    rel = lambda p: str(p.relative_to(ROOT))
    reps = {}
    for t in FAM:
        for k, s in read_fasta(R3 / "data" / f"trembl_{t}_clu_rep_seq.fasta").items():
            reps[f"{t}|{k.split('|')[1]}"] = s
    (D / "reps.fasta").write_text("".join(f">{k}\n{v}\n" for k, v in reps.items()))
    bench = P7 / "data/processed/lectin_full_dedup.fasta"
    # domains (lectin + kinase) on the representatives
    if not (D / "kin.domtbl").exists():
        docker(f"hmmsearch --cut_ga --domtblout {rel(D / 'kin.domtbl')} {rel(R3 / 'data/hmm/kinase.hmm')} {rel(D / 'reps.fasta')} >/dev/null && "
               f"hmmsearch --cut_ga --domtblout {rel(D / 'lec.domtbl')} {rel(PF_HMM)} {rel(D / 'reps.fasta')} >/dev/null")
    kin, lec = defaultdict(list), defaultdict(list)
    for l in (D / "kin.domtbl").read_text().splitlines():
        if not l.startswith("#") and l.strip():
            p = l.split()
            kin[p[0]].append((int(p[19]), int(p[20])))
    for l in (D / "lec.domtbl").read_text().splitlines():
        if not l.startswith("#") and l.strip():
            p = l.split()
            lec[p[0]].append((p[4].split(".")[0], int(p[19]), int(p[20]), float(p[13])))
    # identity of each rep to the benchmark
    if not (D / "rep_vs_bench.tsv").exists():
        docker(f"mkdir -p {rel(D)}/tmp && mmseqs easy-search {rel(D / 'reps.fasta')} {rel(bench)} {rel(D / 'rep_vs_bench.tsv')} {rel(D)}/tmp --format-output query,target,pident,bits,qcov,tcov -s 7.5 --threads 4 >/dev/null 2>&1; rm -rf {rel(D)}/tmp")
    best = {}
    for l in (D / "rep_vs_bench.tsv").read_text().splitlines():
        p = l.split("\t")
        pid = float(p[2])
        pid = pid * 100 if pid <= 1 else pid
        if float(p[4]) >= 0.8:
            best[p[0]] = max(best.get(p[0], 0.0), pid)
    keep, rows = {}, []
    for k, s in reps.items():
        t = k.split("|")[0]
        lr = [x for x in lec.get(k, []) if x[0] == LECTIN_ACC[t]]
        kr = kin.get(k, [])
        status = "ok"
        if not lr or not kr:
            status = "missing_lectin_or_kinase_domain"
        elif best.get(k, 0.0) >= 90.0:
            status = "ge90pct_identical_to_benchmark"
        rows.append({"id": k, "type": t, "length": len(s), "identity_to_benchmark": round(best.get(k, 0.0), 1), "status": status,
                     "lectin_start": (max(lr, key=lambda x: x[3])[1] if lr else ""), "lectin_end": (max(lr, key=lambda x: x[3])[2] if lr else ""),
                     "kinase_start": min((x[0] for x in kr), default=""), "kinase_end": max((x[1] for x in kr), default="")})
        if status == "ok":
            bl = max(lr, key=lambda x: x[3])
            ls, le = bl[1], bl[2]  # best-scoring lectin domain only
            ks, ke = min(x[0] for x in kr), max(x[1] for x in kr)
            if le < ks and le - ls >= 40:
                keep[k] = {"full": s, "region": s[ls - 1 : le]}
            else:
                rows[-1]["status"] = "lectin_not_before_kinase_or_too_short"
    with (R3 / "outputs/tables/s4_e2_representatives.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (D / "inputs.fasta").write_text("".join(f">{k}|full\n{v['full']}\n>{k}|region\n{v['region']}\n" for k, v in keep.items()))
    # all-benchmark references: mmseqs 1-NN and HMMER3 profiles from all 411 sequences
    bseq = read_fasta(bench)
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open())}
    fams = {f: [i for i in bseq if master[i]["lectin_family"] == f] for f in SLUG.values()}
    cmds, files = [], []
    for slug, fam in SLUG.items():
        fa = D / f"ref_{slug}.fasta"
        fa.write_text("".join(f">{i}\n{bseq[i]}\n" for i in fams[fam]))
        cmds.append(f"mafft --auto --quiet {rel(fa)} > {rel(D / f'ref_{slug}.aln')} && hmmbuild -n {slug} {rel(D / f'ref_{slug}.hmm')} {rel(D / f'ref_{slug}.aln')} >/dev/null")
        files.append(rel(D / f"ref_{slug}.hmm"))
    elig = [i for f in fams.values() for i in f]
    (D / "ref_all.fasta").write_text("".join(f">{i}\n{bseq[i]}\n" for i in elig))
    (D / "ref_labels.json").write_text(json.dumps({i: master[i]["lectin_family"] for i in elig}))
    if not (D / "hmm.domtbl").exists():
        docker(" && ".join(cmds) + f" && cat {' '.join(files)} > {rel(D / 'ref.hmm')} && hmmpress -f {rel(D / 'ref.hmm')} >/dev/null && "
               f"hmmsearch --domtblout {rel(D / 'hmm.domtbl')} {rel(D / 'ref.hmm')} {rel(D / 'inputs.fasta')} >/dev/null && "
               f"mkdir -p {rel(D)}/tmp2 && mmseqs easy-search {rel(D / 'inputs.fasta')} {rel(D / 'ref_all.fasta')} {rel(D / 'mm1.tsv')} {rel(D)}/tmp2 --format-output query,target,pident,bits -s 7.5 --threads 4 >/dev/null 2>&1; rm -rf {rel(D)}/tmp2")
    stat = defaultdict(int)
    for r in rows:
        stat[(r["type"], r["status"])] += 1
    print({f"{k[0]}|{k[1]}": v for k, v in stat.items()}, "kept", len(keep))


if __name__ == "__main__":
    main()

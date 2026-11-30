"""build intervention variants of every kinase-containing benchmark sequence and search them against the train-only
databases of the stage 1 `full_30pct` splits (host python; MMseqs2 and HMMER run in the phylo image).

Variants: orig, a (lectin region only), b (kinase region deleted), c (lectin region
deleted), b_ctrl1-3 (random equal-length region outside the lectin region deleted), c_ctrl1-3 (random equal-length region outside the
kinase region deleted). Train-only models are unchanged; only the test input changes.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R3 = P7 / "stage4"
W = P7 / "data/interim/t13_33_work"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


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


def rand_region(L: int, n: int, forbid: tuple[int, int], rng: random.Random) -> tuple[int, int] | None:
    """0-based [s, e) of length n not overlapping forbid=[fs, fe) (0-based half-open)."""
    ok = [s for s in range(0, L - n + 1) if s + n <= forbid[0] or s >= forbid[1]]
    if not ok:
        return None
    s = rng.choice(ok)
    return s, s + n


def main() -> None:
    seqs = read_fasta(P7 / "data/processed/lectin_full_dedup.fasta")
    arch = {r["id"]: r for r in csv.DictReader((R3 / "outputs/tables/s4_architecture_table.csv").open()) if r["set"] == "benchmark" and r["n_kinase_domains"] != "0"}
    dom = {}
    for r in csv.DictReader((P7 / "data/processed/domain_instances.csv").open()):
        dom.setdefault(r["record_id"], r)
    rng = random.Random(20261127)
    variants: dict[str, str] = {}
    meta = []
    for i, a in sorted(arch.items()):
        s = seqs[i]
        L = len(s)
        ls, le = int(dom[i]["domain_start"]) - 1, int(dom[i]["domain_end"])
        ks, ke = int(a["kinase_start"]) - 1, int(a["kinase_end"])
        variants[f"{i}|orig"] = s
        variants[f"{i}|a"] = s[ls:le]
        variants[f"{i}|b"] = s[:ks] + s[ke:]
        variants[f"{i}|c"] = s[:ls] + s[le:]
        for k in (1, 2, 3):
            r = rand_region(L, ke - ks, (ls, le), rng)
            if r:
                variants[f"{i}|b_ctrl{k}"] = s[: r[0]] + s[r[1] :]
            r = rand_region(L, le - ls, (ks, ke), rng)
            if r:
                variants[f"{i}|c_ctrl{k}"] = s[: r[0]] + s[r[1] :]
        meta.append({"id": i, "length": L, "lectin_start": ls + 1, "lectin_end": le, "kinase_start": ks + 1, "kinase_end": ke})
    (R3 / "data").mkdir(exist_ok=True)
    (R3 / "outputs/tables/s4_variant_meta.csv").write_text("id,length,lectin_start,lectin_end,kinase_start,kinase_end\n" + "\n".join(",".join(str(m[k]) for k in ("id", "length", "lectin_start", "lectin_end", "kinase_start", "kinase_end")) for m in meta) + "\n")
    (R3 / "data/variants.fasta").write_text("".join(f">{k}\n{v}\n" for k, v in variants.items()))
    print("variants", len(variants), "min length", min(len(v) for v in variants.values()))

    uid, gid = subprocess.check_output(["id", "-u"]).decode().strip(), subprocess.check_output(["id", "-g"]).decode().strip()
    rel = lambda p: str(p.relative_to(ROOT))
    for seed in SEEDS:
        rows = list(csv.DictReader((P7 / f"data/processed/frozen_splits/full_30pct_seed{seed}.csv").open()))
        te = {r["id"] for r in rows if r["split"] == "test"}
        ids = [i for i in arch if i in te]
        if not ids:
            continue
        sd = R3 / "data" / f"search_s{seed}"
        sd.mkdir(exist_ok=True)
        q = sd / "queries.fasta"
        q.write_text("".join(f">{k}\n{v}\n" for k, v in variants.items() if k.split("|")[0] in te))
        train = W / f"full_30pct_s{seed}" / "train.fasta"
        profiles = W / f"full_30pct_s{seed}" / "train_profiles.hmm"
        cmd = (f"mkdir -p {rel(sd)}/tmp && "
               f"mmseqs easy-search {rel(q)} {rel(train)} {rel(sd / 'mm1.tsv')} {rel(sd / 'tmp')} --format-output query,target,pident,bits,evalue,qstart,qend,qlen,tstart,tend -s 7.5 --threads 4 >/dev/null 2>&1 && rm -rf {rel(sd)}/tmp && "
               f"mkdir -p {rel(sd)}/tmp && mmseqs easy-search {rel(q)} {rel(train)} {rel(sd / 'mmiter.tsv')} {rel(sd / 'tmp')} --num-iterations 3 -s 7.5 --threads 4 --format-output query,target,evalue,bits >/dev/null 2>&1 && rm -rf {rel(sd)}/tmp && "
               f"hmmsearch --domtblout {rel(sd / 'hmm.domtbl')} {rel(profiles)} {rel(q)} >/dev/null")
        if not (sd / "hmm.domtbl").exists():
            subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c", cmd], check=True)
        print("seed", seed, "kinase-containing test sequences", len(ids), flush=True)


if __name__ == "__main__":
    main()

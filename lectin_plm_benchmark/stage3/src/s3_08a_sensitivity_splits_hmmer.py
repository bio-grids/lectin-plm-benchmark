"""clustering-threshold sensitivity. Builds full-length 4-family splits at 40% and 50% single-linkage identity and runs train-only HMMER3.
Host python (stdlib only); HMMER runs in the phylo image.

For each rule/seed: build one profile per family from TRAIN domains only, search VAL+TEST domains, tune the E-value
threshold on VAL only (same grid as stage 1), write predictions. A family with a single train domain gets a single-sequence profile.
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R2 = P7 / "stage3"
SPLITS = R2 / "data" / "frozen_splits"
WORK = R2 / "data" / "hmmer_sens_work"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
EVALUES = [10.0, 1.0, 1e-1, 1e-3, 1e-5, 1e-10]  # stage 3: grid extended beyond stage 1 (stage 1 always selected the 0.1 edge)
SLUGS = {"GNA-like (monocot)": "gna_like", "Hevein / chitin-binding": "hevein", "Jacalin-related": "jacalin", "Legume lectin (L-type)": "legume_l"}
SLUG2FAM = {v: k for k, v in SLUGS.items()}


def read_fasta(p: Path) -> dict[str, str]:
    seqs, cur, buf = {}, "", []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                seqs[cur] = "".join(buf)
            cur, buf = line[1:].strip().split()[0], []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        seqs[cur] = "".join(buf)
    return seqs


def write_fasta(p: Path, ids: list[str], seqs: dict[str, str]) -> None:
    p.write_text("".join(f">{i}\n{seqs[i]}\n" for i in ids), encoding="utf-8")


def macro_f1(yt: list[str], yp: list[str], labels: list[str]) -> float:
    fs = []
    for l in labels:
        tp = sum(1 for a, b in zip(yt, yp) if a == l and b == l)
        fp = sum(1 for a, b in zip(yt, yp) if a != l and b == l)
        fn = sum(1 for a, b in zip(yt, yp) if a == l and b != l)
        fs.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(fs) / len(fs)


def docker(cmd: str) -> None:
    uid = subprocess.check_output(["id", "-u"]).decode().strip()
    gid = subprocess.check_output(["id", "-g"]).decode().strip()
    subprocess.run(["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{ROOT}:/workspace", "-w", "/workspace", IMAGE, "sh", "-c", cmd], check=True)


def components(ids, tsv, thr):
    parent = {x: x for x in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    s = set(ids)
    for line in tsv.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 6 and p[0] in s and p[1] in s and p[0] != p[1]:
            pid = float(p[2])
            pid = pid * 100 if pid <= 1.0 else pid
            if pid >= thr and float(p[4]) >= 0.8 and float(p[5]) >= 0.8:
                a, b = find(p[0]), find(p[1])
                if a != b:
                    parent[b] = a
    return {x: f"CC_{find(x)}" for x in ids}


def main() -> None:
    import random
    from collections import Counter
    WORK.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    seqs = read_fasta(P7 / "data" / "processed" / "lectin_full_dedup.fasta")
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8"))}
    ids = sorted(i for i in seqs if master[i]["lectin_family"] in SLUGS)
    labels = sorted(SLUGS)
    out = []
    for thr in (40, 50):
        cl = components(ids, P7 / "data/interim/mmseqs_allvsall_full.tsv", float(thr))
        members = defaultdict(list)
        for i in ids:
            members[cl[i]].append(i)
        by_major = defaultdict(list)
        for c, ms in members.items():
            by_major[Counter(master[m]["lectin_family"] for m in ms).most_common(1)[0][0]].append(c)
        for seed in SEEDS:
            rng = random.Random(seed)
            split_of = {}
            for lab in sorted(by_major):
                g = sorted(by_major[lab])
                rng.shuffle(g)
                n = len(g)
                if n >= 3:
                    nv = max(1, round(0.2 * n)); nt = max(1, round(0.2 * n))
                    if nv + nt >= n:
                        nv, nt = 1, 1
                    ntr = n - nv - nt
                elif n == 2:
                    ntr, nv, nt = 1, 0, 1
                else:
                    ntr, nv, nt = 1, 0, 0
                for k, c in enumerate(g):
                    split_of[c] = "train" if k < ntr else ("val" if k < ntr + nv else "test")
            rows = [{"id": i, "label": master[i]["lectin_family"], "cluster_id": cl[i], "split": split_of[cl[i]]} for i in ids]
            with (SPLITS / f"sens{thr}_seed{seed}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "label", "cluster_id", "split"])
                w.writeheader()
                w.writerows(rows)
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"]) for r in rows if r["split"] == "test"]
            if not va or not te:
                continue
            sd = WORK / f"s{thr}_s{seed}"
            sd.mkdir(exist_ok=True)
            write_fasta(sd / "eval.fasta", [i for i, _ in va + te], seqs)
            cmds, files = [], []
            rel = lambda n: str((sd / n).relative_to(ROOT))
            for fam, slug in SLUGS.items():
                mem = [i for i, l in tr if l == fam]
                write_fasta(sd / f"{slug}.fasta", mem, seqs)
                if len(mem) >= 2:
                    cmds.append(f"mafft --auto --quiet {rel(slug + '.fasta')} > {rel(slug + '.aln')} && hmmbuild -n {slug} {rel(slug + '.hmm')} {rel(slug + '.aln')} >/dev/null")
                else:
                    cmds.append(f"hmmbuild -n {slug} {rel(slug + '.hmm')} {rel(slug + '.fasta')} >/dev/null")
                files.append(rel(slug + ".hmm"))
            tbl = sd / "hmmer3.tbl"
            if not tbl.exists():
                docker(" && ".join(cmds) + f" && cat {' '.join(files)} > {rel('db.hmm')} && hmmpress -f {rel('db.hmm')} >/dev/null && hmmsearch --tblout {rel('hmmer3.tbl')} {rel('db.hmm')} {rel('eval.fasta')} >/dev/null")
            hits = defaultdict(list)
            for line in tbl.read_text(encoding="utf-8").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                hits[p[0]].append((p[2], float(p[4]), float(p[5])))

            def pred(q, e):
                c = [h for h in hits.get(q, []) if h[1] <= e and h[0] in SLUG2FAM]
                return SLUG2FAM[max(c, key=lambda h: (h[2], -h[1]))[0]] if c else "__ABSTAIN__"

            best_e, best_f = 1e-3, -1.0
            for e in EVALUES:
                f = macro_f1([y for _, y in va], [pred(i, e) for i, _ in va], labels)
                if f > best_f:
                    best_f, best_e = f, e
            for i, y in te:
                out.append({"thr": thr, "seed": seed, "id": i, "y_true": y, "y_pred": pred(i, best_e), "evalue": best_e})
            print(thr, seed, round(best_f, 3), best_e, flush=True)
    (R2 / "data" / "hmmer_sens_preds.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""corrected hierarchy splits + train-only HMMER3 at fold / class / family level. Host python (stdlib only).

Correction of a stage 2 defect: stage 2 `s2_07_broaden_hierarchy.py` listed the core family as "Ricin-B / R-type", but the data call it
"Ricin-B", so Ricin-B (22 sequences) was silently folded into `Other_lectin` at family level. Here each level uses the top-5
labels by size (exact names from lectin_master.csv) plus one explicit "Other" class.

Splits: 30% single-linkage connected components over full-length all-vs-all hits (qcov, tcov >= 0.8), clusters stratified by
majority label, 60/20/20 by clusters, seeds 42-51. HMMER3: one train-only profile per named class; a sequence with no hit
at the validation-tuned E-value is called "Other" (open-set rule) because Other has no profile.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R2 = P7 / "stage3"
SPL = R2 / "data" / "frozen_splits"
WORK = R2 / "data" / "hmmer_hier_work"
IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
EVALUES = [10.0, 1.0, 1e-1, 1e-3, 1e-5, 1e-10]
LEVELS = ["lectin_fold", "lectin_class", "lectin_family"]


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


def components(ids: list[str], tsv: Path) -> dict[str, str]:
    parent = {x: x for x in ids}

    def find(x: str) -> str:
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
            if pid >= 30.0 and float(p[4]) >= 0.8 and float(p[5]) >= 0.8:
                a, b = find(p[0]), find(p[1])
                if a != b:
                    parent[b] = a
    return {x: f"CL_{find(x)}" for x in ids}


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


def main() -> None:
    SPL.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8"))}
    seqs = read_fasta(P7 / "data/processed/lectin_full_dedup.fasta")
    ids = sorted(seqs)
    cl = components(ids, P7 / "data/interim/mmseqs_allvsall_full.tsv")
    members = defaultdict(list)
    for i in ids:
        members[cl[i]].append(i)

    maps: dict[str, dict[str, str]] = {}
    meta = {}
    for lvl in LEVELS:
        top = [k for k, _ in Counter(master[i][lvl] for i in ids).most_common(5)]
        maps[lvl] = {i: (master[i][lvl] if master[i][lvl] in top else f"Other_{lvl.split('_')[1]}") for i in ids}
        meta[lvl] = {"named": top, "counts": dict(Counter(maps[lvl].values()))}
    (R2 / "outputs" / "metrics").mkdir(parents=True, exist_ok=True)
    (R2 / "outputs" / "metrics" / "s3_hierarchy_label_maps.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    out = []
    for lvl in LEVELS:
        y = maps[lvl]
        named = meta[lvl]["named"]
        other = [l for l in set(y.values()) if l.startswith("Other_")][0]
        labels = sorted(set(y.values()))
        by_major: dict[str, list[str]] = defaultdict(list)
        for c, ms in members.items():
            by_major[Counter(y[m] for m in ms).most_common(1)[0][0]].append(c)
        for seed in SEEDS:
            rng = random.Random(seed)
            split_of: dict[str, str] = {}
            for lab in sorted(by_major):
                g = sorted(by_major[lab])
                rng.shuffle(g)
                n = len(g)
                if n >= 3:
                    nv = max(1, round(0.2 * n))
                    nt = max(1, round(0.2 * n))
                    if nv + nt >= n:
                        nv, nt = 1, 1
                    ntr = n - nv - nt
                elif n == 2:
                    ntr, nv, nt = 1, 0, 1
                else:
                    ntr, nv, nt = 1, 0, 0
                for k, c in enumerate(g):
                    split_of[c] = "train" if k < ntr else ("val" if k < ntr + nv else "test")
            rows = [{"id": i, "label": y[i], "cluster_id": cl[i], "split": split_of[cl[i]]} for i in ids]
            with (SPL / f"hier_{lvl}_seed{seed}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "label", "cluster_id", "split"])
                w.writeheader()
                w.writerows(rows)
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"]) for r in rows if r["split"] == "test"]
            if not va:
                va = tr[: min(20, len(tr))]
            sd = WORK / f"{lvl}_s{seed}"
            sd.mkdir(exist_ok=True)
            write_fasta(sd / "eval.fasta", [i for i, _ in va + te], seqs)
            slug = {n_: f"c{k}" for k, n_ in enumerate(named)}
            rel = lambda n: str((sd / n).relative_to(ROOT))
            cmds, files = [], []
            for n_, s_ in slug.items():
                mem = [i for i, l in tr if l == n_]
                if not mem:
                    continue
                write_fasta(sd / f"{s_}.fasta", mem, seqs)
                if len(mem) >= 2:
                    cmds.append(f"mafft --auto --quiet {rel(s_ + '.fasta')} > {rel(s_ + '.aln')} && hmmbuild -n {s_} {rel(s_ + '.hmm')} {rel(s_ + '.aln')} >/dev/null")
                else:
                    cmds.append(f"hmmbuild -n {s_} {rel(s_ + '.hmm')} {rel(s_ + '.fasta')} >/dev/null")
                files.append(rel(s_ + ".hmm"))
            tbl = sd / "hmmer3.tbl"
            if not tbl.exists():
                docker(" && ".join(cmds) + f" && cat {' '.join(files)} > {rel('db.hmm')} && hmmpress -f {rel('db.hmm')} >/dev/null && hmmsearch --tblout {rel('hmmer3.tbl')} {rel('db.hmm')} {rel('eval.fasta')} >/dev/null")
            hits = defaultdict(list)
            for line in tbl.read_text(encoding="utf-8").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                hits[p[0]].append((p[2], float(p[4]), float(p[5])))
            inv = {v: k for k, v in slug.items()}

            def pred(q: str, e: float) -> str:
                c = [h for h in hits.get(q, []) if h[1] <= e and h[0] in inv]
                return inv[max(c, key=lambda h: (h[2], -h[1]))[0]] if c else other

            be, bf = 1e-3, -1.0
            for e in EVALUES:
                f = macro_f1([l for _, l in va], [pred(i, e) for i, _ in va], labels)
                if f > bf:
                    bf, be = f, e
            for i, l in te:
                out.append({"level": lvl, "seed": seed, "id": i, "y_true": l, "y_pred": pred(i, be), "evalue": be})
            print(lvl, seed, "val", round(bf, 3), "E", be, "test", len(te), flush=True)
    (R2 / "data" / "hmmer_hier_preds.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

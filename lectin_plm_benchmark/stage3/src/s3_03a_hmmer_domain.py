"""train-only MAFFT + HMMER3 on the repaired domain splits. Host python (stdlib only); HMMER runs in the phylo image.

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
WORK = R2 / "data" / "hmmer_work"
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


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    seqs = read_fasta(P7 / "data" / "processed" / "lectin_domain_dedup.fasta")
    labels = sorted(SLUGS)
    out = []
    for rule in ("domainJ", "domainP"):
        for seed in SEEDS:
            rows = list(csv.DictReader((SPLITS / f"{rule}_seed{seed}.csv").open(encoding="utf-8")))
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"]) for r in rows if r["split"] == "test"]
            sd = WORK / f"{rule}_s{seed}"
            sd.mkdir(exist_ok=True)
            write_fasta(sd / "eval.fasta", [i for i, _ in va + te], seqs)
            cmds, files = [], []
            for fam, slug in SLUGS.items():
                ids = [i for i, l in tr if l == fam]
                write_fasta(sd / f"{slug}.fasta", ids, seqs)
                rel = lambda n: str((sd / n).relative_to(ROOT))
                if len(ids) >= 2:
                    cmds.append(f"mafft --auto --quiet {rel(slug + '.fasta')} > {rel(slug + '.aln')} && hmmbuild -n {slug} {rel(slug + '.hmm')} {rel(slug + '.aln')} >/dev/null")
                else:
                    cmds.append(f"hmmbuild -n {slug} {rel(slug + '.hmm')} {rel(slug + '.fasta')} >/dev/null")
                files.append(rel(slug + ".hmm"))
            tbl = sd / "hmmer3.tbl"
            if not tbl.exists():
                r = lambda n: str((sd / n).relative_to(ROOT))
                docker(" && ".join(cmds) + f" && cat {' '.join(files)} > {r('db.hmm')} && hmmpress -f {r('db.hmm')} >/dev/null && hmmsearch --tblout {r('hmmer3.tbl')} {r('db.hmm')} {r('eval.fasta')} >/dev/null")
            hits: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
            for line in tbl.read_text(encoding="utf-8").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                hits[p[0]].append((p[2], float(p[4]), float(p[5])))

            def pred(q: str, e: float) -> str:
                c = [h for h in hits.get(q, []) if h[1] <= e and h[0] in SLUG2FAM]
                return SLUG2FAM[max(c, key=lambda h: (h[2], -h[1]))[0]] if c else "__ABSTAIN__"

            best_e, best_f = 1e-3, -1.0
            for e in EVALUES:
                f = macro_f1([y for _, y in va], [pred(i, e) for i, _ in va], labels)
                if f > best_f:
                    best_f, best_e = f, e
            for i, y in te:
                out.append({"rule": rule, "seed": seed, "id": i, "y_true": y, "y_pred": pred(i, best_e), "evalue": best_e})
            print(rule, seed, "val_f1", round(best_f, 3), "evalue", best_e, flush=True)
    (R2 / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    (R2 / "data" / "hmmer_domain_preds.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

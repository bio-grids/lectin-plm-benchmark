"""& Train-only MAFFT+HMMER3, MMseqs2 iterative profile, jackhmmer, Foldseek 3Di, and Pfam reference ceiling."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
PROC_DIR = P7 / "data" / "processed"
INTERIM_DIR = P7 / "data" / "interim"
SPLIT_DIR = PROC_DIR / "frozen_splits"
AFDB_DIR = P7 / "data" / "raw" / "afdb_structures"
OUT_TABLES = P7 / "outputs" / "tables"
CONFIG_DIR = P7 / "configs"

PHYLO_IMAGE = "firesimulations/phylo:1.0-hmmer-r1"
FOLDSEEK_IMAGE = "firesimulations/foldseek:10-avx2-r1"
MDA_IMAGE = "firesimulations/md-analysis:2.11.0-r1"
PFAM_HMM = "prior_curation/hmm_baseline/pfam_profiles.hmm"

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
EVALUES = [1e-1, 1e-3, 1e-5, 1e-10]

FAM_SLUGS = {
    "GNA-like (monocot)": "gna_like",
    "Hevein / chitin-binding": "hevein",
    "Jacalin-related": "jacalin",
    "Legume lectin (L-type)": "legume_l",
}
SLUG_TO_FAM = {v: k for k, v in FAM_SLUGS.items()}

PFAM_ACC_TO_FAM = {
    "PF00139": "Legume lectin (L-type)",
    "PF01453": "GNA-like (monocot)",
    "PF01419": "Jacalin-related",
    "PF00187": "Hevein / chitin-binding",
}


def uid_gid() -> str:
    uid = subprocess.check_output(["id", "-u"]).decode().strip()
    gid = subprocess.check_output(["id", "-g"]).decode().strip()
    return f"{uid}:{gid}"


def docker_run(image: str, shell_cmd: str) -> None:
    subprocess.run(
        ["docker", "run", "--rm", "-u", uid_gid(), "-v", f"{ROOT}:/workspace", "-w", "/workspace", image, "sh", "-c", shell_cmd],
        check=True,
    )


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur = ""
    buf: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                seqs[cur] = "".join(buf)
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        seqs[cur] = "".join(buf)
    return seqs


def write_fasta(path: Path, subset_ids: list[str], seqs: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for sid in subset_ids:
            f.write(f">{sid}\n{seqs[sid]}\n")


def compute_metrics_in_mda(preds_json_rel: str, out_json_rel: str) -> None:
    py = """
import json, csv
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef

rows = json.load(open(%r))
labels = sorted({r['y_true'] for r in rows})
# Group by (regime, model, arm_type, circularity_caveat, seed)
by_key = defaultdict(list)
for r in rows:
    by_key[(r['regime'], r['model'], r['arm_type'], r['circularity_caveat'], r['seed'])].append(r)

per_seed = []
for (regime, model, arm_type, circ, seed), grp in sorted(by_key.items()):
    y_true = [g['y_true'] for g in grp]
    y_pred = [g['y_pred'] for g in grp]
    cov_idx = [i for i, yp in enumerate(y_pred) if yp != '__ABSTAIN__']
    mf1 = float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0))
    wf1 = float(f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    cov = len(cov_idx) / max(1, len(grp))
    cov_f1 = float(f1_score([y_true[i] for i in cov_idx], [y_pred[i] for i in cov_idx], labels=labels, average='macro', zero_division=0)) if cov_idx else 0.0
    per_seed.append({
        'regime': regime, 'model': model, 'arm_type': arm_type, 'circularity_caveat': circ,
        'seed': seed, 'tuned_param': grp[0]['tuned_param'],
        'val_macro_f1': grp[0]['val_macro_f1'],
        'test_macro_f1': round(mf1, 4), 'test_weighted_f1': round(wf1, 4),
        'test_balanced_acc': round(bacc, 4), 'test_mcc': round(mcc, 4),
        'coverage': round(cov, 4), 'covered_macro_f1': round(cov_f1, 4),
    })

grouped = defaultdict(list)
for r in per_seed:
    grouped[(r['regime'], r['model'], r['arm_type'], r['circularity_caveat'])].append(r)

summary = []
for (regime, model, arm_type, circ), grp in sorted(grouped.items()):
    f1s = np.array([g['test_macro_f1'] for g in grp], dtype=float)
    wf1s = np.array([g['test_weighted_f1'] for g in grp], dtype=float)
    baccs = np.array([g['test_balanced_acc'] for g in grp], dtype=float)
    mccs = np.array([g['test_mcc'] for g in grp], dtype=float)
    covs = np.array([g['coverage'] for g in grp], dtype=float)
    summary.append({
        'regime': regime, 'model': model, 'arm_type': arm_type, 'circularity_caveat': circ,
        'n_seeds': len(grp),
        'macro_f1_mean': round(float(f1s.mean()), 4),
        'macro_f1_sd': round(float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0, 4),
        'weighted_f1_mean': round(float(wf1s.mean()), 4),
        'balanced_acc_mean': round(float(baccs.mean()), 4),
        'mcc_mean': round(float(mccs.mean()), 4),
        'coverage_mean': round(float(covs.mean()), 4),
    })
json.dump({'per_seed': per_seed, 'summary': summary}, open(%r, 'w'), indent=2)
""" % (preds_json_rel, out_json_rel)
    helper_py = ROOT / "lectin_plm_benchmark" / "data" / "interim" / "t13_33_work" / "_calc_metrics.py"
    helper_py.write_text(py, encoding="utf-8")
    docker_run(MDA_IMAGE, f"python3 {helper_py.relative_to(ROOT)}")


def macro_f1_pure(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / max(1, len(f1s))


def parse_hmmer_tbl(tbl_path: Path) -> dict[str, list[tuple[str, str, float, float]]]:
    """For jackhmmer: query_seq -> list of (target_seq, target_acc, evalue, bitscore)."""
    hits: dict[str, list[tuple[str, str, float, float]]] = defaultdict(list)
    if not tbl_path.exists():
        return hits
    for line in tbl_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 6:
            continue
        t_name, t_acc, q_name, _, evalue, score = p[0], p[1], p[2], p[3], float(p[4]), float(p[5])
        hits[q_name].append((t_name, t_acc, evalue, score))
    return hits


def parse_hmmsearch_tbl(tbl_path: Path) -> dict[str, list[tuple[str, str, float, float]]]:
    """For hmmsearch: target_seq (p[0]) -> list of (hmm_name (p[2]), hmm_acc (p[3]), evalue, bitscore)."""
    hits: dict[str, list[tuple[str, str, float, float]]] = defaultdict(list)
    if not tbl_path.exists():
        return hits
    for line in tbl_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 6:
            continue
        t_name, q_name, q_acc, evalue, score = p[0], p[2], p[3], float(p[4]), float(p[5])
        hits[t_name].append((q_name, q_acc, evalue, score))
    return hits


def fetch_afdb_structures(master_rows: dict[str, dict[str, str]], eligible_ids: list[str]) -> dict[str, Path]:
    AFDB_DIR.mkdir(parents=True, exist_ok=True)
    avail: dict[str, Path] = {}
    for rid in eligible_ids:
        acc = master_rows[rid]["uniprot_acc"]
        out_cif = AFDB_DIR / f"{rid}.cif"
        if out_cif.exists() and out_cif.stat().st_size > 100:
            avail[rid] = out_cif
            continue
        fetched = False
        for url in (
            f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.cif",
            f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.cif",
            f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v3.cif",
        ):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LablabResearchPaper7/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                if len(data) > 200:
                    out_cif.write_bytes(data)
                    avail[rid] = out_cif
                    fetched = True
                    break
            except Exception:
                continue
        if not fetched and master_rows[rid]["pdb_ids"]:
            pdb = master_rows[rid]["pdb_ids"].split(";")[0].strip()
            if pdb:
                try:
                    req = urllib.request.Request(f"https://files.rcsb.org/download/{pdb}.cif", headers={"User-Agent": "LablabResearchPaper7/1.0"})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = resp.read()
                    if len(data) > 200:
                        out_cif.write_bytes(data)
                        avail[rid] = out_cif
                        fetched = True
                except Exception:
                    pass
        time.sleep(0.03)
    return avail


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    work_dir = INTERIM_DIR / "t13_33_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    full_seqs = read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    dom_seqs = read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")
    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    labels = sorted(FAM_SLUGS.keys())
    all_pred_rows: list[dict[str, object]] = []
    tuned_params: dict[str, dict[str, str]] = defaultdict(dict)

    # 1. Pretrained Pfam HMM reference ceiling (run once per fasta)
    pfam_full_tbl = work_dir / "pfam_full.tbl"
    pfam_dom_tbl = work_dir / "pfam_dom.tbl"
    if not (pfam_full_tbl.exists() and pfam_dom_tbl.exists()):
        docker_run(
            PHYLO_IMAGE,
            f"hmmsearch --tblout lectin_plm_benchmark/data/interim/t13_33_work/pfam_full.tbl {PFAM_HMM} lectin_plm_benchmark/data/processed/lectin_full_dedup.fasta >/dev/null && "
            f"hmmsearch --tblout lectin_plm_benchmark/data/interim/t13_33_work/pfam_dom.tbl {PFAM_HMM} lectin_plm_benchmark/data/processed/lectin_domain_dedup.fasta >/dev/null",
        )
    pfam_full_hits = parse_hmmsearch_tbl(pfam_full_tbl)
    pfam_dom_hits = parse_hmmsearch_tbl(pfam_dom_tbl)

    # 2. Foldseek 3Di structure-kNN (full_30pct)
    elig_full_ids = sorted(rid for rid in full_seqs if master[rid]["lectin_family"] in FAM_SLUGS)
    afdb_map = fetch_afdb_structures(master, elig_full_ids)
    fs_tsv = work_dir / "foldseek_allvsall.tsv"
    if not fs_tsv.exists() and len(afdb_map) >= 50:
        fs_db_dir = work_dir / "fs_cifs"
        fs_db_dir.mkdir(exist_ok=True)
        for rid, p in afdb_map.items():
            target = fs_db_dir / f"{rid}.cif"
            if not target.exists():
                target.write_bytes(p.read_bytes())
        docker_run(
            FOLDSEEK_IMAGE,
            "mkdir -p lectin_plm_benchmark/data/interim/t13_33_work/fs_tmp && "
            "foldseek easy-search lectin_plm_benchmark/data/interim/t13_33_work/fs_cifs "
            "lectin_plm_benchmark/data/interim/t13_33_work/fs_cifs "
            "lectin_plm_benchmark/data/interim/t13_33_work/foldseek_allvsall.tsv "
            "lectin_plm_benchmark/data/interim/t13_33_work/fs_tmp "
            "--threads 4 --format-output query,target,evalue,bits,alntmscore >/dev/null && "
            "rm -rf lectin_plm_benchmark/data/interim/t13_33_work/fs_tmp",
        )

    fs_hits: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    if fs_tsv.exists():
        for line in fs_tsv.read_text(encoding="utf-8").splitlines():
            p = line.split("\t")
            if len(p) < 4:
                continue
            q = p[0].split(".")[0]
            t = p[1].split(".")[0]
            if q != t:
                fs_hits[q].append((t, float(p[2]), float(p[3])))

    # Loop over seeds for HMMER3 (full & domain), MMseqs2 iter3, jackhmmer, Foldseek, and Pfam ceiling
    for seed in SEEDS:
        for regime, seq_db, pfam_hits in (
            ("full_30pct", full_seqs, pfam_full_hits),
            ("domain_30pct", dom_seqs, pfam_dom_hits),
        ):
            with (SPLIT_DIR / f"{regime}_seed{seed}.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"], r["label"]) for r in rows if r["split"] == "test"]
            tr_map = dict(tr)
            va_ids = [x for x, _ in va]
            te_ids = [x for x, _ in te]
            y_va = [y for _, y in va]
            y_te = [y for _, y in te]

            # A. Train-only MAFFT + HMMER3
            sdir = work_dir / f"{regime}_s{seed}"
            sdir.mkdir(exist_ok=True)
            eval_fa = sdir / "eval.fasta"
            write_fasta(eval_fa, va_ids + te_ids, seq_db)

            hmm_cmds: list[str] = []
            hmm_files: list[str] = []
            for fam, slug in FAM_SLUGS.items():
                fam_ids = [sid for sid, lbl in tr if lbl == fam]
                fam_fa = sdir / f"{slug}.fasta"
                write_fasta(fam_fa, fam_ids, seq_db)
                rel_fa = str(fam_fa.relative_to(ROOT))
                rel_aln = str((sdir / f"{slug}.aln").relative_to(ROOT))
                rel_hmm = str((sdir / f"{slug}.hmm").relative_to(ROOT))
                if len(fam_ids) >= 2:
                    hmm_cmds.append(f"mafft --auto --quiet {rel_fa} > {rel_aln} && hmmbuild -n {slug} {rel_hmm} {rel_aln} >/dev/null")
                else:
                    hmm_cmds.append(f"hmmbuild -n {slug} {rel_hmm} {rel_fa} >/dev/null")
                hmm_files.append(rel_hmm)

            rel_db_hmm = str((sdir / "train_profiles.hmm").relative_to(ROOT))
            rel_eval_fa = str(eval_fa.relative_to(ROOT))
            rel_tbl = str((sdir / "hmmer3.tbl").relative_to(ROOT))
            if not (sdir / "hmmer3.tbl").exists():
                docker_run(
                    PHYLO_IMAGE,
                    " && ".join(hmm_cmds)
                    + f" && cat {' '.join(hmm_files)} > {rel_db_hmm} && hmmpress -f {rel_db_hmm} >/dev/null"
                    + f" && hmmsearch --tblout {rel_tbl} {rel_db_hmm} {rel_eval_fa} >/dev/null",
                )
            hmmer_hits = parse_hmmsearch_tbl(sdir / "hmmer3.tbl")

            def eval_evalue_tuned(hit_fn, model_name: str, arm_type: str, circ: bool) -> None:
                best_e = 1e-3
                best_vf1 = -1.0
                for ethr in EVALUES:
                    preds_va = [hit_fn(qid, ethr) for qid in va_ids]
                    vf1 = macro_f1_pure(y_va, preds_va, labels)
                    if vf1 > best_vf1:
                        best_vf1 = vf1
                        best_e = ethr
                preds_te = [hit_fn(qid, best_e) for qid in te_ids]
                tuned_params[f"{regime}:{model_name}"][str(seed)] = f"evalue<={best_e}"
                for qid, yt, yp in zip(te_ids, y_te, preds_te):
                    all_pred_rows.append(
                        {
                            "regime": regime,
                            "model": model_name,
                            "arm_type": arm_type,
                            "circularity_caveat": circ,
                            "seed": seed,
                            "tuned_param": f"evalue<={best_e}",
                            "val_macro_f1": round(best_vf1, 4),
                            "id": qid,
                            "y_true": yt,
                            "y_pred": yp,
                        }
                    )

            def hmmer_pred(qid: str, ethr: float) -> str:
                cand = [h for h in hmmer_hits.get(qid, []) if h[2] <= ethr and h[0] in SLUG_TO_FAM]
                return SLUG_TO_FAM[max(cand, key=lambda h: (h[3], -h[2]))[0]] if cand else "__ABSTAIN__"

            eval_evalue_tuned(hmmer_pred, "HMMER3_train_only", "train_only", False)

            # B. Pretrained Pfam HMM Reference Ceiling
            def pfam_pred(qid: str, ethr: float) -> str:
                cand = []
                for tname, tacc, ev, sc in pfam_hits.get(qid, []):
                    acc_base = tacc.split(".")[0]
                    if ev <= ethr and acc_base in PFAM_ACC_TO_FAM:
                        cand.append((PFAM_ACC_TO_FAM[acc_base], ev, sc))
                return max(cand, key=lambda h: (h[2], -h[1]))[0] if cand else "__ABSTAIN__"

            eval_evalue_tuned(pfam_pred, "Pfam_reference_ceiling", "reference_ceiling", True)

            # C. Extended baselines on full_30pct only (MMseqs2 iter3, jackhmmer, Foldseek 3Di)
            if regime == "full_30pct":
                train_fa = sdir / "train.fasta"
                write_fasta(train_fa, [sid for sid, _ in tr], seq_db)
                rel_tr_fa = str(train_fa.relative_to(ROOT))
                rel_mm_tsv = str((sdir / "mmseqs_iter3.tsv").relative_to(ROOT))
                rel_mm_tmp = str((sdir / "mm_tmp").relative_to(ROOT))
                rel_jack_tbl = str((sdir / "jackhmmer.tbl").relative_to(ROOT))
                if not ((sdir / "mmseqs_iter3.tsv").exists() and (sdir / "jackhmmer.tbl").exists()):
                    docker_run(
                        PHYLO_IMAGE,
                        f"mkdir -p {rel_mm_tmp} && mmseqs easy-search {rel_eval_fa} {rel_tr_fa} {rel_mm_tsv} {rel_mm_tmp} "
                        f"--num-iterations 3 -s 7.5 --threads 4 --format-output query,target,evalue,bits >/dev/null && rm -rf {rel_mm_tmp} && "
                        f"jackhmmer -N 3 --cpu 4 --tblout {rel_jack_tbl} {rel_eval_fa} {rel_tr_fa} >/dev/null",
                    )

                mm_iter_hits: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
                for line in (sdir / "mmseqs_iter3.tsv").read_text(encoding="utf-8").splitlines():
                    p = line.split("\t")
                    if len(p) >= 4:
                        mm_iter_hits[p[0]].append((p[1], float(p[2]), float(p[3])))

                def mm_iter_pred(qid: str, ethr: float) -> str:
                    cand = [h for h in mm_iter_hits.get(qid, []) if h[0] in tr_map and h[1] <= ethr]
                    return tr_map[max(cand, key=lambda h: (h[2], -h[1]))[0]] if cand else "__ABSTAIN__"

                eval_evalue_tuned(mm_iter_pred, "MMseqs2_iter3", "train_only", False)

                # In jackhmmer <query=eval_fa> <db=train_fa>, tblout has target=train_id (col 0), query=eval_id (col 2)
                jack_raw = parse_hmmer_tbl(sdir / "jackhmmer.tbl")

                def jack_pred(qid: str, ethr: float) -> str:
                    cand = [h for h in jack_raw.get(qid, []) if h[0] in tr_map and h[2] <= ethr]
                    return tr_map[max(cand, key=lambda h: (h[3], -h[2]))[0]] if cand else "__ABSTAIN__"

                eval_evalue_tuned(jack_pred, "jackhmmer_train_only", "train_only", False)

                # Foldseek 3Di structure-kNN
                def fs_pred(qid: str, ethr: float) -> str:
                    cand = [h for h in fs_hits.get(qid, []) if h[0] in tr_map and h[1] <= ethr]
                    return tr_map[max(cand, key=lambda h: (h[2], -h[1]))[0]] if cand else "__ABSTAIN__"

                eval_evalue_tuned(fs_pred, "Foldseek_3Di", "train_only_structure", False)

    preds_json = work_dir / "all_preds.json"
    out_json = work_dir / "metrics_out.json"
    preds_json.write_text(json.dumps(all_pred_rows), encoding="utf-8")
    compute_metrics_in_mda(str(preds_json.relative_to(ROOT)), str(out_json.relative_to(ROOT)))

    res = json.loads(out_json.read_text(encoding="utf-8"))
    with (OUT_TABLES / "baselines_t13_33_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["per_seed"][0].keys()))
        w.writeheader()
        w.writerows(res["per_seed"])

    with (OUT_TABLES / "baselines_t13_33_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["summary"][0].keys()))
        w.writeheader()
        w.writerows(res["summary"])

    # Merge with tuned params into configs/baseline_parameters.json
    t12_params: dict[str, dict[str, str]] = defaultdict(dict)
    with (OUT_TABLES / "baselines_t12_per_seed.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t12_params[f"{r['regime']}:{r['model']}"][r["seed"]] = r["tuned_param"]

    baseline_params = {
        "afdb_structural_coverage": {"covered": len(afdb_map), "total_eligible": len(elig_full_ids), "fraction": round(len(afdb_map) / max(1, len(elig_full_ids)), 4)},
        "t12_parameters": dict(t12_params),
        "t13_33_parameters": dict(tuned_params),
    }
    (CONFIG_DIR / "baseline_parameters.json").write_text(json.dumps(baseline_params, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"afdb_coverage": baseline_params["afdb_structural_coverage"], "summary_rows": len(res["summary"])}, indent=2))


if __name__ == "__main__":
    main()

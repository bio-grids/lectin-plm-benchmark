"""addition: where do the full-length errors come from?

Finding that triggered this analysis (paired errors of ESM-2 650M, HMMER3, MMseqs2 1-NN and ProtT5 were nearly identical): all 92 full-length
errors of train-only HMMER3 are 46 sequences, all in ONE 30%-identity cluster of long (523-766 aa) lectin receptor kinases labelled
Legume lectin (L-type) and called GNA-like by every single-pass method. This script quantifies it.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1, R2 = P7 / "stage2" / "outputs", P7 / "stage3" / "outputs"
FAMS = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]


def main() -> None:
    oof: dict[str, dict[tuple[str, str], tuple[str, str, str]]] = defaultdict(dict)
    for r in csv.DictReader((R1 / "tables/s2_oof_predictions.csv").open(encoding="utf-8")):
        if r["regime"] == "full_30pct":
            oof[r["model"]][(r["seed"], r["id"])] = (r["y_true"], r["y_pred"], r["cluster_id"])
    for r in csv.DictReader((R2 / "tables/s3_prott5_oof_predictions.csv").open(encoding="utf-8")):
        if r["regime"] == "full_30pct":
            oof["ProtT5_XL"][(r["seed"], r["id"])] = (r["y_true"], r["y_pred"], r["cluster_id"])
    models = ["esm2_650m_LogReg", "esm2_35m_LogReg", "ProtT5_XL", "HMMER3_train_only", "MMseqs2_1NN", "MMseqs2_iter3", "Foldseek_3Di", "AAC+DPC"]
    keys = set.intersection(*[set(oof[m]) for m in models])
    master = {r["record_id"]: r for r in csv.DictReader((P7 / "data/processed/lectin_master.csv").open(encoding="utf-8"))}

    ref = "HMMER3_train_only"
    err_ids = {k[1] for k in keys if oof[ref][k][0] != oof[ref][k][1]}
    err_clusters = {oof[ref][k][2] for k in keys if k[1] in err_ids}
    lens = [int(master[i]["seq_len"]) for i in err_ids]
    legume_long = [i for i, m in master.items() if m["lectin_family"] == "Legume lectin (L-type)" and int(m["seq_len"]) > 500]
    legume_long_in = [i for i in legume_long if any(k[1] == i for k in keys)]

    rows = []
    for m in models:
        yt = [oof[m][k][0] for k in sorted(keys)]
        yp = [oof[m][k][1] for k in sorted(keys)]
        keep = [k for k in sorted(keys) if oof[m][k][2] not in err_clusters]
        f_all = f1_score(yt, yp, labels=FAMS, average="macro", zero_division=0)
        f_ex = f1_score([oof[m][k][0] for k in keep], [oof[m][k][1] for k in keep], labels=FAMS, average="macro", zero_division=0)
        lk = [k for k in sorted(keys) if oof[m][k][2] in err_clusters]
        acc_lk = float(np.mean([oof[m][k][0] == oof[m][k][1] for k in lk])) if lk else float("nan")
        errs = {k for k in keys if oof[m][k][0] != oof[m][k][1]}
        rows.append({"model": m, "macro_f1_all": round(float(f_all), 4), "macro_f1_excluding_LecRK_cluster": round(float(f_ex), 4),
                     "accuracy_on_LecRK_cluster": round(acc_lk, 4), "n_errors": len(errs),
                     "n_errors_in_LecRK_cluster": sum(1 for k in errs if oof[m][k][2] in err_clusters), "n_pairs_excluded": len(keys) - len(keep)})
    with (R2 / "tables/s3_error_concentration.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sets = {m: {k for k in keys if oof[m][k][0] != oof[m][k][1]} for m in models}
    jac = {f"{a}|{b}": round(len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])), 3) for a, b in combinations(models, 2)}
    pred_on_lk = Counter(oof[ref][k][1] for k in keys if k[1] in err_ids)
    summ = {
        "n_error_sequences": len(err_ids), "n_error_clusters": len(err_clusters), "length_range": [min(lens), max(lens)],
        "organisms": dict(Counter(master[i]["organism"].split()[0] for i in err_ids)),
        "evidence_tier": dict(Counter(master[i]["evidence_tier"] for i in err_ids)),
        "with_pdb_structure": sum(1 for i in err_ids if master[i]["pdb_ids"].strip()),
        "all_long_legume_sequences": len(legume_long), "long_legume_sequences_in_error_set": len(set(legume_long) & err_ids),
        "single_pass_methods_call_them": dict(pred_on_lk),
        "error_set_jaccard_vs_HMMER3": {k.split("|")[1] if k.startswith(ref) else k: v for k, v in jac.items() if ref in k.split("|")},
    }
    (R2 / "metrics/s3_error_concentration_summary.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(r)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

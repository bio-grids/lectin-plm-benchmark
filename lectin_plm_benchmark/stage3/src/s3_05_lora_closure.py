"""LoRA closure. Does domain-level LoRA collapse because of tiny training classes, or does it fail on its own?

Runs the stage 2 LoRA recipe (ESM-2 35M, last 4 layers, r=8) on (a) the stage 1 strict-30% domain splits and (b) the repaired domainJ splits,
5 seeds each, logging per-epoch predicted-class distribution. Records training size, the smallest per-class training count and
whether the run predicts fewer than 3 of the 4 classes on test. Compares with the frozen LogReg on the same split/seed and tests
whether collapse is associated with the smallest class count (Spearman).
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
R2 = P7 / "stage3"
OUT_T = R2 / "outputs" / "tables"
OUT_M = R2 / "outputs" / "metrics"

spec = importlib.util.spec_from_file_location("s2_06", R1 / "src" / "s2_06_lora_repair.py")
r106 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r106)
LABELS, L2I = r106.LABELS, r106.LABEL2IDX


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(r106.MODEL_ID)
    dom = r106._read_fasta(P7 / "data/processed/lectin_domain_dedup.fasta")
    lr = json.loads((R1 / "outputs/metrics/s2_lora_training_logs.json").read_text(encoding="utf-8"))["best_lr_by_regime"]["domain_30pct"]

    frozen = {}
    for r in csv.DictReader((OUT_T / "s3_domain_oof_predictions.csv").open(encoding="utf-8")):
        if r["model"] == "ESM2_35M_LogReg":
            frozen.setdefault((r["rule"], int(r["seed"])), []).append((r["y_true"], r["y_pred"]))
    for r in csv.DictReader((R1 / "outputs/tables/s2_oof_predictions.csv").open(encoding="utf-8")):
        if r["regime"] == "domain_30pct" and r["model"] == "esm2_35m_LogReg":
            frozen.setdefault(("domain_strict30", int(r["seed"])), []).append((r["y_true"], r["y_pred"]))

    rows, logs = [], []
    for rule, path_fmt in (("domain_strict30", P7 / "data/processed/frozen_splits/domain_30pct_seed{s}.csv"), ("domainJ", R2 / "data/frozen_splits/domainJ_seed{s}.csv")):
        for seed in (42, 43, 44, 45, 46):
            sp = list(csv.DictReader(open(str(path_fmt).format(s=seed), encoding="utf-8")))
            tr = [(dom[r["id"]], L2I[r["label"]]) for r in sp if r["split"] == "train"]
            va = [(dom[r["id"]], L2I[r["label"]]) for r in sp if r["split"] == "val"]
            te = [(dom[r["id"]], L2I[r["label"]]) for r in sp if r["split"] == "test"]
            counts = [sum(1 for _, y in tr if y == i) for i in range(len(LABELS))]
            res = r106._train_one(tok, tr, va, te, backbone_lr=lr, head_lr=1e-3, epochs=10, seed=seed, device=device)
            n_pred_classes = len(res["test_pred_dist"])
            fz = frozen.get((rule, seed), [])
            fz_f1 = float(f1_score([a for a, _ in fz], [b for _, b in fz], labels=LABELS, average="macro", zero_division=0)) if fz else float("nan")
            rows.append({"rule": rule, "seed": seed, "n_train": len(tr), "min_class_train_n": min(counts), "train_counts": counts, "n_test": len(te),
                         "lora_test_macro_f1": res["test_macro_f1"], "lora_predicts_classes": n_pred_classes, "lora_collapsed": n_pred_classes < 3,
                         "frozen_logreg_test_macro_f1": round(fz_f1, 4), "lr": lr})
            logs.append({"rule": rule, "seed": seed, "epoch_logs": res["epoch_logs"], "test_pred_dist": res["test_pred_dist"]})
            print(rows[-1], flush=True)

    with (OUT_T / "s3_lora_closure_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for rule in ("domain_strict30", "domainJ"):
        rs = [r for r in rows if r["rule"] == rule]
        x = [r["min_class_train_n"] for r in rs]
        y = [r["lora_test_macro_f1"] for r in rs]
        rho = spearmanr(x, y) if len(set(x)) > 1 else None
        summ[rule] = {"n_seeds": len(rs), "lora_mean_f1": round(float(np.mean(y)), 4), "frozen_mean_f1": round(float(np.nanmean([r["frozen_logreg_test_macro_f1"] for r in rs])), 4),
                      "n_collapsed": sum(r["lora_collapsed"] for r in rs),
                      "spearman_min_class_n_vs_lora_f1": None if rho is None else {"rho": round(float(rho.statistic), 3), "p": round(float(rho.pvalue), 3)}}
    (OUT_M / "s3_lora_closure_summary.json").write_text(json.dumps({"summary": summ, "logs": logs}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

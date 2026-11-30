"""Coverage-matched comparison (abstention-as-error vs selective Macro-F1 & equal-coverage thresholding)."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
OUT_TABLES = R1 / "outputs" / "tables"


def _macro_f1(yt: list[str], yp: list[str], labels: list[str]) -> float:
    return round(float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)), 4)


def main() -> None:
    rows = list(csv.DictReader((OUT_TABLES / "s2_oof_predictions.csv").open("r", encoding="utf-8")))
    labels = sorted({r["y_true"] for r in rows if r["regime"] == "full_30pct"})

    by_rm: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        if r["regime"] in ("full_30pct", "domain_30pct"):
            by_rm[(r["regime"], r["model"])].append(r)

    summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    for (regime, model), grp in sorted(by_rm.items()):
        yt = [g["y_true"] for g in grp]
        yp = [g["y_pred"] for g in grp]
        cov_idx = [i for i, p in enumerate(yp) if p != "__ABSTAIN__"]
        nat_cov = round(len(cov_idx) / max(1, len(grp)), 4)
        f1_err = _macro_f1(yt, yp, labels)
        f1_sel = _macro_f1([yt[i] for i in cov_idx], [yp[i] for i in cov_idx], labels) if cov_idx else 0.0

        summary_rows.append(
            {
                "regime": regime,
                "model": model,
                "comparison_mode": "natural_coverage",
                "coverage": nat_cov,
                "macro_f1_abstention_as_error": f1_err,
                "selective_macro_f1_covered_only": f1_sel,
            }
        )

        # Threshold max_prob for equal-coverage points on probabilistic models
        if model in ("esm2_650m_LogReg", "esm2_35m_LogReg", "AAC+DPC"):
            probs = np.array([float(g["max_prob"]) for g in grp])
            for target_cov in (1.0, 0.90, 0.80, 0.6941, 0.6770):
                if target_cov == 1.0:
                    idx = list(range(len(grp)))
                else:
                    thr = float(np.quantile(probs, 1.0 - target_cov))
                    idx = [i for i, p in enumerate(probs) if p >= thr]
                actual_cov = round(len(idx) / len(grp), 4)
                sel_f1 = _macro_f1([yt[i] for i in idx], [yp[i] for i in idx], labels)
                err_f1 = _macro_f1(yt, [yp[i] if i in set(idx) else "__ABSTAIN__" for i in range(len(grp))], labels)
                summary_rows.append(
                    {
                        "regime": regime,
                        "model": model,
                        "comparison_mode": f"matched_cov_{target_cov:.2f}",
                        "coverage": actual_cov,
                        "macro_f1_abstention_as_error": err_f1,
                        "selective_macro_f1_covered_only": sel_f1,
                    }
                )

            for cov_pt in np.linspace(0.50, 1.00, 11):
                thr = float(np.quantile(probs, 1.0 - cov_pt)) if cov_pt < 1.0 else -1.0
                idx = [i for i, p in enumerate(probs) if p >= thr]
                sel_f1 = _macro_f1([yt[i] for i in idx], [yp[i] for i in idx], labels)
                curve_rows.append(
                    {
                        "regime": regime,
                        "model": model,
                        "target_coverage": round(float(cov_pt), 2),
                        "actual_coverage": round(len(idx) / len(grp), 4),
                        "selective_macro_f1": sel_f1,
                    }
                )

    with (OUT_TABLES / "s2_coverage_matched_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (OUT_TABLES / "s2_risk_coverage_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    print(f"Wrote {len(summary_rows)} coverage-matched rows and {len(curve_rows)} risk-coverage points.")


if __name__ == "__main__":
    main()

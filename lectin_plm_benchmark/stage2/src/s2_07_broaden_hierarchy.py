"""Broaden label space across all 411 plant lectins (Ricin-B + Other lectin) so fold/class/family differ."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
INTERIM_DIR = P7 / "data" / "interim"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


def _connected_components(ids: list[str], tsv_path: Path, min_ident: float = 30.0) -> dict[str, str]:
    parent = {x: x for x in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    id_set = set(ids)
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 6 and p[0] in id_set and p[1] in id_set and float(p[2]) >= min_ident and float(p[4]) >= 0.80 and float(p[5]) >= 0.80:
            union(p[0], p[1])

    return {x: f"CL_{find(x)}" for x in ids}


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    master = {r["record_id"]: r for r in csv.DictReader((PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8"))}
    full_ids = json.loads((EMB_DIR / "full_ids.json").read_text(encoding="utf-8"))
    emb650 = load_file(str(EMB_DIR / "esm2_650m_full_layers.safetensors"))["layer_33"].numpy()
    emb35 = load_file(str(EMB_DIR / "esm2_35m_full_layers.safetensors"))["layer_12"].numpy()
    idx_map = {sid: i for i, sid in enumerate(full_ids)}

    # Build 3 genuinely distinct hierarchy label maps across all 411 sequences
    top_folds = {k for k, _ in Counter(master[s]["lectin_fold"] for s in full_ids).most_common(5)}
    top_classes = {k for k, _ in Counter(master[s]["lectin_class"] for s in full_ids).most_common(5)}
    core_fams = {"GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)", "Ricin-B / R-type"}

    level_maps: dict[str, dict[str, str]] = {"lectin_fold": {}, "lectin_class": {}, "lectin_family": {}}
    for sid in full_ids:
        r = master[sid]
        level_maps["lectin_fold"][sid] = r["lectin_fold"] if r["lectin_fold"] in top_folds else "Other_fold"
        level_maps["lectin_class"][sid] = r["lectin_class"] if r["lectin_class"] in top_classes else "Other_class"
        level_maps["lectin_family"][sid] = r["lectin_family"] if r["lectin_family"] in core_fams else "Other_lectin"

    cl_map = _connected_components(full_ids, INTERIM_DIR / "mmseqs_allvsall_full.tsv", min_ident=30.0)
    cl_to_ids: dict[str, list[str]] = defaultdict(list)
    for sid in full_ids:
        cl_to_ids[cl_map[sid]].append(sid)
    clusters = sorted(cl_to_ids.keys())

    # Load MMseqs2 hits for 1NN
    mm_hits: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for line in (INTERIM_DIR / "mmseqs_allvsall_full.tsv").read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[0] != p[1]:
            mm_hits[p[0]].append((p[1], float(p[3])))

    summary_rows: list[dict[str, Any]] = []
    for level_name, y_map in level_maps.items():
        labels = sorted(set(y_map.values()))
        oof_preds: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

        # Stratified cluster split by majority label so every class appears in train/val/test
        cl_by_maj: dict[str, list[str]] = defaultdict(list)
        for cl in clusters:
            maj = Counter(y_map[s] for s in cl_to_ids[cl]).most_common(1)[0][0]
            cl_by_maj[maj].append(cl)

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            tr_ids, va_ids, te_ids = [], [], []
            for maj_lbl in sorted(cl_by_maj.keys()):
                cls_grp = list(rng.permutation(cl_by_maj[maj_lbl]))
                if len(cls_grp) >= 3:
                    n_tr = max(1, int(0.6 * len(cls_grp)))
                    n_va = max(1, int(0.2 * len(cls_grp)))
                    if n_tr + n_va >= len(cls_grp):
                        n_tr = max(1, len(cls_grp) - 2)
                        n_va = 1
                    tr_cls, va_cls, te_cls = cls_grp[:n_tr], cls_grp[n_tr : n_tr + n_va], cls_grp[n_tr + n_va :]
                elif len(cls_grp) == 2:
                    tr_cls, va_cls, te_cls = [cls_grp[0]], [], [cls_grp[1]]
                else:
                    tr_cls, va_cls, te_cls = cls_grp, [], []
                tr_ids.extend(sid for cl in tr_cls for sid in cl_to_ids[str(cl)])
                va_ids.extend(sid for cl in va_cls for sid in cl_to_ids[str(cl)])
                te_ids.extend(sid for cl in te_cls for sid in cl_to_ids[str(cl)])
            if not va_ids:
                va_ids = tr_ids[: min(20, len(tr_ids))]

            y_tr = [y_map[x] for x in tr_ids]
            y_va = [y_map[x] for x in va_ids]
            y_te = [y_map[x] for x in te_ids]
            tr_label_map = dict(zip(tr_ids, y_tr))

            for mod_name, mat in (("ESM2_650M_LogReg", emb650), ("ESM2_35M_LogReg", emb35)):
                X_tr = mat[[idx_map[x] for x in tr_ids]]
                X_va = mat[[idx_map[x] for x in va_ids]]
                X_te = mat[[idx_map[x] for x in te_ids]]
                sc = StandardScaler().fit(X_tr)
                best_clf, best_vf1 = None, -1.0
                for c in (0.1, 1.0, 10.0):
                    clf = LogisticRegression(C=c, max_iter=1500, class_weight="balanced", random_state=seed)
                    clf.fit(sc.transform(X_tr), y_tr)
                    vf1 = float(f1_score(y_va, clf.predict(sc.transform(X_va)), labels=labels, average="macro", zero_division=0))
                    if vf1 > best_vf1:
                        best_vf1, best_clf = vf1, clf
                preds = best_clf.predict(sc.transform(X_te))
                for sid, yt, yp in zip(te_ids, y_te, preds):
                    oof_preds[mod_name].append((cl_map[sid], yt, str(yp)))

            for sid, yt in zip(te_ids, y_te):
                cand = [h for h in mm_hits.get(sid, []) if h[0] in tr_label_map]
                yp = tr_label_map[max(cand, key=lambda h: h[1])[0]] if cand else "__ABSTAIN__"
                oof_preds["MMseqs2_1NN"].append((cl_map[sid], yt, yp))

        rng_b = np.random.default_rng(42)
        for mod_name, recs in oof_preds.items():
            by_cl: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for cl, yt, yp in recs:
                by_cl[cl].append((yt, yp))
            pt = float(f1_score([r[1] for r in recs], [r[2] for r in recs], labels=labels, average="macro", zero_division=0))
            cls_list = sorted(by_cl.keys())
            boots = []
            for _ in range(2000):
                samp = rng_b.choice(cls_list, size=len(cls_list), replace=True)
                yt_b, yp_b = zip(*[p for cl in samp for p in by_cl[str(cl)]])
                boots.append(float(f1_score(yt_b, yp_b, labels=labels, average="macro", zero_division=0)))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            summary_rows.append(
                {
                    "hierarchy_level": level_name,
                    "n_classes": len(labels),
                    "model": mod_name,
                    "n_oof": len(recs),
                    "macro_f1": round(pt, 4),
                    "ci95_lo": round(float(lo), 4),
                    "ci95_hi": round(float(hi), 4),
                }
            )

    with (OUT_TABLES / "s2_hierarchy_a6_broadened.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    meta = {
        "n_proteins": len(full_ids),
        "n_clusters_30pct": len(clusters),
        "class_counts": {lvl: dict(Counter(ym.values())) for lvl, ym in level_maps.items()},
        "summary": summary_rows,
    }
    (OUT_METRICS / "s2_hierarchy_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

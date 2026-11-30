""", Train probes on validation splits and evaluate locked test."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from safetensors.torch import load_file
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
STUDY_CFG = yaml.safe_load((P7 / "configs" / "study.yaml").read_text(encoding="utf-8"))
LOCKED_HIER = yaml.safe_load((P7 / "configs" / "locked_hierarchy_v1.yaml").read_text(encoding="utf-8"))

PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
SPLIT_DIR = PROC_DIR / "frozen_splits"
INTERIM_DIR = P7 / "data" / "interim"
OUT_TABLES = P7 / "outputs" / "tables"

SEEDS = STUDY_CFG["splits"]["random_seeds"]
ELIGIBLE_FAMILIES = sorted(LOCKED_HIER["eligible_families"])


def load_emb_dict(st_path: Path, ids_path: Path, key: str = "embeddings") -> dict[str, np.ndarray]:
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    mat = load_file(str(st_path))[key].numpy()
    return {sid: mat[i] for i, sid in enumerate(ids)}


def eval_split_probe(
    X_tr: np.ndarray,
    y_tr: list[str],
    X_va: np.ndarray,
    y_va: list[str],
    X_te: np.ndarray,
    y_te: list[str],
    labels: list[str],
    probe_name: str,
    seed: int,
) -> tuple[dict[str, Any], list[str], np.ndarray]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    le = LabelEncoder()
    le.fit(labels)
    y_tr_i = le.transform(y_tr)

    best_param = ""
    best_vf1 = -1.0
    best_model: Any = None

    if probe_name == "LogReg":
        for c in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed)
            clf.fit(X_tr_s, y_tr)
            vf1 = float(f1_score(y_va, clf.predict(X_va_s), labels=labels, average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1, best_param, best_model = vf1, f"C={c}", clf
    elif probe_name == "RBF_SVM":
        for c in (0.1, 1.0, 10.0):
            clf = SVC(C=c, kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
            clf.fit(X_tr_s, y_tr)
            vf1 = float(f1_score(y_va, clf.predict(X_va_s), labels=labels, average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1, best_param, best_model = vf1, f"C={c}", clf
    elif probe_name == "RandomForest":
        for md in (None, 10):
            clf = RandomForestClassifier(n_estimators=200, max_depth=md, class_weight="balanced", random_state=seed, n_jobs=4)
            clf.fit(X_tr_s, y_tr)
            vf1 = float(f1_score(y_va, clf.predict(X_va_s), labels=labels, average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1, best_param, best_model = vf1, f"max_depth={md}", clf
    elif probe_name == "XGBoost":
        for md in (3, 6):
            clf = XGBClassifier(
                n_estimators=150, max_depth=md, learning_rate=0.1, subsample=0.8, random_state=seed, n_jobs=4, eval_metric="mlogloss"
            )
            clf.fit(X_tr_s, y_tr_i)
            p_va = le.inverse_transform(clf.predict(X_va_s))
            vf1 = float(f1_score(y_va, p_va, labels=labels, average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1, best_param, best_model = vf1, f"max_depth={md}", clf
    elif probe_name == "MLP":
        for h in ((128,), (256, 128)):
            clf = MLPClassifier(hidden_layer_sizes=h, max_iter=500, early_stopping=True, random_state=seed)
            clf.fit(X_tr_s, y_tr)
            vf1 = float(f1_score(y_va, clf.predict(X_va_s), labels=labels, average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1, best_param, best_model = vf1, f"hidden={h}", clf
    elif probe_name == "embedding_kNN":
        # Cosine kNN on raw L2-normalized embeddings
        X_tr_n = X_tr / (np.linalg.norm(X_tr, axis=1, keepdims=True) + 1e-12)
        X_va_n = X_va / (np.linalg.norm(X_va, axis=1, keepdims=True) + 1e-12)
        X_te_n = X_te / (np.linalg.norm(X_te, axis=1, keepdims=True) + 1e-12)
        for k in (1, 3, 5):
            if k > len(X_tr_n):
                continue
            clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
            clf.fit(X_tr_n, y_tr)
            vf1 = float(f1_score(y_va, clf.predict(X_va_n), labels=labels, average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1, best_param, best_model = vf1, f"k={k}", clf
        p_te = best_model.predict(X_te_n).tolist()
        probs = best_model.predict_proba(X_te_n)
        return (
            {
                "tuned_param": best_param,
                "val_macro_f1": round(best_vf1, 4),
                "test_macro_f1": round(float(f1_score(y_te, p_te, labels=labels, average="macro", zero_division=0)), 4),
                "test_weighted_f1": round(float(f1_score(y_te, p_te, labels=labels, average="weighted", zero_division=0)), 4),
                "test_balanced_acc": round(float(balanced_accuracy_score(y_te, p_te)), 4),
                "test_mcc": round(float(matthews_corrcoef(y_te, p_te)), 4),
            },
            p_te,
            probs,
        )

    if probe_name == "XGBoost":
        p_te = le.inverse_transform(best_model.predict(X_te_s)).tolist()
        probs = best_model.predict_proba(X_te_s)
    else:
        p_te = best_model.predict(X_te_s).tolist()
        probs = best_model.predict_proba(X_te_s)
        # Reorder probs columns to match `labels`
        cls_order = list(best_model.classes_)
        if cls_order != labels:
            idx_map = [cls_order.index(c) for c in labels]
            probs = probs[:, idx_map]

    return (
        {
            "tuned_param": best_param,
            "val_macro_f1": round(best_vf1, 4),
            "test_macro_f1": round(float(f1_score(y_te, p_te, labels=labels, average="macro", zero_division=0)), 4),
            "test_weighted_f1": round(float(f1_score(y_te, p_te, labels=labels, average="weighted", zero_division=0)), 4),
            "test_balanced_acc": round(float(balanced_accuracy_score(y_te, p_te)), 4),
            "test_mcc": round(float(matthews_corrcoef(y_te, p_te)), 4),
        },
        p_te,
        probs,
    )


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    with (PROC_DIR / "lectin_master.csv").open("r", encoding="utf-8") as f:
        master = {r["record_id"]: r for r in csv.DictReader(f)}

    # Load embeddings
    embs: dict[str, dict[str, np.ndarray]] = {}
    for slug in ("esm2_650m", "esm2_35m"):
        final_l = 33 if slug == "esm2_650m" else 12
        embs[f"{slug}_full"] = load_emb_dict(EMB_DIR / f"{slug}_full_layers.safetensors", EMB_DIR / "full_ids.json", f"layer_{final_l}")
        embs[f"{slug}_domain"] = load_emb_dict(EMB_DIR / f"{slug}_domain.safetensors", EMB_DIR / "domain_ids.json")
        embs[f"{slug}_labelfree"] = load_emb_dict(EMB_DIR / f"{slug}_labelfree.safetensors", EMB_DIR / "labelfree_ids.json")
        embs[f"{slug}_negatives"] = load_emb_dict(EMB_DIR / f"{slug}_negatives.safetensors", EMB_DIR / "negatives_ids.json")
        embs[f"{slug}_task0"] = {**embs[f"{slug}_full"], **embs[f"{slug}_negatives"]}

    if (EMB_DIR / "esm2_150m_full_layers.safetensors").exists():
        embs["esm2_150m_full"] = load_emb_dict(EMB_DIR / "esm2_150m_full_layers.safetensors", EMB_DIR / "full_ids.json", "layer_30")
        embs["esm2_150m_domain"] = load_emb_dict(EMB_DIR / "esm2_150m_domain.safetensors", EMB_DIR / "domain_ids.json")

    per_seed_rows: list[dict[str, Any]] = []
    saved_preds: list[dict[str, Any]] = []

    def run_arm(regime: str, split_prefix: str, emb_map: dict[str, np.ndarray], plm: str, probe: str, labels: list[str], level: str = "lectin_family", id_suffix: str = "") -> None:
        for seed in SEEDS:
            with (SPLIT_DIR / f"{split_prefix}_seed{seed}.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            tr = [(r["id"] + id_suffix, master[r["id"]][level] if level != "lectin_family" else r["label"]) for r in rows if r["split"] == "train"]
            va = [(r["id"] + id_suffix, master[r["id"]][level] if level != "lectin_family" else r["label"]) for r in rows if r["split"] == "val"]
            te = [(r["id"] + id_suffix, master[r["id"]][level] if level != "lectin_family" else r["label"]) for r in rows if r["split"] == "test"]
            if not va or not te:
                continue
            X_tr = np.vstack([emb_map[sid] for sid, _ in tr])
            X_va = np.vstack([emb_map[sid] for sid, _ in va])
            X_te = np.vstack([emb_map[sid] for sid, _ in te])
            y_tr = [y for _, y in tr]
            y_va = [y for _, y in va]
            y_te = [y for _, y in te]

            m, p_te, probs = eval_split_probe(X_tr, y_tr, X_va, y_va, X_te, y_te, labels, probe, seed)
            per_seed_rows.append({"regime": regime, "plm": plm, "probe": probe, "level": level, "seed": seed, **m})

            if probe in ("LogReg", "embedding_kNN") and regime in ("full_30pct", "domain_30pct", "labelfree_30pct", "full_random", "full_50pct", "full_70pct", "full_90pct"):
                for (sid, yt), yp, pr in zip(te, p_te, probs):
                    saved_preds.append(
                        {
                            "regime": regime,
                            "plm": plm,
                            "probe": probe,
                            "seed": seed,
                            "id": sid,
                            "y_true": yt,
                            "y_pred": yp,
                            "probs": [round(float(x), 6) for x in pr],
                        }
                    )

    # 1. Probe panel on ESM-2 650M (full_30pct & domain_30pct)
    for probe in ("LogReg", "RBF_SVM", "RandomForest", "XGBoost", "MLP", "embedding_kNN"):
        run_arm("full_30pct", "full_30pct", embs["esm2_650m_full"], "esm2_650m", probe, ELIGIBLE_FAMILIES)
        run_arm("domain_30pct", "domain_30pct", embs["esm2_650m_domain"], "esm2_650m", probe, ELIGIBLE_FAMILIES)

    # 2. Primary LogReg across regimes & PLMs
    for plm in ("esm2_650m", "esm2_35m"):
        for reg in ("full_50pct", "full_70pct", "full_90pct", "full_random"):
            run_arm(reg, reg, embs[f"{plm}_full"], plm, "LogReg", ELIGIBLE_FAMILIES)
        if plm == "esm2_35m":
            run_arm("full_30pct", "full_30pct", embs["esm2_35m_full"], "esm2_35m", "LogReg", ELIGIBLE_FAMILIES)
            run_arm("domain_30pct", "domain_30pct", embs["esm2_35m_domain"], "esm2_35m", "LogReg", ELIGIBLE_FAMILIES)
        run_arm("labelfree_30pct", "full_30pct", embs[f"{plm}_labelfree"], plm, "LogReg", ELIGIBLE_FAMILIES, id_suffix="_LF")
        run_arm("gate_30pct", "gate_30pct", embs[f"{plm}_task0"], plm, "LogReg", ["0", "1"])

    if "esm2_150m_full" in embs:
        run_arm("full_30pct", "full_30pct", embs["esm2_150m_full"], "esm2_150m", "LogReg", ELIGIBLE_FAMILIES)
        run_arm("domain_30pct", "domain_30pct", embs["esm2_150m_domain"], "esm2_150m", "LogReg", ELIGIBLE_FAMILIES)

    # 3. Hierarchy ablation A6 (fold, class)
    for lvl, key in (("lectin_fold", "eligible_folds"), ("lectin_class", "eligible_classes")):
        run_arm("full_30pct", "full_30pct", embs["esm2_650m_full"], "esm2_650m", "LogReg", sorted(LOCKED_HIER[key]), level=lvl)

    # 4. Layer-wise probing ()
    layer_rows: list[dict[str, Any]] = []
    for slug, layers in (("esm2_650m", [6, 12, 18, 24, 30, 33]), ("esm2_35m", [3, 6, 9, 12])):
        for l in layers:
            emb_l = load_emb_dict(EMB_DIR / f"{slug}_full_layers.safetensors", EMB_DIR / "full_ids.json", f"layer_{l}")
            f1s = []
            for seed in SEEDS:
                with (SPLIT_DIR / f"full_30pct_seed{seed}.csv").open("r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                tr = [(r["id"], r["label"]) for r in rows if r["split"] == "train"]
                va = [(r["id"], r["label"]) for r in rows if r["split"] == "val"]
                te = [(r["id"], r["label"]) for r in rows if r["split"] == "test"]
                m, _, _ = eval_split_probe(
                    np.vstack([emb_l[s] for s, _ in tr]), [y for _, y in tr],
                    np.vstack([emb_l[s] for s, _ in va]), [y for _, y in va],
                    np.vstack([emb_l[s] for s, _ in te]), [y for _, y in te],
                    ELIGIBLE_FAMILIES, "LogReg", seed
                )
                f1s.append(m["test_macro_f1"])
            arr = np.array(f1s, dtype=float)
            layer_rows.append({"plm": slug, "layer": l, "n_seeds": len(arr), "macro_f1_mean": round(float(arr.mean()), 4), "macro_f1_sd": round(float(arr.std(ddof=1)), 4)})

    with (OUT_TABLES / "plm_probes_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in per_seed_rows:
        grouped[(r["regime"], r["plm"], r["probe"], r["level"])].append(r)

    sum_rows: list[dict[str, Any]] = []
    for (reg, plm, probe, lvl), grp in sorted(grouped.items()):
        f1s = np.array([g["test_macro_f1"] for g in grp], dtype=float)
        wf1s = np.array([g["test_weighted_f1"] for g in grp], dtype=float)
        baccs = np.array([g["test_balanced_acc"] for g in grp], dtype=float)
        mccs = np.array([g["test_mcc"] for g in grp], dtype=float)
        sum_rows.append(
            {
                "regime": reg,
                "plm": plm,
                "probe": probe,
                "level": lvl,
                "n_seeds": len(grp),
                "macro_f1_mean": round(float(f1s.mean()), 4),
                "macro_f1_sd": round(float(f1s.std(ddof=1)), 4),
                "weighted_f1_mean": round(float(wf1s.mean()), 4),
                "balanced_acc_mean": round(float(baccs.mean()), 4),
                "mcc_mean": round(float(mccs.mean()), 4),
            }
        )

    with (OUT_TABLES / "plm_probes_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    with (OUT_TABLES / "layerwise_probing_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        w.writeheader()
        w.writerows(layer_rows)

    (INTERIM_DIR / "plm_test_predictions.json").write_text(json.dumps(saved_preds), encoding="utf-8")
    print(json.dumps({"per_seed_rows": len(per_seed_rows), "summary_rows": len(sum_rows), "layer_rows": len(layer_rows)}, indent=2))


if __name__ == "__main__":
    main()

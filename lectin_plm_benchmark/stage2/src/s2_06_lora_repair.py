"""Repair LoRA fine-tuning (LR sweep, class-weighted loss, per-epoch logging, 5 matched seeds)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
P7 = ROOT / "lectin_plm_benchmark"
R1 = P7 / "stage2"
PROC_DIR = P7 / "data" / "processed"
SPLIT_DIR = PROC_DIR / "frozen_splits"
OUT_TABLES = R1 / "outputs" / "tables"
OUT_METRICS = R1 / "outputs" / "metrics"

MODEL_ID = "facebook/esm2_t12_35M_UR50D"
SEEDS = [42, 43, 44, 45, 46]
LABELS = sorted(["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"])
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}


def _read_fasta(path: Path) -> dict[str, str]:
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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.randn(base.in_features, r, device=base.weight.device, dtype=base.weight.dtype) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(r, base.out_features, device=base.weight.device, dtype=base.weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a @ self.lora_b) * self.scale


class SeqDS(Dataset):
    def __init__(self, items: list[tuple[str, int]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.items[idx]


def _train_one(
    tokenizer: Any,
    tr_items: list[tuple[str, int]],
    va_items: list[tuple[str, int]],
    te_items: list[tuple[str, int]],
    backbone_lr: float,
    head_lr: float,
    epochs: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    base_model = AutoModel.from_pretrained(MODEL_ID)
    for p in base_model.parameters():
        p.requires_grad = False
    for layer in base_model.encoder.layer[-4:]:
        layer.attention.self.query = LoRALinear(layer.attention.self.query, r=8, alpha=16.0)
        layer.attention.self.value = LoRALinear(layer.attention.self.value, r=8, alpha=16.0)
    base_model.to(device)

    head = nn.Linear(base_model.config.hidden_size, len(LABELS)).to(device)

    # Class weights to prevent majority-class collapse
    counts = Counter(y for _, y in tr_items)
    total = len(tr_items)
    weights = torch.tensor([total / (len(LABELS) * max(1, counts[i])) for i in range(len(LABELS))], dtype=torch.float32, device=device)
    weights = torch.clamp(weights, max=10.0)
    crit = nn.CrossEntropyLoss(weight=weights)

    lora_params = [p for p in base_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": backbone_lr}, {"params": head.parameters(), "lr": head_lr}],
        weight_decay=0.01,
    )

    def collate(batch: list[tuple[str, int]]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        seqs = [b[0][:512] for b in batch]
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        toks = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=514)
        return toks, ys

    tr_dl = DataLoader(SeqDS(tr_items), batch_size=16, shuffle=True, collate_fn=collate)
    va_dl = DataLoader(SeqDS(va_items), batch_size=32, shuffle=False, collate_fn=collate)
    te_dl = DataLoader(SeqDS(te_items), batch_size=32, shuffle=False, collate_fn=collate)

    def eval_dl(dl: DataLoader) -> tuple[float, float, dict[int, int]]:
        base_model.eval()
        head.eval()
        loss_sum, n_tot = 0.0, 0
        preds, trues = [], []
        with torch.no_grad():
            for toks, ys in dl:
                toks = {k: v.to(device) for k, v in toks.items()}
                ys = ys.to(device)
                out = base_model(**toks).last_hidden_state
                mask = toks["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                logits = head(pooled)
                loss_sum += float(crit(logits, ys).item()) * len(ys)
                n_tot += len(ys)
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
                trues.extend(ys.cpu().tolist())
        f1 = float(f1_score(trues, preds, labels=list(range(len(LABELS))), average="macro", zero_division=0))
        return round(loss_sum / max(1, n_tot), 4), round(f1, 4), dict(Counter(preds))

    best_vf1 = -1.0
    best_state = None
    epoch_logs: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        base_model.train()
        head.train()
        tr_loss, n_tr = 0.0, 0
        for toks, ys in tr_dl:
            toks = {k: v.to(device) for k, v in toks.items()}
            ys = ys.to(device)
            opt.zero_grad()
            out = base_model(**toks).last_hidden_state
            mask = toks["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            logits = head(pooled)
            loss = crit(logits, ys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
            opt.step()
            tr_loss += float(loss.item()) * len(ys)
            n_tr += len(ys)

        va_loss, va_f1, va_dist = eval_dl(va_dl)
        epoch_logs.append({"epoch": ep, "train_loss": round(tr_loss / max(1, n_tr), 4), "val_loss": va_loss, "val_macro_f1": va_f1, "val_pred_dist": va_dist})
        if va_f1 >= best_vf1:
            best_vf1 = va_f1
            best_state = ({k: v.detach().cpu().clone() for k, v in base_model.state_dict().items() if "lora_" in k}, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})

    if best_state is not None:
        sd = base_model.state_dict()
        for k, v in best_state[0].items():
            sd[k].copy_(v.to(device))
        head.load_state_dict({k: v.to(device) for k, v in best_state[1].items()})

    te_loss, te_f1, te_dist = eval_dl(te_dl)
    maj_f1 = round(1.0 / len(LABELS), 4)
    return {
        "val_macro_f1": best_vf1,
        "test_macro_f1": te_f1,
        "test_loss": te_loss,
        "test_pred_dist": te_dist,
        "below_majority_baseline": te_f1 < maj_f1,
        "epoch_logs": epoch_logs,
    }


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    full_seqs = _read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    dom_seqs = _read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")

    # Load unified frozen OOF predictions for matched seeds 42..46
    oof_rows = list(csv.DictReader((OUT_TABLES / "s2_oof_predictions.csv").open("r", encoding="utf-8")))

    # LR sweep on seed 42 for domain_30pct & full_30pct
    sweep_logs: list[dict[str, Any]] = []
    best_lr_by_regime: dict[str, float] = {}
    for regime, seq_db in (("full_30pct", full_seqs), ("domain_30pct", dom_seqs)):
        sp42 = list(csv.DictReader((SPLIT_DIR / f"{regime}_seed42.csv").open("r", encoding="utf-8")))
        tr = [(seq_db[r["id"]], LABEL2IDX[r["label"]]) for r in sp42 if r["split"] == "train"]
        va = [(seq_db[r["id"]], LABEL2IDX[r["label"]]) for r in sp42 if r["split"] == "val"]
        te = [(seq_db[r["id"]], LABEL2IDX[r["label"]]) for r in sp42 if r["split"] == "test"]
        best_lr, best_vf1 = 1e-4, -1.0
        for lr in (5e-5, 1e-4, 2e-4):
            res = _train_one(tokenizer, tr, va, te, backbone_lr=lr, head_lr=1e-3, epochs=8, seed=42, device=device)
            sweep_logs.append({"regime": regime, "lr": lr, **res})
            if res["val_macro_f1"] > best_vf1:
                best_vf1 = res["val_macro_f1"]
                best_lr = lr
        best_lr_by_regime[regime] = best_lr

    per_seed_rows: list[dict[str, Any]] = []
    training_logs: list[dict[str, Any]] = []
    for regime, seq_db in (("full_30pct", full_seqs), ("domain_30pct", dom_seqs)):
        lr = best_lr_by_regime[regime]
        for seed in SEEDS:
            sp = list(csv.DictReader((SPLIT_DIR / f"{regime}_seed{seed}.csv").open("r", encoding="utf-8")))
            tr = [(seq_db[r["id"]], LABEL2IDX[r["label"]]) for r in sp if r["split"] == "train"]
            va = [(seq_db[r["id"]], LABEL2IDX[r["label"]]) for r in sp if r["split"] == "val"]
            te = [(seq_db[r["id"]], LABEL2IDX[r["label"]]) for r in sp if r["split"] == "test"]
            res = _train_one(tokenizer, tr, va, te, backbone_lr=lr, head_lr=1e-3, epochs=10, seed=seed, device=device)
            training_logs.append({"regime": regime, "seed": seed, "lr": lr, **res})
            per_seed_rows.append(
                {
                    "regime": regime,
                    "model": "ESM2_35M_LoRA_Repaired",
                    "seed": seed,
                    "lr": lr,
                    "val_macro_f1": res["val_macro_f1"],
                    "test_macro_f1": res["test_macro_f1"],
                    "below_majority_baseline": res["below_majority_baseline"],
                }
            )
            # Unified frozen LogReg from s2_oof_predictions.csv
            for mod_name in ("esm2_35m_LogReg", "esm2_650m_LogReg"):
                sub = [r for r in oof_rows if r["regime"] == regime and r["model"] == mod_name and int(r["seed"]) == seed]
                f1 = float(f1_score([r["y_true"] for r in sub], [r["y_pred"] for r in sub], labels=LABELS, average="macro", zero_division=0))
                per_seed_rows.append(
                    {
                        "regime": regime,
                        "model": f"Frozen_{mod_name}",
                        "seed": seed,
                        "lr": 0.0,
                        "val_macro_f1": "",
                        "test_macro_f1": round(f1, 4),
                        "below_majority_baseline": f1 < 0.25,
                    }
                )

    with (OUT_TABLES / "s2_lora_repair_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    summary_rows: list[dict[str, Any]] = []
    for regime in ("full_30pct", "domain_30pct"):
        for mod in ("ESM2_35M_LoRA_Repaired", "Frozen_esm2_35m_LogReg", "Frozen_esm2_650m_LogReg"):
            vals = [float(r["test_macro_f1"]) for r in per_seed_rows if r["regime"] == regime and r["model"] == mod]
            n_col = sum(1 for r in per_seed_rows if r["regime"] == regime and r["model"] == mod and r["below_majority_baseline"])
            summary_rows.append(
                {
                    "regime": regime,
                    "model": mod,
                    "n_seeds": len(vals),
                    "macro_f1_mean": round(float(np.mean(vals)), 4),
                    "macro_f1_sd": round(float(np.std(vals, ddof=1)), 4),
                    "n_collapsed_runs": n_col,
                }
            )

    with (OUT_TABLES / "s2_lora_repair_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    (OUT_METRICS / "s2_lora_training_logs.json").write_text(
        json.dumps({"best_lr_by_regime": best_lr_by_regime, "sweep": sweep_logs, "runs": training_logs}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"best_lr_by_regime": best_lr_by_regime, "summary": summary_rows}, indent=2))


if __name__ == "__main__":
    main()

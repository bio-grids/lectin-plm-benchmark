"""Native PyTorch LoRA fine-tuning arm for ESM-2 35M and 650M vs frozen linear probe (3 seeds)."""

from __future__ import annotations

import csv
import gc
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
PROC_DIR = P7 / "data" / "processed"
SPLIT_DIR = PROC_DIR / "frozen_splits"
OUT_TABLES = P7 / "outputs" / "tables"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 43, 44]
FAMILIES = ["GNA-like (monocot)", "Hevein / chitin-binding", "Jacalin-related", "Legume lectin (L-type)"]
FAM_TO_IDX = {f: i for i, f in enumerate(FAMILIES)}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale


class EsmLoRAClassifier(nn.Module):
    def __init__(self, hf_id: str, num_classes: int, r: int = 8, alpha: int = 16) -> None:
        super().__init__()
        self.esm = AutoModel.from_pretrained(hf_id, local_files_only=True)
        for p in self.esm.parameters():
            p.requires_grad = False
        # Inject LoRA into attention query and value projections
        for layer in self.esm.encoder.layer:
            layer.attention.self.query = LoRALinear(layer.attention.self.query, r=r, alpha=alpha)
            layer.attention.self.value = LoRALinear(layer.attention.self.value, r=r, alpha=alpha)
        self.esm.gradient_checkpointing_enable()
        self.head = nn.Linear(self.esm.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pool excluding BOS (pos 0) and padding/EOS
        mask = attention_mask.clone()
        mask[:, 0] = 0
        lengths = attention_mask.sum(dim=1)
        for i in range(mask.size(0)):
            eos_pos = int(lengths[i].item()) - 1
            if eos_pos > 0:
                mask[i, eos_pos] = 0
        mask_f = mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
        pooled = (out.last_hidden_state * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur, buf = "", []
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


def predict_batches(model: nn.Module, tok: Any, seqs: list[str], batch_size: int = 8) -> np.ndarray:
    model.eval()
    preds: list[int] = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            b = tok(seqs[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=True)
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                logits = model(b["input_ids"], b["attention_mask"])
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return np.array(preds)


def train_one_run(hf_id: str, tok: Any, tr: list[tuple[str, int]], va: list[tuple[str, int]], te: list[tuple[str, int]], seed: int) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EsmLoRAClassifier(hf_id, len(FAMILIES)).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)

    # Class weights
    counts = np.bincount([y for _, y in tr], minlength=len(FAMILIES)).astype(np.float32)
    weights = torch.tensor(len(tr) / (len(FAMILIES) * np.maximum(counts, 1.0)), device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    va_seqs = [s for s, _ in va]
    va_y = np.array([y for _, y in va])
    te_seqs = [s for s, _ in te]
    te_y = np.array([y for _, y in te])

    best_vf1 = -1.0
    best_state = None
    patience = 4
    no_imp = 0
    batch_size = 4
    grad_accum = 2

    rng = np.random.default_rng(seed)
    for epoch in range(12):
        model.train()
        order = rng.permutation(len(tr))
        opt.zero_grad()
        for step, start in enumerate(range(0, len(order), batch_size)):
            idx = order[start : start + batch_size]
            b_seqs = [tr[i][0] for i in idx]
            b_y = torch.tensor([tr[i][1] for i in idx], device=DEVICE)
            toks = tok(b_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=True)
            toks = {k: v.to(DEVICE) for k, v in toks.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                logits = model(toks["input_ids"], toks["attention_mask"])
                loss = loss_fn(logits, b_y) / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0 or (start + batch_size) >= len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()

        p_va = predict_batches(model, tok, va_seqs, batch_size=8)
        vf1 = float(f1_score(va_y, p_va, labels=list(range(len(FAMILIES))), average="macro", zero_division=0))
        if vf1 > best_vf1:
            best_vf1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k or "head." in k}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        cur = model.state_dict()
        cur.update({k: v.to(DEVICE) for k, v in best_state.items()})
        model.load_state_dict(cur)

    p_te = predict_batches(model, tok, te_seqs, batch_size=8)
    res = {
        "val_macro_f1": round(best_vf1, 4),
        "test_macro_f1": round(float(f1_score(te_y, p_te, labels=list(range(len(FAMILIES))), average="macro", zero_division=0)), 4),
        "test_weighted_f1": round(float(f1_score(te_y, p_te, labels=list(range(len(FAMILIES))), average="weighted", zero_division=0)), 4),
        "test_balanced_acc": round(float(balanced_accuracy_score(te_y, p_te)), 4),
        "test_mcc": round(float(matthews_corrcoef(te_y, p_te)), 4),
    }
    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    full_seqs = read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    dom_seqs = read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")

    # Load frozen LogReg per-seed results for direct 3-seed comparison
    frozen_lookup: dict[tuple[str, str, int], dict[str, str]] = {}
    with (OUT_TABLES / "plm_probes_per_seed.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["probe"] == "LogReg" and r["level"] == "lectin_family":
                frozen_lookup[(r["regime"], r["plm"], int(r["seed"]))] = r

    rows_out: list[dict[str, Any]] = []
    for plm_slug, hf_id in (("esm2_35m", "facebook/esm2_t12_35M_UR50D"), ("esm2_650m", "facebook/esm2_t33_650M_UR50D")):
        tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
        for regime, seq_db in (("full_30pct", full_seqs), ("domain_30pct", dom_seqs)):
            for seed in SEEDS:
                with (SPLIT_DIR / f"{regime}_seed{seed}.csv").open("r", encoding="utf-8") as f:
                    srows = list(csv.DictReader(f))
                tr = [(seq_db[r["id"]], FAM_TO_IDX[r["label"]]) for r in srows if r["split"] == "train"]
                va = [(seq_db[r["id"]], FAM_TO_IDX[r["label"]]) for r in srows if r["split"] == "val"]
                te = [(seq_db[r["id"]], FAM_TO_IDX[r["label"]]) for r in srows if r["split"] == "test"]
                m = train_one_run(hf_id, tok, tr, va, te, seed)
                rows_out.append({"regime": regime, "plm": plm_slug, "arm": "LoRA_finetuned", "seed": seed, **m})
                fr = frozen_lookup.get((regime, plm_slug, seed))
                if fr:
                    rows_out.append(
                        {
                            "regime": regime,
                            "plm": plm_slug,
                            "arm": "Frozen_LogReg",
                            "seed": seed,
                            "val_macro_f1": float(fr["val_macro_f1"]),
                            "test_macro_f1": float(fr["test_macro_f1"]),
                            "test_weighted_f1": float(fr["test_weighted_f1"]),
                            "test_balanced_acc": float(fr["test_balanced_acc"]),
                            "test_mcc": float(fr["test_mcc"]),
                        }
                    )

    with (OUT_TABLES / "lora_vs_frozen_per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows_out:
        grouped[(r["regime"], r["plm"], r["arm"])].append(r)

    sum_rows = []
    for (reg, plm, arm), grp in sorted(grouped.items()):
        f1s = np.array([g["test_macro_f1"] for g in grp], dtype=float)
        sum_rows.append(
            {
                "regime": reg,
                "plm": plm,
                "arm": arm,
                "n_seeds": len(grp),
                "macro_f1_mean": round(float(f1s.mean()), 4),
                "macro_f1_sd": round(float(f1s.std(ddof=1)), 4),
            }
        )

    with (OUT_TABLES / "lora_vs_frozen_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    print(json.dumps(sum_rows, indent=2))


if __name__ == "__main__":
    main()

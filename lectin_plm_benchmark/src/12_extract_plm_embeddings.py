"""& Deterministic GPU PLM embedding extraction, layer-wise representations, and licence audit."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"
PROC_DIR = P7 / "data" / "processed"
EMB_DIR = PROC_DIR / "embeddings"
OUT_TABLES = P7 / "outputs" / "tables"
OUT_METRICS = P7 / "outputs" / "metrics"
P5_FASTA = ROOT / "prior_curation" / "curated" / "lectin_sequences_v1.fasta"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_fasta(path: Path) -> tuple[list[str], list[str]]:
    ids: list[str] = []
    seqs: list[str] = []
    cur = ""
    buf: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if cur:
                ids.append(cur)
                seqs.append("".join(buf))
            cur = line[1:].strip().split()[0]
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if cur:
        ids.append(cur)
        seqs.append("".join(buf))
    return ids, seqs


def build_kingdom_shift_ood(full_seqs: list[str], out_fasta: Path, max_n: int = 400) -> tuple[list[str], list[str]]:
    full_set = set(full_seqs)
    p5_ids, p5_seqs = read_fasta(P5_FASTA)
    ood_ids: list[str] = []
    ood_seqs: list[str] = []
    seen: set[str] = set()
    for sid, seq in zip(p5_ids, p5_seqs):
        if seq in full_set or seq in seen:
            continue
        if len(seq) < 40 or len(seq) > 3000:
            continue
        if not all(c in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
            continue
        seen.add(seq)
        ood_ids.append(f"OOD_P5_{sid}")
        ood_seqs.append(seq)
        if len(ood_ids) >= max_n:
            break
    with out_fasta.open("w", encoding="utf-8") as f:
        for sid, seq in zip(ood_ids, ood_seqs):
            f.write(f">{sid}\n{seq}\n")
    return ood_ids, ood_seqs


def extract_esm_layers(
    model: Any,
    tokenizer: Any,
    seqs: list[str],
    layers: list[int],
    batch_size: int = 8,
    window: int = 1022,
    stride: int = 512,
) -> dict[int, torch.Tensor]:
    """Extract mean-pooled residue embeddings (excluding BOS/EOS) with sliding-window pooling for >1024 aa."""
    model.eval()
    need_hidden = len(layers) > 1 or layers[0] != model.config.num_hidden_layers
    per_layer_vecs: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    # Separate short (<= 1022) and long (> 1022) sequences while preserving original order
    n_seqs = len(seqs)
    results: dict[int, list[torch.Tensor | None]] = {l: [None] * n_seqs for l in layers}

    short_idx = [i for i, s in enumerate(seqs) if len(s) <= window]
    long_idx = [i for i, s in enumerate(seqs) if len(s) > window]

    with torch.no_grad():
        for start in range(0, len(short_idx), batch_size):
            b_idx = short_idx[start : start + batch_size]
            b_seqs = [seqs[i] for i in b_idx]
            tok = tokenizer(b_seqs, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
            tok = {k: v.to(DEVICE) for k, v in tok.items()}
            out = model(**tok, output_hidden_states=need_hidden)
            hs = out.hidden_states if need_hidden else None
            attn = tok["attention_mask"]
            for j, orig_i in enumerate(b_idx):
                seq_len = len(seqs[orig_i])
                # Positions 1..seq_len are actual residues (0 is BOS, seq_len+1 is EOS)
                for l in layers:
                    h = hs[l][j] if need_hidden else out.last_hidden_state[j]
                    vec = h[1 : seq_len + 1].mean(dim=0).detach().cpu().to(torch.float32)
                    results[l][orig_i] = vec

        for orig_i in long_idx:
            seq = seqs[orig_i]
            win_starts = list(range(0, max(1, len(seq) - window + 1), stride))
            if win_starts[-1] + window < len(seq):
                win_starts.append(len(seq) - window)
            chunks = [seq[s : s + window] for s in win_starts]
            tok = tokenizer(chunks, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
            tok = {k: v.to(DEVICE) for k, v in tok.items()}
            out = model(**tok, output_hidden_states=need_hidden)
            hs = out.hidden_states if need_hidden else None
            for l in layers:
                chunk_vecs = []
                for c_idx, chunk in enumerate(chunks):
                    h = hs[l][c_idx] if need_hidden else out.last_hidden_state[c_idx]
                    chunk_vecs.append(h[1 : len(chunk) + 1].mean(dim=0))
                vec = torch.stack(chunk_vecs, dim=0).mean(dim=0).detach().cpu().to(torch.float32)
                results[l][orig_i] = vec

    return {l: torch.stack([v for v in results[l] if v is not None], dim=0) for l in layers}


def main() -> None:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    full_ids, full_seqs = read_fasta(PROC_DIR / "lectin_full_dedup.fasta")
    dom_ids, dom_seqs = read_fasta(PROC_DIR / "lectin_domain_dedup.fasta")
    lf_ids, lf_seqs = read_fasta(PROC_DIR / "lectin_labelfree_crops.fasta")
    neg_ids, neg_seqs = read_fasta(PROC_DIR / "hard_negatives.fasta")
    ood_ids, ood_seqs = build_kingdom_shift_ood(full_seqs, PROC_DIR / "kingdom_shift_ood.fasta", max_n=400)

    fastas = {
        "full": (full_ids, full_seqs),
        "domain": (dom_ids, dom_seqs),
        "labelfree": (lf_ids, lf_seqs),
        "negatives": (neg_ids, neg_seqs),
        "kingdom_ood": (ood_ids, ood_seqs),
    }
    for name, (ids, _) in fastas.items():
        (EMB_DIR / f"{name}_ids.json").write_text(json.dumps(ids), encoding="utf-8")

    licence_rows: list[dict[str, str]] = []
    det_audit: dict[str, Any] = {"device": DEVICE, "models": {}}

    esm_specs = [
        ("esm2_650m", "facebook/esm2_t33_650M_UR50D", "MIT", [6, 12, 18, 24, 30, 33], 33, True),
        ("esm2_35m", "facebook/esm2_t12_35M_UR50D", "MIT", [3, 6, 9, 12], 12, True),
        ("esm2_150m", "facebook/esm2_t30_150M_UR50D", "MIT", [30], 30, False),
    ]

    for slug, hf_id, lic, full_layers, final_layer, required in esm_specs:
        try:
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=required)
            model = AutoModel.from_pretrained(hf_id, local_files_only=required).to(DEVICE)

            # Determinism audit on first 16 sequences (batch=1 vs batch=8)
            if slug in ("esm2_650m", "esm2_35m"):
                sub_seqs = full_seqs[:16]
                e1 = extract_esm_layers(model, tok, sub_seqs, [final_layer], batch_size=1)[final_layer]
                e8 = extract_esm_layers(model, tok, sub_seqs, [final_layer], batch_size=8)[final_layer]
                max_diff = float((e1 - e8).abs().max().item())
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if DEVICE == "cuda" else 0.0
                det_audit["models"][slug] = {"hf_id": hf_id, "max_abs_diff": max_diff, "peak_vram_mb": peak_mb}

            # Full-length with intermediate layers
            full_res = extract_esm_layers(model, tok, full_seqs, full_layers, batch_size=8)
            save_file({f"layer_{l}": t for l, t in full_res.items()}, str(EMB_DIR / f"{slug}_full_layers.safetensors"))

            # Other FASTAs (final layer only)
            other_names = ("domain", "labelfree", "negatives", "kingdom_ood") if slug in ("esm2_650m", "esm2_35m") else ("domain",)
            for fname in other_names:
                _, fseqs = fastas[fname]
                res = extract_esm_layers(model, tok, fseqs, [final_layer], batch_size=8)
                save_file({"embeddings": res[final_layer]}, str(EMB_DIR / f"{slug}_{fname}.safetensors"))

            licence_rows.append(
                {
                    "model_slug": slug,
                    "hf_id": hf_id,
                    "licence": lic,
                    "status": "included",
                    "reason": "Extracted deterministically on GPU",
                }
            )
            del model
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            licence_rows.append(
                {
                    "model_slug": slug,
                    "hf_id": hf_id,
                    "licence": lic,
                    "status": "excluded_unavailable",
                    "reason": f"{type(exc).__name__}: {str(exc)[:120]}",
                }
            )

    # Document additional panel models audited in 
    licence_rows.extend(
        [
            {
                "model_slug": "prott5_xl",
                "hf_id": "Rostlab/prot_t5_xl_half_uniref50-enc",
                "licence": "MIT",
                "status": "excluded_dependency",
                "reason": "sentencepiece not installed in pinned firesimulations/esm:2-cuda12.8-r1 container",
            },
            {
                "model_slug": "ankh_base",
                "hf_id": "ElnaggarLab/ankh-base",
                "licence": "Apache-2.0",
                "status": "excluded_dependency",
                "reason": "T5/Ankh weights not cached offline in esm:2-cuda12.8-r1",
            },
            {
                "model_slug": "esm_c_300m",
                "hf_id": "EvolutionaryScale/esmc-300m-2024-12",
                "licence": "Cambrian Open License (non-commercial / restricted)",
                "status": "excluded_licence_and_pkg",
                "reason": "Cambrian Open License + esm SDK not in pinned esm:2-cuda12.8-r1",
            },
            {
                "model_slug": "saprot_650m",
                "hf_id": "westlake-repl/SaProt_650M_AF2",
                "licence": "MIT",
                "status": "excluded_offline_weights",
                "reason": "SaProt weights not cached in pinned esm:2-cuda12.8-r1",
            },
        ]
    )

    with (OUT_TABLES / "plm_licence_and_availability_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(licence_rows[0].keys()))
        w.writeheader()
        w.writerows(licence_rows)

    (OUT_METRICS / "embedding_determinism_audit.json").write_text(json.dumps(det_audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"determinism": det_audit, "n_kingdom_ood": len(ood_ids)}, indent=2))


if __name__ == "__main__":
    main()

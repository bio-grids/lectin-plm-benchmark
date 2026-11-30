"""Automated verification suite for this study stage Part 1 (XAI, Failure Modes, P3 External, Legume Screen, Foldseek)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P7 = ROOT / "lectin_plm_benchmark"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_xai_controls_and_pdb_contacts() -> None:
    xai = list(csv.DictReader((P7 / "outputs" / "tables" / "xai_domain_enrichment_controls.csv").open("r", encoding="utf-8")))
    assert len(xai) >= 15
    for r in xai:
        assert math.isfinite(float(r["E_dom_vs_all_occ_650_L33"]))

    contacts = list(csv.DictReader((P7 / "outputs" / "tables" / "xai_pdb_contact_mapping.csv").open("r", encoding="utf-8")))
    assert len(contacts) >= 3
    for r in contacts:
        assert int(r["n_contact_residues_5A"]) > 0
        assert math.isfinite(float(r["auroc_grad_norm"]))


def test_failure_modes_and_atlas_external() -> None:
    fm = list(csv.DictReader((P7 / "outputs" / "tables" / "failure_mode_stratification.csv").open("r", encoding="utf-8")))
    assert len(fm) >= 8
    p3 = json.loads((P7 / "outputs" / "metrics" / "atlas_external_validation_summary.json").read_text(encoding="utf-8"))
    assert p3["atlas_total"] >= 700
    assert p3["dossier_total"] == 15


def test_legume_screen_and_foldseek_no_self_match() -> None:
    leg = list(csv.DictReader((P7 / "outputs" / "tables" / "legume_proteome_screen_results.csv").open("r", encoding="utf-8")))
    assert len(leg) >= 50
    fs = list(csv.DictReader((P7 / "outputs" / "tables" / "structural_validation_foldseek.csv").open("r", encoding="utf-8")))
    assert len(fs) >= 15
    for r in fs:
        if r["foldseek_top_hit_excl_self"] != "NO_HIT":
            assert r["panel_id"] != r["foldseek_top_hit_excl_self"]
            assert r["uniprot_acc"] != r["foldseek_top_hit_excl_self"].split("_")[-1]



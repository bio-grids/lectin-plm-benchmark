"""Ray-traced lectin-carbohydrate binding-site renders (PyMOL), one structure per family chosen by a stated rule:
the structure with the most carbohydrate-contact residues among the this study XAI structures of that family.
Run inside firesimulations/interaction-profiler:3.0.1-r1:  python stage4/src/s4_20_pymol_gallery.py
Contact residues = any heavy atom within 5 A of a sugar heavy atom (same definition as s3_07b_xai_holo.py)."""
import csv, collections, sys
from pathlib import Path
import pymol
from pymol import cmd

P7 = Path(__file__).resolve().parents[2]
HOLO = P7 / "stage3/data/holo_pdbs"
OUT = P7 / "stage4/outputs/figures/publication/_render"
OUT.mkdir(parents=True, exist_ok=True)
SUGAR = "MAN+BMA+AMA+NAG+GAL+GLC+FUC+SIA+NGA+NDG+XYP+XYS+GCU+FUL+RAM+LAT+BGC+A2G+MMA+GLA+NAA+BGP+B6D+GAF+FRU+SUC+LMT+MAL+MTL"
rows = list(csv.DictReader((P7 / "stage3/outputs/tables/s3_xai_holo_contacts.csv").open()))
by = collections.defaultdict(list)
for r in rows:
    by[r["family"]].append(r)
pick = {f: max(v, key=lambda r: int(r["n_contact"])) for f, v in by.items()}
pymol.finish_launching(["pymol", "-cq"])
cmd.set("ray_opaque_background", 0)
for fam, r in pick.items():
    cmd.reinitialize()
    cmd.load(str(HOLO / f"{r['pdb_id']}.cif"), "s")
    cmd.remove("solvent or hydrogens")
    ch = r["chain"]
    cmd.select("prot", f"polymer.protein and chain {ch}")
    seen = set()
    cmd.iterate(f"resn {SUGAR} and (byres (all within 5 of prot))", "seen.add((chain, resi, resn))", space={"seen": seen})
    best, bn = None, -1
    for (c, i, n) in seen:
        sel = f"(chain {c} and resi {i} and resn {n})"
        k = cmd.count_atoms(f"(byres (prot within 5 of {sel})) and name CA")
        if k > bn:
            best, bn = sel, k
    cmd.select("sug", best)
    for _ in range(3):  # extend along glycosidic links to the oligosaccharide
        cmd.select("sug", f"sug or (byres (sug around 1.9 and resn {SUGAR}))")
    cmd.select("site", "byres (prot within 5 of sug)")
    cmd.hide("everything")
    cmd.bg_color("white")
    cmd.show("cartoon", "prot")
    cmd.set("cartoon_fancy_helices", 1); cmd.set("cartoon_flat_sheets", 1); cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.3)
    cmd.set("cartoon_oval_length", 1.4)
    cmd.color("0xb8c4d6", "prot")
    cmd.color("0xf2a65a", "site and name CA")
    cmd.show("sticks", "site and not name C+N+O")
    cmd.show("sticks", "site")
    cmd.color("0xd55e00", "site and elem C")
    cmd.set("stick_radius", 0.15, "site")
    cmd.show("sticks", "sug")
    cmd.color("0x009e73", "sug and elem C")
    cmd.util.cnc("site")
    cmd.util.cnc("sug")
    cmd.set("stick_radius", 0.25, "sug")
    cmd.set("ray_shadow", 0)
    cmd.set("ambient", 0.5)
    cmd.set("spec_reflect", 0.15)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.0)
    cmd.set("ray_trace_color", "0x44556b")
    cmd.set("depth_cue", 0)
    cmd.orient("site or sug")
    cmd.center("site or sug")
    cmd.zoom("site or sug", 7.0)
    name = r["family"].split()[0].replace("/", "").lower()
    cmd.png(str(OUT / f"{name}_{r['pdb_id']}_{ch}.png"), width=1800, height=1500, dpi=300, ray=1)
    print("rendered", fam, r["pdb_id"], ch, r["n_contact"], flush=True)
cmd.quit()

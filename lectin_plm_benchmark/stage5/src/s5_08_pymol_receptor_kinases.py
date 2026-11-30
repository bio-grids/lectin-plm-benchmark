"""Ray-traced renders of two AlphaFold models (Arabidopsis L-type LecRK O81292, G-type LecRK Q9SXB4) coloured by architecture:
lectin region, single transmembrane helix (UniProt), kinase domain (Pfam PF00069/PF07714), linkers. Run in firesimulations/interaction-profiler:3.0.1-r1."""
import csv, sys
from pathlib import Path
import pymol
from pymol import cmd
R4 = Path(__file__).resolve().parents[1]
OUT = R4 / "outputs/figures/publication/_render"; OUT.mkdir(parents=True, exist_ok=True)
meta = {r["id"]: r for r in csv.DictReader((R4.parent / "stage4/outputs/tables/s4_variant_meta.csv").open())}
tm = {r["acc"]: r["tm_regions"] for r in csv.DictReader((R4 / "outputs/tables/s5_tm_annotation.csv").open())}
pymol.finish_launching(["pymol", "-cq"])
for acc in ("O81292", "Q9SXB4"):
    m = meta["PL_" + acc]; ts, te = [int(x) for x in tm[acc].split("-")]
    cmd.reinitialize(); cmd.load(str(R4 / f"data/structures/AF-{acc}.pdb"), "m")
    cmd.hide("everything"); cmd.bg_color("white"); cmd.show("cartoon", "m")
    cmd.set("cartoon_fancy_helices", 1); cmd.set("cartoon_flat_sheets", 1); cmd.set("cartoon_smooth_loops", 1); cmd.set("cartoon_loop_radius", 0.28)
    cmd.color("0xc9ced6", "m")
    cmd.color("0x0072b2", f"resi {m['lectin_start']}-{m['lectin_end']}")
    cmd.color("0xcc79a7", f"resi {ts}-{te}")
    cmd.color("0xd55e00", f"resi {m['kinase_start']}-{m['kinase_end']}")
    cmd.hide("cartoon", "resi 1-%d and not resi %s-%s" % (int(m["lectin_start"]) - 1, m["lectin_start"], m["lectin_end"])) if int(m["lectin_start"]) > 30 else None
    cmd.create("surf", f"m and resi {m['lectin_start']}-{m['lectin_end']}"); cmd.hide("everything", "surf"); cmd.show("surface", "surf"); cmd.color("0x56b4e9", "surf")
    cmd.set("transparency", 0.65, "surf"); cmd.set("surface_quality", 1); cmd.set("transparency_mode", 2); cmd.set("ray_transparency_contrast", 1.5)
    cmd.set("ray_shadow", 0); cmd.set("ambient", 0.5); cmd.set("spec_reflect", 0.2); cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 1); cmd.set("ray_trace_gain", 0.0); cmd.set("ray_trace_color", "0x44556b"); cmd.set("depth_cue", 0); cmd.set("ray_opaque_background", 0)
    cmd.orient("m"); cmd.zoom("m", 1.5)
    cmd.png(str(OUT / f"rk_{acc}.png"), width=1800, height=1800, dpi=300, ray=1); print("rendered", acc, flush=True)
cmd.quit()

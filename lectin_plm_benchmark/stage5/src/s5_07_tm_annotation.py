"""transmembrane / signal-peptide annotation of the 109 kinase-containing benchmark sequences from UniProt features (reviewed records), to close the
'transmembrane regions not annotated' limitation. Records without a UniProt feature are labelled 'no_feature_in_uniprot', not guessed."""
import csv, json, urllib.request
from collections import Counter
from pathlib import Path
R4 = Path(__file__).resolve().parents[1]; P7 = R4.parent
arch = [r for r in csv.DictReader((P7 / "stage4/outputs/tables/s4_architecture_table.csv").open()) if r["set"] == "benchmark" and r["n_kinase_domains"] not in ("0", "")]
lab = json.loads((P7 / "stage4/data/e2/ref_labels.json").read_text())
out = []
for r in arch:
    acc = r["id"].split("_", 1)[1]
    try:
        j = json.loads(urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30).read())
    except Exception as e:
        out.append({"id": r["id"], "acc": acc, "family": lab.get(r["id"], "other"), "length": r["length"], "lectin_pos": "", "kinase_start": r["kinase_start"], "kinase_end": r["kinase_end"], "n_tm": "", "tm_regions": "", "signal_peptide": "", "topology_before_tm": "", "status": f"uniprot_unavailable:{type(e).__name__}"}); continue
    f = j.get("features", [])
    tm = [(x["location"]["start"]["value"], x["location"]["end"]["value"]) for x in f if x["type"] == "Transmembrane"]
    sp = [(x["location"]["start"]["value"], x["location"]["end"]["value"]) for x in f if x["type"] == "Signal"]
    topo = [(x["description"], x["location"]["start"]["value"], x["location"]["end"]["value"]) for x in f if x["type"] == "Topological domain"]
    out.append({"id": r["id"], "acc": acc, "family": lab.get(r["id"], "other"), "length": r["length"], "n_tm": len(tm), "tm_regions": ";".join(f"{a}-{b}" for a, b in tm),
                "signal_peptide": ";".join(f"{a}-{b}" for a, b in sp), "topology_before_tm": ";".join(f"{d}:{a}-{b}" for d, a, b in topo),
                "kinase_start": r["kinase_start"], "kinase_end": r["kinase_end"], "reviewed": j.get("entryType", ""), "status": "ok" if (tm or sp or topo) else "no_feature_in_uniprot"})
keys = sorted({k for o in out for k in o})
with (R4 / "outputs/tables/s5_tm_annotation.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(out)
c = Counter((o["family"], o["status"], o.get("n_tm", "")) for o in out)
for k, v in sorted(c.items(), key=str): print(k, v)

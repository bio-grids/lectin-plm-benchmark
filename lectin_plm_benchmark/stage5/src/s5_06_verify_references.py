"""verify every candidate reference by DOI against doi.org / Crossref CSL-JSON. Writes outputs/tables/s5_references_verified.csv (title, year, venue as returned)."""
import csv, json, subprocess, sys, time
from pathlib import Path
R4 = Path(__file__).resolve().parents[1]
CAND = [l.split("|") for l in """key|doi|topic
PLMSearch|10.1038/s41467-024-46808-5|plm_vs_homology
pLMBLAST|10.1093/bioinformatics/btad579|plm_vs_homology
LectinOracle|10.1002/advs.202103807|lectin_ml
TMVec|10.1038/s41587-023-01917-2|plm_vs_homology
eLife_smallemb|10.7554/eLife.91415|plm_vs_homology
ProtENN|10.1038/s41587-021-01179-w|plm_vs_homology
Littmann|10.1038/s41598-020-80786-0|plm_vs_homology
Heinzinger_contrastive|10.1093/nargab/lqac043|plm_vs_homology
Unsal|10.1038/s42256-022-00457-9|plm_vs_homology
Schmirler|10.1038/s41467-024-51844-2|finetuning
Kapoor|10.1016/j.patter.2023.100804|leakage
Geirhos|10.1038/s42256-020-00257-z|shortcut
DOME|10.1038/s41592-021-01205-4|reporting
CDHIT|10.1093/bioinformatics/btl158|methods
Linclust|10.1038/s41467-018-04964-5|methods
MAFFT|10.1093/molbev/mst010|methods
jackhmmer|10.1186/1471-2105-11-431|methods
AFDB|10.1093/nar/gkab1061|methods
PDB|10.1093/nar/28.1.235|methods
UniRef|10.1093/bioinformatics/btu739|methods
Lannoo|10.3389/fpls.2014.00397|lectin_bio
Peumans1995|10.1104/pp.109.2.347|lectin_bio
WangBouwmeester|10.1371/journal.ppat.1006433|lecrk
BouwmeesterGovers|10.1093/jxb/erp277|lecrk
ShiuBleecker|10.1073/pnas.181141598|lecrk
SinghZimmerli|10.3389/fpls.2013.00124|lecrk
Sun2020|10.3389/fpls.2020.596301|lecrk
Liu2023|10.3389/fpls.2023.1201805|lecrk
Bellande|10.3390/ijms18061164|lecrk
CLEAN|10.1126/science.adf2465|plm_function
Detlefsen|10.1038/s41467-022-29443-w|plm_function
SaProt|10.1101/2023.10.01.560349|plm
Ankh|10.48550/arXiv.2301.06568|plm
LoRA|10.48550/arXiv.2106.09685|methods
Guo|10.48550/arXiv.1706.04599|methods
LeeMaha|10.48550/arXiv.1807.03888|methods
FLIP|10.1101/2021.11.09.467890|benchmark
TAPE|10.48550/arXiv.1906.08230|benchmark
FieldWelsh|10.1111/j.1467-9868.2007.00593.x|stats
Walker|10.1007/s11606-010-1513-8|stats
Wilson|10.1080/01621459.1927.10502953|stats
Bernett|10.1093/bib/bbae076|leakage
DeepTMHMM|10.1101/2022.04.08.487609|methods
Vig|10.48550/arXiv.2006.15222|interpret
DingSteinhardt|10.1101/2024.03.07.584001|plm_bias
VillegasMorcillo|10.1093/bib/bbac142|plm_function
HomologyAssess2025|10.1101/2025.09.17.676781|plm_vs_homology
Pedregosa|10.48550/arXiv.1201.0490|methods
ESM1v|10.1101/2021.07.09.450648|plm
Alley|10.1038/s41592-019-0598-1|plm
BeplerBerger|10.1016/j.cels.2021.05.017|plm
ESM3|10.1126/science.ads0018|plm
UniProt2025|10.1093/nar/gkae1010|methods
BojarLisacek|10.1021/acs.chemrev.2c00110|glyco
DORN1|10.1126/science.343.6168.290|lecrk
VanDamme1998|10.1080/07352689891304276|lectin_bio
SharonLis|10.1093/glycob/cwh122|lectin_bio
Hazes|10.1002/pro.5560050805|lectin_bio
Efron|10.1214/aos/1176344552|stats
Pfam2021|10.1093/nar/gkaa913|methods
VanDamme2021|10.1007/s10719-021-10015-x|lectin_bio
DeConinck|10.1016/j.plantsci.2021.111096|lectin_bio
UniLectin3D|10.1093/nar/gky832|lectin_db
LectomeXplore|10.1093/nar/gkaa1019|lectin_db
UniLectinMethods|10.1007/978-1-0716-0430-4_1|lectin_db
UniProt2023|10.1093/nar/gkac1052|methods
ESM1b|10.1073/pnas.2016239118|plm
ESM2|10.1126/science.ade2574|plm
ProtTrans|10.1109/TPAMI.2021.3095381|plm
HMMER|10.1371/journal.pcbi.1002195|methods
MMseqs2|10.1038/nbt.3988|methods
Foldseek|10.1038/s41587-023-01773-0|methods
InterPro2025|10.1093/nar/gkae1082|methods
AlphaFold|10.1038/s41586-021-03819-2|methods
ProteinGym|10.1101/2023.12.07.570727|benchmark""".splitlines()[1:]]
rows = []
for key, doi, topic in CAND:
    try:
        out = subprocess.run(["curl", "-sL", "-m", "25", "-H", "Accept: application/vnd.citationstyles.csl+json", f"https://doi.org/{doi}"], capture_output=True, text=True).stdout
        j = json.loads(out)
        yr = (j.get("issued", {}).get("date-parts") or [[None]])[0][0]
        au = j.get("author", [])
        first = (au[0].get("family") or au[0].get("literal") or "") if au else ""
        rows.append({"key": key, "doi": doi, "topic": topic, "status": "verified", "first_author": first, "n_authors": len(au), "year": yr, "title": j.get("title", "").replace("\n", " "), "venue": j.get("container-title") or j.get("publisher", "")})
    except Exception as e:
        rows.append({"key": key, "doi": doi, "topic": topic, "status": "FAILED", "first_author": "", "n_authors": "", "year": "", "title": "", "venue": ""})
    time.sleep(0.3)
rows.append({"key": "Holm", "doi": "", "topic": "stats", "status": "manual_no_doi (JSTOR 4615733; not machine-verified)", "first_author": "Holm", "n_authors": 1, "year": 1979, "title": "A simple sequentially rejective multiple test procedure", "venue": "Scandinavian Journal of Statistics 6:65-70"})
(R4 / "outputs/tables").mkdir(parents=True, exist_ok=True)
with (R4 / "outputs/tables/s5_references_verified.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r["status"], r["key"], "|", r["first_author"], r["year"], "|", r["title"][:90], "|", r["venue"])

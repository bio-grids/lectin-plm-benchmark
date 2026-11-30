# Lectin PLM Benchmark

Code for *Homology-aware benchmarking of protein language models for plant lectin classification reveals a receptor-kinase clade-absence effect*.
The repository holds the analysis scripts, tests, configuration, the classifier command-line tool and figure code. Data (sequences, labels, split files, predictions, result tables, models and figure source data) are in the Zenodo archive that accompanies the article; extract the archive into the root of this repository so that the paths below exist.

```
lectin_plm_benchmark/
  src/        stage 1: data collection, curation, splits, baselines, language-model probes, calibration, explainability, external validation
  stage2/     paired cluster bootstrap, coverage-matched comparison, open-set repair, additional models
  stage3/     domain-level splits, hierarchy, LoRA, sensitivity, legume structural check
  stage4/     receptor-kinase architecture, interventions, independent clusters, publication figures
  stage5/     clade ablation, dosage curve, UniProt topology, extended model panel, final figures
  stage6/     cluster-definition check, unique-protein weighting, paired external comparison
  tests/ stage*/tests/   recomputing tests
  configs/    study configuration and label hierarchy
  release/    model card, example inputs and notebook of the classifier
figure_style/   shared figure style
docs/           reproduction guide and container manifest
prior_curation/  atlas sequences and Pfam profiles curated before this study (Zenodo archive)
```

## Quick start

See [docs/reproduction_guide.md](docs/reproduction_guide.md). Analyses run in version-pinned container images (tags, registry digests and DOIs in [docs/container_manifest.csv](docs/container_manifest.csv)); for example

```bash
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/workspace" -w /workspace \
  firesimulations/md-analysis:2.11.0-r1 python -m pytest -q lectin_plm_benchmark/stage5/tests
```

## Data archive

Supporting data (Zenodo): https://doi.org/10.5281/zenodo.24691483

Archived code release v1.0.0 (Zenodo): https://doi.org/10.5281/zenodo.24691512

## Licence

MIT (see LICENSE). The data are released separately under CC BY 4.0. Public inputs (UniProt, PDB, UniLectin3D, AlphaFold DB, Pfam) remain under their own terms.

## Citation

See CITATION.cff and the article.

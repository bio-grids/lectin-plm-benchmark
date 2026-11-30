# Reproduction guide

1. Clone this repository and extract the Zenodo archive into its root. The archive restores `lectin_plm_benchmark/data`, `lectin_plm_benchmark/outputs`, `lectin_plm_benchmark/stage*/outputs`, `lectin_plm_benchmark/models` and `prior_curation/`.
2. Verify the archive: `sha256sum -c SHA256SUMS.txt`.
3. Run the scripts of each stage in numerical order inside the container images listed in `container_manifest.csv`. The language-model scripts need an NVIDIA GPU with 12 GB memory and the model weights from Hugging Face (`facebook/esm2_*`, `Rostlab/prot_bert`, `Rostlab/prot_t5_xl_half_uniref50-enc`, `ElnaggarLab/ankh-base`).
4. Stage 1 data-collection scripts (`src/02_*` and `src/12_*`) read cached downloads and files of the earlier curation; the curated data they produced are in the archive, so stages 2 to 5 can be run without repeating collection.
5. Tests: `python -m pytest -q lectin_plm_benchmark/stage5/tests` (and the other `tests` folders) inside the md-analysis image.

## What was checked from a clean copy

The repository and the archive were extracted into an empty folder and checked inside the md-analysis image:

- the archive checksums match `SHA256SUMS.txt`, and the extracted files do not overwrite any repository file;
- `python -m pytest -q` runs 42 tests and all pass (they recompute splits, statistics and counts from the archived files);
- `lectin_plm_benchmark/stage2/src/s2_03_cluster_bootstrap_stats.py` (about 2.5 minutes on a CPU) regenerates the `lectin_plm_benchmark/stage2/outputs` tables and metrics with the same content as the archive, and the scripts in `lectin_plm_benchmark/stage6/src` that need no GPU (`s6_01`, `s6_02`) regenerate the `lectin_plm_benchmark/stage6/outputs` tables with the same content.

Not part of this check: the scripts that need a GPU or the model weights (embeddings, probes, LoRA and the receptor-kinase ablation), the figure scripts that read embeddings (the embeddings of the unreviewed receptor-kinase sequences are not archived), and the data-collection scripts. CSV files in the archive use line feeds; regenerated CSV files may use carriage returns and line feeds and then differ in bytes but not in content.


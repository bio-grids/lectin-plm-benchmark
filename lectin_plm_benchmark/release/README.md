# Plant lectin classifier: release package

```bash
docker run --rm --gpus all -v "$PWD":/workspace -w /workspace \
  firesimulations/esm:2-cuda12.8-r1 \
  python3 lectin_plm_benchmark/src/lectin_plm_cli.py --fasta input_proteins.fasta --out predictions.csv --abstain-threshold 0.70
```

Contents: `../src/lectin_plm_cli.py` (inference tool), `../models/` (frozen pipelines), `model_card.md`, `sample_query.fasta`, `sample_predictions.csv` and `worked_example.ipynb`.

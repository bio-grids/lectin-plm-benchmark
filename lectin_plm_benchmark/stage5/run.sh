#!/usr/bin/env bash
# Run a stage5 script inside the pinned ESM container (GPU on). Usage: run_r4.sh <path under lectin_plm_benchmark/stage5/src> [args]
cd /home/dhn/projects/md/Lablab_research
docker run --rm -u $(id -u):$(id -g) --gpus all -e HOME=/tmp -e PYTHONPATH=/work/lectin_plm_benchmark/stage3/pylib:/work/lectin_plm_benchmark/src -v "$PWD":/work -w /work --entrypoint python firesimulations/esm:2-cuda12.8-r1 "$@"

#!/usr/bin/env bash
# Run a python script inside the pinned ESM container with the repo mounted (GPU on).
cd /home/dhn/projects/md/Lablab_research
docker run --rm -u $(id -u):$(id -g) --gpus all -e PYTHONPATH=/work/lectin_plm_benchmark/stage3/pylib:/work/lectin_plm_benchmark/src -v "$PWD":/work -w /work --entrypoint python firesimulations/esm:2-cuda12.8-r1 "$@"

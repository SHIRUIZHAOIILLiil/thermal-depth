#!/bin/bash
# Official-subset numbers for ablation rows 1-4, from results already on disk.
# Read-only, CPU, a few minutes on the login node:  bash slurm/ablation_rows.sh
F=/mnt/scratch/dwdh0363/from_sc23sz
export IRIS_MS2_ROOT="${IRIS_MS2_ROOT:-$F/data/ms2}"
export IRIS_MANIFEST_DIR="${IRIS_MANIFEST_DIR:-$F/manifests/sequence_level_internvl3_8b}"
source "${IRIS_REPO:-$HOME/Iris}/slurm/common.sh"
cd "$IRIS_REPO"
python -u tools/ablation_rows.py --ms2-root "$IRIS_MS2_ROOT" \
    --eval-root "$IRIS_RUNS/eval" "$F/runs/eval" /mnt/scratch/sc23sz/runs/eval \
    --stage-base "$IRIS_RUNS/outputs/lotus_line_v2"

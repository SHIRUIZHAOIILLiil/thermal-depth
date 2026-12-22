#!/bin/bash
#SBATCH --job-name=capshow_final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Caption-showcase panels from the final model's two arms (tools/final_caption_showcase.py).
# Same frame rule as slurm/caption_showcase.sbatch; output bundle for tools/render_caption_figure.py.
#   sbatch ~/Iris/slurm/final_caption_showcase.sbatch     (or slurm/submit_final_showcase.sh, which mails)
set -euo pipefail
F="${SCRATCH:?}/from_sc23sz"
export IRIS_MS2_ROOT="${IRIS_MS2_ROOT:-$F/data/ms2}"
export IRIS_MANIFEST_DIR="${IRIS_MANIFEST_DIR:-$F/manifests/sequence_level_internvl3_8b}"
source "${IRIS_REPO:-$HOME/Iris}/slurm/common.sh"
cd "$IRIS_REPO"
git log --oneline -1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
OUT="${OUT:-$IRIS_RUNS/analysis/caption_showcase_final}"
mkdir -p "$OUT"
status=0
python -u tools/final_caption_showcase.py --runs-base "$IRIS_RUNS/outputs/lotus_line_v2" \
    --data-root "$IRIS_MS2_ROOT" --manifests "$IRIS_MANIFEST_DIR" --out "$OUT" || status=$?
cd "$OUT/.."
B="$(basename "$OUT")"
tar czf "$B.tar.gz" "$B/inputs" "$B/frames.jsonl" "$B"/rank_*.txt "$B/selfcheck.txt" \
    "$B/cap/raw_predictions" "$B/nocap/raw_predictions"
echo "[showcase] bundle $(pwd)/$B.tar.gz ($(du -h "$B.tar.gz" | cut -f1)), exit $status"
echo "[showcase] send it: bash ~/Iris/slurm/push_bundle.sh $(pwd)/$B.tar.gz"
exit $status

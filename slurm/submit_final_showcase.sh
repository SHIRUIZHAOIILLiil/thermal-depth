#!/bin/bash
# Submit the final-model caption showcase plus one result mail.
#   MAIL_TO=<address> bash slurm/submit_final_showcase.sh
set -euo pipefail
cd "${IRIS_REPO:-$HOME/Iris}"
MAIL_TO="${MAIL_TO:?set MAIL_TO}"
job=$(sbatch --parsable slurm/final_caption_showcase.sbatch)
sbatch --dependency=afterany:$job -J mail_$job -t 00:10:00 --mem=1G -c 1 -o /dev/null \
    --wrap="bash $PWD/slurm/mail_summary.sh $MAIL_TO 'iris final showcase' $job" >/dev/null
echo "showcase -> $job (mail after it ends)"

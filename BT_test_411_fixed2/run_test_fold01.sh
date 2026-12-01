#!/bin/bash
#OAR -n BT411-fixed2-test-f01
#OAR -l /nodes=1/gpu=1,walltime=24:00:00
#OAR --stdout BT411-fixed2-test-f01-%jobid%.out
#OAR --stderr BT411-fixed2-test-f01-%jobid%.err
#OAR --project pr-qiepb
set -euo pipefail
BUNDLE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BT_REPO=/bettik/PROJECTS/pr-qiepb/lampertl/BT_ordination_eDNA
FOLD=1
VIEWS=test-411-fold01-fixed2
source "$BUNDLE/job_logging.sh"
source /applis/environments/conda.sh
conda activate zioboia
export PYTHONPATH="$BT_REPO${PYTHONPATH:+:$PYTHONPATH}"
export BT_SHUFFLE_SCRATCH=/var/tmp
export WANDB_MODE=disabled
python -u "$BUNDLE/export_test.py" \
    --fold "$FOLD" \
    --runs-root "$BT_REPO/runs_bt_final_411_fixed2" \
    --samples-dir /bettik/PROJECTS/pr-qiepb/lampertl/all \
    --output-root "$BT_REPO/test_embeddings_411_fixed2" \
    --scratch-dir /var/tmp

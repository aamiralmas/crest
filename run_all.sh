#!/usr/bin/env bash
# Regenerate every result file and RESULTS.md (about 2 h on 2 cores).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results
python3 crest_v2_experiments.py | tee results/run_log_main.txt
python3 crest_r2_experiments.py | tee results/r2_log.txt
python3 prop6_numerics.py      | tee results/prop6_log.txt
python3 summarize_results.py > RESULTS.md
echo "Done. See RESULTS.md"

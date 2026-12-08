# Everything for Solar, most important first. A step that fails does not stop
# the steps after it; rerunning this file skips finished training and caches.
#
#   bash run_rem.sh 2>&1 | tee -a rem_results/run_rem.log

mkdir -p rem_results

# 0. The code must pass its own tests on this machine before anything is run.
for t in tests/test_*.py; do
    python $t || { echo "TESTS FAILED: $t"; exit 1; }
done

# 1. Stage 1: validation-only diagnostics (also trains and caches all horizons).
bash scripts/REM/solar_diagnose.sh

# 2. Main results: select on validation, report on test.
bash scripts/REM/solar.sh

# 3. Ablations.
bash scripts/REM/solar_ablation.sh

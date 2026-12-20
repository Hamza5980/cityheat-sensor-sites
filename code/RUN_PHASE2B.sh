#!/bin/bash
# Phase 2b runs (settings v13 addendum 4). Run from the 'City Heat' folder:  bash code/RUN_PHASE2B.sh
set -e
CITIES="Amsterdam Basel Bern Biel Birmingham Freiburg NoviSad Turku Zurich"
python3 code/38_logger_realism.py floor
for c in $CITIES; do python3 code/39_leave_district_out.py $c; done
for c in $CITIES; do python3 code/40_campaign_size.py $c; done
for c in $CITIES; do python3 code/41_explanation.py $c; done
for c in $CITIES; do python3 code/42_coverage.py $c; done
for c in $CITIES; do python3 code/38_logger_realism.py $c; done
echo "PHASE 2B ALL DONE"

#!/bin/bash
# Phase 3 runs: the frozen European protocol on Madison and the Twin Cities (settings v13 addendum 5).
# Run from the 'City Heat' folder:  bash code/RUN_PHASE3.sh
set -e
python3 code/34_patterns.py Madison TwinCities
for c in Madison TwinCities; do python3 code/36_free_map_designs.py $c; done
for c in Madison TwinCities; do python3 code/39_leave_district_out.py $c; done
for c in Madison TwinCities; do python3 code/40_campaign_size.py $c; done
for c in Madison TwinCities; do python3 code/41_explanation.py $c; done
for c in Madison TwinCities; do python3 code/42_coverage.py $c; done
for c in Madison TwinCities; do python3 code/38_logger_realism.py $c; done
echo "PHASE 3 ALL DONE"

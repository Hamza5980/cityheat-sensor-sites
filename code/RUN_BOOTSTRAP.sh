#!/bin/bash
# Day-block bootstrap intervals for P1-P4 in all eleven cities. Run from the 'City Heat' folder:  bash code/RUN_BOOTSTRAP.sh
set -e
for c in Amsterdam Basel Bern Biel Birmingham Freiburg NoviSad Turku Zurich Madison TwinCities; do python3 code/45_bootstrap_primary.py $c; done
echo "BOOTSTRAP ALL DONE"

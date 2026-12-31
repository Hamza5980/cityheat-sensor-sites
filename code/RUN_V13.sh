#!/bin/bash
# Reproduces every result of the Building and Environment manuscript (settings v13 and addenda 1-9).
# Run from the repository root AFTER the earlier-stage steps 1-4 of README.md (FAIRUrbTemp hourly build, map
# features, results/multicity_v11 and results/multicity_v12_ridge), and after placing the raw data as README.md says.
# Steps marked (network) need internet access; (login) needs a free NASA Earthdata account typed in at the prompt.
# Each step reads only the outputs of earlier steps. Greedy selections are cached in results/v13/_greedy_cache
# (deterministic; the cache only saves time and can be deleted).
set -e
EU="Amsterdam Basel Bern Biel Birmingham Freiburg NoviSad Turku Zurich"; US="Madison TwinCities"; ALL="$EU $US"
export CITYHEAT_CACHE=results/v13/_greedy_cache

echo "== A. External networks: hourly series and G3 audits"
python3 code/26_build_madison_hourly.py 2012 2013 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025
python3 code/26_build_madison_hourly.py combine
python3 code/28_build_twincities_hourly.py
python3 code/27_audit_external.py Madison; python3 code/27_audit_external.py TwinCities
python3 code/29_external_areas.py

echo "== B. Free maps"
python3 code/21_download_landsat.py                       # (network) Planetary Computer
python3 code/22_download_appeears.py                      # (network, login) MODIS and ECOSTRESS through AppEEARS; resumable
python3 code/24_download_weather.py                       # (network) ERA5 through Open-Meteo
bash code/download_maps_us.sh                             # (network) map layers for the US cities
python3 code/30_map_features_external.py Madison TwinCities
python3 code/31_ecostress_g1.py Amsterdam Basel Bern Biel Birmingham Freiburg NoviSad Zurich Madison TwinCities
python3 code/32_free_map_composites.py modis
python3 code/32_free_map_composites.py ecostress Amsterdam Basel Bern Biel Birmingham Freiburg NoviSad Zurich Madison TwinCities
python3 code/33_free_map_station_values.py
python3 code/23_download_urbclim.py || echo "UrbClim unavailable (EEA service); gate G2 not applied, as in the manuscript"

echo "== C. Patterns, designs and primary statistics (addenda 1-3)"
python3 code/34_patterns.py $ALL
python3 code/35_map_agreement.py
for c in $ALL; do python3 code/36_free_map_designs.py $c; done
python3 code/37_stats_designs.py

echo "== D. Supporting experiments (addendum 4) and external test (addendum 5)"
bash code/RUN_PHASE2B.sh
bash code/RUN_PHASE3.sh
python3 code/43_stats_phase2b.py
python3 code/44_external_summary.py
bash code/RUN_BOOTSTRAP.sh
python3 code/48_source_sensitivity.py

echo "== E. Nested source selection (addendum 7) and its adoption as the primary result"
for V in $EU; do python3 code/52_nested_selection.py check $V; done     # reproduces the single-level errors (< 1e-12 K)
for V in $EU; do python3 code/52_nested_selection.py pairs $V; done
python3 code/52_nested_selection.py summary
for c in $EU; do python3 code/45_bootstrap_primary.py $c nested; done
python3 code/52b_adopt_nested.py
for c in $ALL; do python3 code/46_sensors_saved.py $c; done
python3 code/46_sensors_saved.py summary

echo "== F. Exploratory diagnostics and checks (addendum 7)"
for c in $ALL; do python3 code/53_audit_analyses.py $c; done
python3 code/53_audit_analyses.py summary

echo "== G. Retrospective checks (addendum 8)"
for c in $ALL; do python3 code/54_leakage_tests.py $c; done
python3 code/54_leakage_tests.py coldstart
python3 code/54_leakage_tests.py summary                  # every method must show all_passed = True
for c in $ALL; do for k in 2 4 8 16; do python3 code/55_qr_modal.py $c $k; done; done
python3 code/55_qr_modal.py summary
python3 code/56a_ecostress_prior.py
python3 code/56_historical.py table
for c in $ALL; do python3 code/56_historical.py city $c; done
python3 code/56_historical.py summary
for c in $ALL; do python3 code/57_equal_budget.py $c; done
python3 code/57_equal_budget.py summary
for c in Amsterdam Basel Bern Freiburg Turku Zurich Madison TwinCities; do python3 code/58_durability.py $c; done
python3 code/58_durability.py Madison 1 2 3 4 5 6 fixed
python3 code/58_durability.py summary

echo "== G2. Final sensitivity checks (addendum 9)"
for v in wide wide_rank_k_minus_1; do for c in $ALL; do for k in 2 4 8 16; do python3 code/60_qr_modal_sensitivity.py $c $k $v; done; done; done
python3 code/60_qr_modal_sensitivity.py summary
for c in $ALL; do python3 code/61_leakage_extended.py target $c; done
for c in $EU; do python3 code/61_leakage_extended.py cold $c; done
python3 code/61_leakage_extended.py summary               # every proper method must pass and every leaky variant must fail
python3 code/62_durability_variability.py                 # must run before 59 (Table S18 reads its output)

echo "== G3a. Analyses of addendum 10 (climate-zone strata, calibrated benchmark, without Zurich and Turku, diagnostics)"
for c in $ALL; do python3 code/68_addendum10.py E1 $c; python3 code/68_addendum10.py E2 $c; done
python3 code/68_addendum10.py E3                          # also checks that the nine-city counts reproduce stats/P1_P2.csv
python3 code/68_addendum10.py E4
python3 code/68_addendum10.py summary
python3 code/70_addendum11.py                            # addendum 11: post hoc record of two summaries of the addendum 10 outputs

echo "== H. Figures, tables, numbers"
python3 code/47_figures_v13.py
python3 code/49_numbers_sheet.py
python3 code/50_supplement_tables.py
python3 code/59_supplement_addendum8.py
python3 code/63_supplement_addendum9.py
python3 code/66_fig6_city_subsets.py                      # Fig. 6 with every line over the same cities (replaces the Fig. 6 of 47)
python3 code/67_tabS7_city_subsets.py                     # Table S7 split the same way (replaces the S7 of 50)
python3 code/69_supplement_addendum10.py                  # Tables S21 to S25
python3 code/51_number_check.py                           # must end with '0 mismatches'
echo "ALL DONE"

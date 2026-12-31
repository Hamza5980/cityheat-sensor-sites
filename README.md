# Evaluating urban air-temperature sensor siting: code, settings and reproduction guide

This package reproduces every number, table and figure of the manuscript

> **A leakage-tested protocol for evaluating urban air-temperature sensor siting, applied in eleven cities**<br>
> Hamza Chaudhary, Mohsin Ghaffar Ghouri and Ali Abdullah. Manuscript under review.

It is prepared for an independent reproduction: start from the raw public data, run the scripts in order, and
compare your outputs with the reference tables in `expected/`. No temperature data and no station coordinates are
included (see `DATA_ACCESS.md` for why and how to obtain them).

## Changes in version 1.0.2 (31 December 2026)

New analyses of settings addendum 10, written before they were run; nothing earlier changed.

- `config/settings_v13_addendum10_2026-12-31.json` (written 31 Dec 2026, 15:45 UTC): climate-zone strata (the earlier-stage rule, rerun
  unchanged within the v13 designs), a full-network benchmark calibrated with the 7-night campaign, the primary contrasts without
  Zurich and Turku, and diagnostics of Zurich's two sensor types and of ERA5 night weather.
- `code/68_addendum10.py` runs them (`RUN_V13.sh`, step G3a), `code/69_supplement_addendum10.py` writes Supplementary Tables S21-S25,
  and `code/51_number_check.py` follows the revised manuscript. Reference outputs are in `expected/addendum10/`
  (city, design or sensor-type level; the chosen station identifiers and the Zurich pair table stay out).
- `config/settings_v13_addendum11_2026-12-31.json` (16:26 UTC) is a post hoc record, not a prior specification: two summaries of the
  addendum 10 outputs first computed in an outside pre-submission check (climate-zone strata against campaign sites under the same calibration;
  the wind correlations leaving out one city at a time). `code/70_addendum11.py` writes them to `results/v13/addendum11/`
  (reference copies in `expected/addendum11/`); Supplementary Table S26 and the 10% and 30% tolerances of Table S23 are added.
  `code/51_number_check.py` now has 221 checks.
- The manuscript title no longer contains "pre-specified"; the dated settings are unchanged.

## Changes in version 1.0.1 (23 December 2026)

Reporting corrections only; no setting, analysis or result table changed.

- Fig. 6 and Supplementary Table S7 now average the same cities in every line and row: (a) the nine European
  cities with 10 or 20 loggers or all candidates, and (b) the four cities with at least 40 candidates (Basel, Bern,
  Turku, Zurich), the only ones with 40-logger campaigns. New scripts `code/66_fig6_city_subsets.py` and
  `code/67_tabS7_city_subsets.py`, run by `RUN_V13.sh` after `47_figures_v13.py` and `50_supplement_tables.py`.
- The Table S18 note (`code/59_supplement_addendum8.py`) separates the main analysis (476 of 480 campaign transfers
  lowered the error) from the Madison fixed-candidate check (187 of 192), which reuses the same campaigns.
- `code/51_number_check.py` follows the revised manuscript (197 checks); `expected/figures/fig6_loggers_nights.pdf`
  and `expected/paper/number_check.txt` are updated to match.

## What the study does

The study proposes an evaluation protocol for siting designs (manuscript Section 3.1, Fig. 1c; a guide for a new city is in Supplementary Section S6) and applies it as follows.

Nine European networks of FAIRUrbTemp and two US networks (Madison, Twin Cities) are each treated as a city with no
local history. From the existing stations, 2 to 16 sites are chosen from free maps (a land-cover regression trained
on other cities; Landsat, MODIS and ECOSTRESS surface temperature; their combination), from a temporary campaign of
1 to 30 nights, or at random, and night-time (22:00-05:00 local) temperature at every candidate is reconstructed for
July and August. The study proposes no prediction model; reconstructions are inverse-distance weighting (IDW), IDW
with campaign offsets, a map-based reconstruction, ridge regression and, in one check, a modal reconstruction.

## Dated settings

Every rule, threshold, test and decision gate is in a dated settings file in `config/`, written before the analyses
it governs. Checksums are in `config/SHA256SUMS_settings.txt`; verify with

```bash
cd config && sha256sum -c SHA256SUMS_settings.txt
```

| File | Written (UTC) | Governs |
|---|---|---|
| settings_v1 ... v12 | 12-17 Nov 2026 | earlier stage: candidates, campaigns, IDW, offsets, ridge, medoids, edge rule, earlier summers |
| settings_v13_revision_2026-12-18 | 18 Dec, 11:52 | free maps, map-based mapping, primary contrasts P1-P4, families F1-F3, gates |
| addendum G1 (1) | 19 Dec, 09:17 | ECOSTRESS gate and composite |
| addendum MODIS_QA (2) | 19 Dec, 10:39 | MODIS quality rule (changed before any MODIS value was read at a station) |
| addendum phase2 (3) | 19 Dec, 10:43 | details of the design runs and the QR baseline |
| addendum phase2b (4) | 19 Dec, 11:04 | supporting experiments |
| addendum external (5) | 19 Dec, 11:49 | frozen external test in Madison and the Twin Cities |
| addendum C5 (6) | 19 Dec, 12:50 | sensors needed and skill |
| addendum audit (7) | 19 Dec, 15:46 | nested source selection (fixes an indirect held-out-city leak); exploratory diagnostics |
| addendum8 (8) | 19 Dec, 16:37 | retrospective checks: leakage tests, QR with modal reconstruction, historical maps, equal logger-night budgets, calibration durability |
| addendum9 (9) | 19 Dec, 17:27 | final sensitivity checks: wider penalty grid and rank limit for the modal reconstruction, leakage tests with site-specific, time-varying perturbations and leaky variants, intervals for calibration durability |
| addendum10 (10) | 31 Dec, 15:45 | analyses requested in pre-submission checks: climate-zone strata, calibrated full-network benchmark, contrasts without Zurich and Turku, sensor-type and weather diagnostics |
| addendum11 (11) | 31 Dec, 16:26 | post hoc record: climate-zone strata vs campaign sites under the same calibration; wind correlations leaving out one city |

Addenda 7 to 11 were written after the main results (addendum 11 records post hoc summaries, labelled as such; in addenda 10 and 11, "outside review" and "outside reviewer" mean pre-submission checks of the manuscript and outputs, not journal peer review); their analyses are labelled as corrections, exploratory or
retrospective in the manuscript, and all of their results are reported.

## Installation

Python 3.10 on Linux or macOS. Package versions used are pinned in `requirements.txt`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run everything from the repository root.

1. **Raw data.** Download and place the data as described in `DATA_ACCESS.md`.
2. **Earlier stage (settings v1-v12).** Steps 1-4 below build the FAIRUrbTemp hourly series, the map features and
   the earlier-stage results that the manuscript reuses (maximum spread, urban edge, medoids, earlier summers,
   ridge-matched siting):

   ```bash
   python3 code/00_build_metadata.py 29994877 data/interim
   python3 code/01_build_hourly.py 29994877 data/interim
   python3 code/02_audit_eligibility.py data/interim results
   bash code/download_maps.sh; bash code/download_maps2.sh; bash code/download_maps3.sh
   python3 code/05_map_features.py data/interim data/maps data/interim/map_features.csv
   OUT=results/multicity_v11; CITIES="Zurich Basel Turku Bern Freiburg Biel NoviSad Amsterdam Birmingham"
   for c in $CITIES Rennes Berlin Ghent; do python3 code/07_multicity.py city data/interim $OUT $c; done
   python3 code/07_multicity.py learned data/interim $OUT
   python3 code/08_multicity_summary.py $OUT
   for c in $CITIES; do python3 code/11_secondary_measures.py data/interim $OUT $c; done; python3 code/12_secondary_summary.py $OUT
   for c in $CITIES; do python3 code/13_medoid_rule.py data/interim $OUT $c; done; python3 code/14_medoid_summary.py $OUT
   for c in $CITIES; do for m in need matched partial ridge; do python3 code/15_review_checks.py $m data/interim $OUT $c; done; done
   python3 code/16_review_summary.py $OUT
   R=results/multicity_v12_ridge
   for c in $CITIES; do python3 code/17_ridge_selection.py ref data/interim $R $c
     for r in 0 1 2 3 4 5 6 7; do python3 code/17_ridge_selection.py camp data/interim $R $c $r; done
     python3 code/17_ridge_selection.py eval data/interim $R $c; done
   python3 code/18_ridge_selection_summary.py $R $OUT
   ```

3. **This manuscript (settings v13 and addenda 1-11).** `bash code/RUN_V13.sh` runs every remaining step in order
   (external data, free maps, designs, statistics, supporting experiments, external test, nested selection,
   exploratory diagnostics, retrospective checks, figures, supplementary tables and the number check). The
   per-city scripts can also be run one at a time; each call takes seconds to a few minutes on one core.
4. **Compare with the reference results.** `python3 code/64_verify_reproduction.py` compares every table in
   `expected/` with your outputs and writes `results/v13/verification_report.txt`. `VERIFY.md` is the guide for an
   independent verification, including what cannot be reproduced exactly and why.

### Checks that must pass

| Check | Command | Expected |
|---|---|---|
| Settings unchanged | `sha256sum -c config/SHA256SUMS_settings.txt` | all OK |
| Nested refit reproduces the single-level errors | `python3 code/52_nested_selection.py check <City>` | max difference < 1e-12 K |
| Nested results adopted consistently | `python3 code/52b_adopt_nested.py --check` | all identical |
| No target's own test data enter its prediction | `python3 code/54_leakage_tests.py summary` | all_passed True for every method; controls detect |
| Cold start uses no held-out-city temperature | `results/v13/leakage/coldstart.csv` | passed True in every row |
| Site-specific, time-varying perturbations; leaky variants detected | `python3 code/61_leakage_extended.py summary` | proper methods flagged 0%, leaky variants 100%; cold-start tests passed, leaky variants changed |
| Independent run matches the reference | `python3 code/64_verify_reproduction.py` | 0 differ, 0 missing |
| Every number in the manuscript | `python3 code/51_number_check.py` | 0 mismatches |

### Comparing with the reference results

`expected/` holds the city-level result tables behind the manuscript (no station-level values, no coordinates):

| Manuscript item | Reference file |
|---|---|
| Table 2, candidates and test years | `candidates/candidates_v13.csv`, `candidates/fairurbtemp_audit_cities.csv`, `candidates/hourly_build_counts.csv` |
| Nested source selection (S10) | `nested/P1_choices_nested.csv`, `nested/P1_P2_nested.csv`, `nested/P4_nested.csv`, `nested/C4_nested.csv` |
| Table 4a, primary contrasts P1-P4 | `stats/P1_P2.csv`, `stats/P3.csv`, `stats/P4.csv`, `stats/bootstrap_all.csv`, `stats/P1_choices.csv` |
| Table 2, sensors needed; Fig. 3 skill | `stats/C5.csv`, `stats/C5_skill.csv` |
| Table 4b, external replication | `external/replication.csv` |
| Supporting families F1-F3, C4 | `stats/F1.csv`, `stats/F2.csv`, `stats/F3.csv`, `stats/C4.csv` |
| Exploratory diagnostics (S11-S13) | `audit/H01_summary.csv`, `audit/H02_all.csv`, `audit/H08_all.csv`, `audit/A05_availability.csv`, `audit/A06_feasibility.csv` |
| Leakage tests (S14) | `leakage/leakage_summary.csv`, `leakage/coldstart.csv` |
| QR with modal reconstruction (S15) | `qr_modal/qrm_summary.csv`, `qr_modal/qrm_hyperparameters.csv` |
| Historical maps (S16) | `historical/hist_contrasts.csv`, `historical/hist_choices.csv` |
| Equal logger-night budgets (S17) | `equal_budget/eb_summary.csv` |
| Calibration durability (S18) | `durability/dur_city_means.csv`, `durability/dur_variability.csv` |
| Modal reconstruction, wider grid and rank limit (S19) | `qr_modal2/q2_summary.csv`, `qr_modal2/q2_hyperparameters.csv` |
| Extended leakage tests (S20) | `leakage2/target_summary.csv`, `leakage2/cold_all.csv` |
| Figures 1-7 | `figures/*.pdf` |
| US descriptive results | `external/external_descriptive.json` |
| Every number quoted | `paper/numbers_sheet.txt`, `paper/number_check.txt` |

Numbers should agree to the last printed digit. Amsterdam reproduces only with the operator's exact coordinates
(see `DATA_ACCESS.md`); without them, Amsterdam and every cross-city regression will differ slightly. The Twin Cities
download box is not included in `config/download_areas_v13.json`; `code/29_external_areas.py` recomputes it from the
provider's files. UrbClim is
not used (EEA service unavailable during the study), so gate G2 was never applied.

## Seeds

All random draws use fixed seeds: 20261112 (`code/cityheat.py`: random orders, bootstrap, k-means blocks),
20261218 (settings v13: Jaccard null), 20261219 (addendum 8: leakage targets, random sites in the equal-budget runs), 20261220 (addendum 9: perturbations, plus
the city index; bootstrap over campaigns).

## Licence

Code: MIT (`LICENSE`). Result tables: CC BY 4.0 (`LICENSE-DATA.md`). Input data keep their own licences
(`DATA_ACCESS.md`).

# Siting urban air-temperature sensors without local data

[![Code licence: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Results licence: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](requirements.txt)

This repository holds the code, the pre-specified settings and the results for the study

> **Siting Urban Air-Temperature Sensors Without Local Data: Map-Based Rules Versus Short Measurement Campaigns in Nine European Cities**<br>
> Hamza Chaudhary, Mohsin Ghaffar Ghouri and Ali Abdullah. Manuscript in preparation, 2026.

A city that sets up a street-level air-temperature network has to decide where to put the sensors and how many
to install. It usually has to decide before it has any temperature records of its own. This study tests that
decision on real sensors.

It emulates network design in nine European cities of the [FAIRUrbTemp](https://doi.org/10.48620/93247) dataset,
treating each one as a city with no local history:

- the existing stations are the candidate sites;
- a selection rule keeps 2 to 32 of them;
- night-time temperature at every candidate site is reconstructed from the kept ones for July and August.

The rules draw on three levels of local knowledge: none (maps and coordinates only), a temporary measurement
campaign of 1, 7 or 30 nights, or earlier summers of records.

The study does not propose a new temperature-prediction model. The reconstruction is deliberately simple:
inverse-distance weighting, the same with per-site offsets, and ridge regression.

## Contents

- [Main findings](#main-findings)
- [Study design](#study-design)
- [Repository layout](#repository-layout)
- [Data](#data)
- [Installation](#installation)
- [Reproducing the results](#reproducing-the-results)
- [Where each result comes from](#where-each-result-comes-from)
- [Pre-specified settings](#pre-specified-settings)
- [Checking file integrity](#checking-file-integrity)
- [Limitations](#limitations)
- [Authors](#authors)
- [Citation](#citation)
- [Licence](#licence)
- [Acknowledgements](#acknowledgements)

## Main findings

All numbers are night-time root-mean-square errors (RMSE) of the reconstruction at every candidate site,
averaged over the nine cities.

- **Maps alone did not help.** With no local data, none of six map- or coordinate-based rules beat a random
  draw consistently, including one rule learned from the other cities. Under inverse-distance weighting these
  rules left a gap of 0.12 to 0.27 K to a greedy reference at 4 to 16 sensors.
- **One week of measurement did.** Sites chosen from a 7-night campaign beat random choice in all nine cities at
  2 to 16 sensors, and in all six cities large enough for 32. At 2 to 16 sensors they removed 80% to 88% of the
  mean gap left by random choice.
- **Calibration mattered more than site choice.** Site offsets learned from the same week lowered the error by
  a further 0.14 to 0.17 K at 4 to 16 sensors. Under a ridge reconstruction trained on the same week, the sites
  had to be chosen to suit it. Chosen that way, they beat random sites in every city, by 0.02 to 0.13 K.
- **Few sensors suffice if they are well chosen.** At a tolerance of 20% above the full network's error, 2 to 4
  campaign-chosen sensors were enough, against 5 to 20 randomly chosen ones.
- **A month adds little to site choice.** Thirty nights instead of seven improved site choice by 0.02 K or less.
  With site offsets, thirty nights lowered the error by a further 0.04 to 0.06 K.

## Study design

| City | Country | Test summer | Candidate sites |
|---|---|---|---|
| Zurich | Switzerland | 2021 | 204 |
| Basel | Switzerland | 2022 | 119 |
| Turku | Finland | 2021 | 67 |
| Bern | Switzerland | 2020 | 55 |
| Freiburg | Germany | 2023 | 38 |
| Biel | Switzerland | 2023 | 34 |
| Novi Sad | Serbia | 2015 | 26 |
| Amsterdam | Netherlands | 2016 | 23 |
| Birmingham | United Kingdom | 2020 | 22 |

- **Time design.**
  - Nights run from 22:00 to 05:00 local time.
  - Errors are scored on the test period, 1 July to 31 August of the test year.
  - Campaigns of 1, 7 or 30 nights lie between 15 May and 30 June of the same year, with eight replicate campaigns of each length.
  - "Earlier summers" are July and August of earlier years, available in seven cities.
- **Candidate sites.**
  - A candidate needs at least 80% valid night hours in both the campaign window and the test period.
  - Stations within 30 m of each other count as one site.
  - Values flagged by the FAIRUrbTemp quality control are dropped.
  - An hour is valid when at least half of its expected samples remain.
- **Rules without local data.**
  - Random choice (200 draws).
  - Maximum spread.
  - Land-cover strata.
  - An urban-edge rule.
  - Map clusters.
  - Climate-zone strata.
  - A rule learned from the other cities: gradient boosting on map features at a 500 m scale, trained leaving out the city being tested. Berlin and Ghent are used for training only.
- **Rules with local data.**
  - Greedy selection that minimises the reconstruction error on campaign data or on earlier summers, starting from the best pair of sites.
  - Temperature medoids of the campaign data, kept as a comparison rule.
- **Greedy reference.** The same greedy search run on the test period itself. It uses the test data by design and serves only as a yardstick.
- **Reconstruction.**
  - Inverse-distance weighting (power 2).
  - The same with per-site offsets learned from campaign data.
  - Ridge regression (penalty 1) trained on the campaign.
- **Measures.**
  - Night-time RMSE at every candidate site, each site predicted from the kept sites other than itself.
  - The gap to the greedy reference.
  - Skill against random choice.
  - Sensors needed: the smallest network within 10%, 20% or 30% of the full network's error.
  - Secondary measures: mean absolute error, warm-site overlap and tail error.
- **Statistics.** Cities are the units of replication. We use two-sided sign tests and Wilcoxon signed-rank tests over cities, and a day-block bootstrap within cities.
- **Held-out rule.**
  - Apart from the greedy reference, no rule uses temperature data from the test period of the city it is applied to.
  - The learned rule never sees the city it is tested on.

## Repository layout

```
code/                     pipeline scripts 00-20, the shared module cityheat.py, map download scripts
config/                   dated settings files (definitions fixed before each run) and map tile lists
data/public/              map features for 782 stations in 11 networks (Amsterdam withheld, see Data)
results/
  multicity_v11/          results of record: per-city scores, summary tables, statistical tests
  multicity_v12_ridge/    results of record for the two site selections matched to ridge regression
  multicity_day_v11/      daytime check (10:00-17:00 local time)
  multicity_zurich_*_v11/ Zurich, one sensor type at a time
  figures_v11/            figures of record
  audit_table.csv, excluded_stations.csv          data audit and eligibility
  freiburg_*                                      check against the Freiburg thinning study
  basel_*                                         single-city pilots that preceded the multi-city design
  multicity/, multicity_day/, multicity_zurich_*/, figures/
                          earlier runs with a single-site start of the greedy selection (kept for the record)
LICENSE                   MIT licence for the code
LICENSE-DATA.md           CC BY 4.0 licence for the results and derived data, and third-party notices
CITATION.cff              citation metadata
SHA256SUMS.txt            SHA-256 checksum of every file
```

In `results/multicity_v11/`, the files `ridgesel_*` and `table_ridgesel_*` come from settings v10 and are superseded
by `results/multicity_v12_ridge/`. The `pairstart_*` files hold the settings v10 check of the greedy start that led
to settings v11.

## Data

### Temperature data (not included)

FAIRUrbTemp, version 2, from the University of Bern BORIS Portal: <https://doi.org/10.48620/93247> (CC BY).

- Download the zip files and place them, unchanged, in a folder named `29994877/` at the repository root. The
  scripts expect that folder name.
- Data paper: Amini et al. (2026), *Scientific Data* 13, 658, <https://doi.org/10.1038/s41597-026-06804-4>.

### Map layers (not included)

| Layer | Used for | Source | Licence |
|---|---|---|---|
| ESA WorldCover 10 m 2021 v200 | land-cover shares, distance to water and to the urban edge | Zanaga et al. (2022), <https://doi.org/10.5281/zenodo.7254221> | CC BY 4.0 |
| Copernicus DEM GLO-30 | elevation relative to the city and to the 500 m surroundings | European Space Agency, <https://doi.org/10.5270/ESA-c5d3d65> | Copernicus DEM licence (free use with attribution) |
| GHS-BUILT-H R2023A | building height | Pesaresi and Politis (2023), <https://doi.org/10.2905/85005901-3A49-48DD-9D19-6261354F56FE> | CC BY 4.0 |
| Global local climate zone map, version 3 | climate-zone classes and shares | Demuzere et al. (2022), <https://doi.org/10.5194/essd-14-3835-2022>; map: <https://doi.org/10.5281/zenodo.8419340> | CC BY 4.0 |

Download them with:

```bash
bash code/download_maps.sh     # WorldCover tiles and Copernicus DEM tiles
bash code/download_maps2.sh    # building height tiles
bash code/download_maps3.sh    # local climate zone map (1.4 GB)
```

The scripts can be rerun safely: finished files are skipped and partial downloads resume. The tiles needed are
listed in `config/map_tiles_needed.json` and `config/ghsl_tiles_needed.json`.

### Amsterdam station coordinates (withheld)

- **Why they are withheld.** The public FAIRUrbTemp metadata gives the Amsterdam coordinates to about 1 km. The
  network operator provided exact coordinates for this study on condition that they are not published, to
  protect the stations.
- **What is left out.** The coordinates are not in this repository, the Amsterdam rows are removed from
  `data/public/map_features_public.csv`, and the Amsterdam site-usefulness tables are withheld.
- **Effect on reproduction.** Without the exact coordinates, Amsterdam runs fall back to the public ones and
  will not reproduce the published Amsterdam numbers. The learned rule for the other cities also changes
  slightly, because Amsterdam is part of its training data.
- **Getting the coordinates.** Requests should go to the network operator (see Ronda et al., 2017,
  <https://doi.org/10.1175/BAMS-D-16-0297.1>). If you have them, put them in `data/private/coords_override.csv`
  with the columns `city`, `file_key`, `latitude` and `longitude`. `code/cityheat.py` will then use them. The
  `data/private/` folder is excluded from version control.

### Derived data included

`data/public/map_features_public.csv` holds map features at 100 m and 500 m around 782 stations in eleven
networks, with the station coordinates from the public FAIRUrbTemp metadata.

## Installation

The code was run with Python 3.10; package versions are pinned in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Run all commands from the repository root. The steps must run in this order, because later steps read the
outputs of earlier ones.

### 1. Data preparation and checks

```bash
python3 code/00_build_metadata.py 29994877 data/interim               # station and measurement metadata tables
python3 code/01_build_hourly.py 29994877 data/interim                 # hourly series from the QC files, flagged values dropped
python3 code/02_audit_eligibility.py data/interim results             # audit table and eligibility
python3 code/03_freiburg_reproduction.py data/interim 29994877 results  # check against Plein et al.; resumable, rerun until done
```

### 2. Map features

```bash
python3 code/05_map_features.py data/interim data/maps data/interim/map_features.csv
```

### 3. Main results (settings v11)

```bash
OUT=results/multicity_v11
CITIES="Zurich Basel Turku Bern Freiburg Biel NoviSad Amsterdam Birmingham"

for c in $CITIES Rennes Berlin Ghent; do python3 code/07_multicity.py city data/interim $OUT $c; done
python3 code/07_multicity.py learned data/interim $OUT     # learned rule, leaving one city out at a time
python3 code/08_multicity_summary.py $OUT                  # gap tables, tests, sensors needed
python3 code/09_season_campaigns.py data/interim $OUT      # campaigns in other seasons
python3 code/10_figures.py $OUT results/figures_v11

for c in $CITIES; do python3 code/11_secondary_measures.py data/interim $OUT $c; done
python3 code/12_secondary_summary.py $OUT                  # MAE, warm-site overlap, tail error

for c in $CITIES; do python3 code/13_medoid_rule.py data/interim $OUT $c; done
python3 code/14_medoid_summary.py $OUT                     # temperature-medoid rule

for c in $CITIES; do
  for m in need matched partial ridge; do python3 code/15_review_checks.py $m data/interim $OUT $c; done
done
python3 code/16_review_summary.py $OUT                     # tolerances, matched campaign ends, partial campaigns, ridge
```

Rennes is run but excluded from the tests: it has only 12 summer candidates.

### 4. Site selection matched to ridge regression (settings v12)

```bash
R=results/multicity_v12_ridge
for c in $CITIES; do
  python3 code/17_ridge_selection.py ref data/interim $R $c
  for r in 0 1 2 3 4 5 6 7; do python3 code/17_ridge_selection.py camp data/interim $R $c $r; done
  python3 code/17_ridge_selection.py eval data/interim $R $c
done
python3 code/18_ridge_selection_summary.py $R $OUT
```

The exhaustive search for the best starting pair takes about two minutes per campaign in Zurich on one core.

### 5. Skill scores, ablation table and the wins figure

```bash
python3 code/20_skill_ablation.py $OUT results/multicity   # table_skill.csv, table_ablation.csv
python3 code/19_fig_wins.py $OUT results/figures_v11       # fig_wins_heatmap
```

The second argument of `20_skill_ablation.py` is the folder of the single-site-start run (step 3 with
`CITYHEAT_START=single` and `OUT=results/multicity`). It is used only for the "single best site" row of the
ablation table.

### Switches

| Variable | Effect |
|---|---|
| `CITYHEAT_START=single` | greedy selection starts from the best single site, as in settings v2 to v10 |
| `CITYHEAT_RIDGE_START=single` | the same for `17_ridge_selection.py` (settings v10 and v11) |
| `CITYHEAT_WINDOW=day` | scores 10:00 to 17:00 local time instead of the night; outputs in `results/multicity_day_v11/` |
| `CITYHEAT_SENSOR=Sensirion` or `LoRain` | Zurich only, one sensor type; outputs in `results/multicity_zurich_*_v11/` |
| `CITYHEAT_CACHE=<folder>` | stores finished greedy selections; saves time, results are identical |
| `CITYHEAT_DEADLINE=<epoch seconds>` | `17_ridge_selection.py` saves its state and stops; running the same command again resumes it |

The daytime and sensor-type checks repeat the per-city runs of `07_multicity.py` with the switch set. The daytime
check also repeats `08_multicity_summary.py`. All random draws use the seed 20261112 (`code/cityheat.py`).

`04_basel_pilot.py` and `06_basel_map_rules.py` are the single-city pilots that preceded the multi-city design.
They use an earlier time design and are kept for the record.

## Where each result comes from

| Result in the manuscript | File(s) under `results/` | Script(s) |
|---|---|---|
| Cities: test year, candidate sites, full-network error | `multicity_v11/table_city_overview.csv` | `08` |
| Sensors needed at 10%, 20% and 30% tolerance | `multicity_v11/table_review_sensors_needed.csv`, `review_need_<City>.json` | `15 need`, `16` |
| Gap to the greedy reference | `multicity_v11/table_mean_gap.csv`, `table_gap_by_city.csv` | `08`, `09` |
| Skill against random choice | `multicity_v11/table_skill.csv` | `20` |
| Tests between rules and the wins figure | `multicity_v11/table_tests.csv`, `figures_v11/fig_wins_heatmap.*` | `08`, `19` |
| Error, gap and sensors-needed figures | `figures_v11/fig1_error_vs_sensors.*`, `fig2_gap_by_rule.*`, `fig3_sensors_needed.*` | `10` |
| Campaigns at 10, 20 or 40 sites | `multicity_v11/table_review_partial_gap.csv` | `15 partial`, `16` |
| Campaign lengths with matched end nights | `multicity_v11/table_review_matched_gap.csv` | `15 matched`, `16` |
| Campaigns in other seasons | `multicity_v11/season_campaign_scores.csv`, `season_tests_7n.csv`, `season_tests_30n.csv` | `09` |
| Secondary measures | `multicity_v11/table_secondary_*.csv` | `11`, `12` |
| Temperature-medoid rule | `multicity_v11/table_medoid_*.csv` | `13`, `14` |
| Reconstructions: inverse-distance weighting, with offsets, ridge | `multicity_v11/table_review_rmse_idw.csv`, `table_review_rmse_offset.csv`, `table_review_rmse_ridge.csv`, `table_review_ridge_wins.csv` | `15 ridge`, `16` |
| Sites chosen for ridge and the ridge greedy reference | `multicity_v12_ridge/table_ridgesel_rmse.csv`, `table_ridgesel_gap.csv`, `table_ridgesel_tests.csv`, `table_ridgesel_share.csv` | `17`, `18` |
| Ablation of the campaign design at 8 sensors | `multicity_v11/table_ablation.csv` | `20` |
| Daytime check | `multicity_day_v11/` | `07`, `08` |
| Sensor-type check (Zurich) | `multicity_zurich_Sensirion_v11/`, `multicity_zurich_LoRain_v11/` | `07` |
| Per-city scores and day-block bootstrap intervals | `multicity_v11/scores_<City>.csv` | `07` |
| Data audit and eligibility | `audit_table.csv`, `excluded_stations.csv` | `02` |
| Check against the Freiburg thinning study | `freiburg_thinning.csv`, `freiburg_selected_order.json` | `03` |

The two diagrams in the manuscript (study pipeline and experimental design) were drawn for the manuscript and
are not produced by this code.

## Pre-specified settings

Each settings file in `config/` was written before the runs it governs. A later version changes a definition
only with a date and a stated reason.

| File | What it fixes | SHA-256 |
|---|---|---|
| `settings_v1_2026-11-12.json` | first design: data rules, eligibility, measures | `b80455ab08cbdca9b238470729420df3ff605fa7ed805247898e87938f4198fb` |
| `settings_v2_2026-11-12.json` | scoring at every candidate site | `59348c583b482b7f268ffd9b20d4059f7284498aa10d29198285309e627c543b` |
| `settings_v3_2026-11-12.json` | reconstruction with site offsets; greedy reference; merging of co-located stations | `e69e3fa25952cd3de741129740ea1f2a54dc204ee0ac09beba1abfd9e6643807` |
| `settings_v4_2026-11-13.json` | one time design for every city; campaign selection and map-based rules | `31526c0b46d5422c50ba79e1c6f0c597d4a36e15ac6b9d96db9b957bbd59e500` |
| `settings_v5_2026-11-14.json` | Amsterdam with exact coordinates | `e44eff93bb1ddfab01d0cf3aad0d7a745c8182c027cf7e2dcc4f0f6d04e02d83` |
| `settings_v6_2026-11-14.json` | design of record: ten map features, climate-zone strata | `bb65b81be8e20c323439fa472425ccefaf5806e7ea62ccc2c6dd3d32f508fc61` |
| `settings_v7_secondary_2026-11-15.json` | secondary measures | `bd5cf583dc8fd704030e425dbb2357f3d25481b9d82ebaddb42bd77f10558360` |
| `settings_v8_medoid_2026-11-15.json` | temperature-medoid rule | `fefee6e8a45cf1f99d1855e822b11cdf1bebd38cc6f3443709ae246f05720355` |
| `settings_v9_review_2026-11-15.json` | added checks: tolerances, matched ends, partial campaigns, ridge | `ab50bc031c8565fb64e4be5769839cd3563eb66de759777057ed32489611effb` |
| `settings_v10_ridge_selection_2026-11-15.json` | site selection matched to ridge | `3dc0c9c3d0a787d9e852625c2a512ee7b86cc12d65f8e52ce64a7ef56241c547` |
| `settings_v11_pair_start_2026-11-16.json` | greedy selection starts from the best pair | `2730150174ea871c34bdb9b042884b1fbb1a6a36c39f614cf924145df915ea17` |
| `settings_v12_ridge_pair_start_2026-11-17.json` | best-pair start for the ridge selections too | `06c44add0649811f90b58dae40593ef80f5e5ff4d85b01bbcc57016e06cf3793` |

On 17 November 2026, before this repository was created, the approval notes inside versions 2 to 12 were
reworded. No definition changed, and each edited file says so in its `edit_note` field.

## Checking file integrity

`SHA256SUMS.txt` lists a checksum for every file in the repository except itself. To check them:

```bash
sha256sum -c SHA256SUMS.txt          # Linux
shasum -a 256 -c SHA256SUMS.txt      # macOS
```

## Limitations

- **Candidate sites.** They are existing stations placed by experts, so a random choice among them is already a
  sensible network. The study cannot assess places that were never measured. A city's own shortlist of
  possible sites may be less representative.
- **Campaign sensors.** The campaign scenario assumes a temporary sensor of permanent-station quality at every
  candidate site. Campaigns at 10 to 40 sites are tested; noisier temporary sensors are not.
- **Scope.** Nine European cities with one test summer each, six map- or coordinate-based rules on open layers
  at a 500 m scale, and two reconstruction families. The results may not carry over to hotter or denser cities.
- **Statistical power.** With nine cities, a two-sided sign test needs eight wins. "No rule beat random choice
  reliably" therefore means that no consistent advantage was found, not that none exists.

## Authors

- **Hamza Chaudhary**, Department of Data Science, School of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan
- **Mohsin Ghaffar Ghouri**, Department of Artificial Intelligence, School of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan
- **Ali Abdullah**, Department of Artificial Intelligence and Data Science, FAST School of Computing, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan

## Citation

If you use this code or these results, please cite the article and the data.

- **The article:**
  Chaudhary, H., Ghouri, M. G., and Abdullah, A. (2026). Siting Urban Air-Temperature Sensors Without Local Data: Map-Based
  Rules Versus Short Measurement Campaigns in Nine European Cities. Manuscript in preparation.
- **The FAIRUrbTemp dataset and data paper:**
  - Amini, S., et al. (2025). FAIRUrbTemp dataset: Street-level urban air temperature measurements across
    European networks, version 2. BORIS Portal, University of Bern. <https://doi.org/10.48620/93247>
  - Amini, S., et al. (2026). Comprehensive compilation and quality assessment of street-level urban air
    temperature measurements across European networks. *Scientific Data* 13, 658.
    <https://doi.org/10.1038/s41597-026-06804-4>

Citation metadata for this repository is in `CITATION.cff`.

## Licence

- **Code** (`code/`, `config/`): MIT licence, see [`LICENSE`](LICENSE).
- **Results and derived data** (`results/`, `data/public/`): Creative Commons Attribution 4.0 International
  (CC BY 4.0), see [`LICENSE-DATA.md`](LICENSE-DATA.md).
- **Third-party data** keep their own terms. The required notices are in [`LICENSE-DATA.md`](LICENSE-DATA.md).

## Acknowledgements

This work uses the FAIRUrbTemp dataset. We thank the institutions and network operators who contributed to it,
and the operator of the Amsterdam network for providing exact station coordinates for this study.

The map layers come from:
- the ESA WorldCover project;
- the Copernicus programme (Copernicus DEM);
- the European Commission's Joint Research Centre (Global Human Settlement Layer);
- Demuzere et al. (global local climate zone map).

Questions, problems and suggestions are welcome as issues on this repository.

# Independent verification guide (for Ali Abdullah)

The aim is an independent run of the whole pipeline from the original public data, not a comparison of files
copied from the authors' machine. Nothing in `expected/` is read by the pipeline; it is used only at the end, by
`code/64_verify_reproduction.py`, to compare your outputs with the authors'.

## 1. Set up

1. Python 3.10 on Linux or macOS, then `pip install -r requirements.txt` in a fresh virtual environment.
2. Check that the settings are the frozen ones: `cd config && sha256sum -c SHA256SUMS_settings.txt` (all OK).
3. Download every input yourself, as listed in `DATA_ACCESS.md`:
   - FAIRUrbTemp v2 from BORIS (CC BY);
   - the Madison network from EDI (CC BY 4.0);
   - the Twin Cities network from DRUM (CC BY-NC-ND 3.0 US: you may analyse it, but do not redistribute anything
     derived from it);
   - Landsat, MODIS, ECOSTRESS, ERA5 and the map layers, through the download scripts (a free NASA Earthdata
     account is needed for MODIS and ECOSTRESS; the script asks for it and never stores it).

## 2. Run

From the repository root:

```bash
# earlier stage (settings v1-v12): README.md, step 2
bash code/RUN_V13.sh            # settings v13 and addenda 1-11, ends with the number check
python3 code/64_verify_reproduction.py            # or add --skip-city Amsterdam, see section 4
```

`RUN_V13.sh` stops at the first error. Greedy selections are cached in `results/v13/_greedy_cache`; deleting
the cache changes nothing but run time. Send back `results/v13/verification_report.txt`,
`results/v13/paper/number_check.txt` and a note of anything you had to change to make a step run.

## 3. What the run covers

| Item to verify | Produced by | Compared with |
|---|---|---|
| Candidate counts and eligibility | `00`-`02`, `27_audit_external.py`, `34_patterns.py` | `expected/candidates/candidates_v13.csv`, `fairurbtemp_audit_cities.csv` |
| Preprocessing (hourly series from quality-controlled files) | `01_build_hourly.py`, `26`, `28` | `expected/candidates/hourly_build_counts.csv` (compare by eye), `expected/audit/A05_availability.csv` |
| Nested free-map source selection | `52_nested_selection.py`, `52b_adopt_nested.py` | `expected/nested/*.csv`, `expected/stats/P1_choices.csv` |
| Primary contrasts P1-P4 and bootstrap | `37_stats_designs.py`, `45_bootstrap_primary.py` | `expected/stats/P1_P2.csv`, `P3.csv`, `P4.csv`, `bootstrap_all.csv` |
| North American validation | `44_external_summary.py` | `expected/external/replication.csv`, `external_descriptive.json` |
| Leakage tests (addenda 8 and 9) | `54_leakage_tests.py`, `61_leakage_extended.py` | `expected/leakage/*.csv`, `expected/leakage2/*.csv` |
| Addendum 8 results | `55`-`58` | `expected/qr_modal/`, `historical/`, `equal_budget/`, `durability/dur_city_means.csv` |
| Addendum 9 results | `60`, `61`, `62` | `expected/qr_modal2/`, `leakage2/`, `durability/dur_variability.csv` |
| Addendum 10 results | `68_addendum10.py` | `expected/addendum10/` |
| Addendum 11 (post hoc summaries) | `70_addendum11.py` | `expected/addendum11/` |
| Principal figures | `47_figures_v13.py` | `expected/figures/*.pdf` (compare by eye) |
| Supplementary tables S2-S26 | `50`, `59`, `63`, `69` | the submitted supplement |
| Every number in the manuscript | `51_number_check.py` | `0 mismatches` |

The leakage checks are pass/fail by construction: every proper method must leave predictions, free maps, site
choices and source choices unchanged when held-out records are perturbed, and every deliberately leaky variant
must change them (`61_leakage_extended.py summary`).

## 4. What cannot be reproduced exactly, and why

- **Amsterdam.** The exact station coordinates were supplied privately by the network operator and may not be
  shared without the operator's permission. With the public coordinates (rounded to about 1 km) the 30 m merging
  of co-located stations, the map features and every Amsterdam design change, and so do the cross-city
  regressions, which are trained on all other cities including Amsterdam. Without the coordinates, run
  `64_verify_reproduction.py --skip-city Amsterdam` and expect small differences in other cities' regression-based
  results (land-cover and satellite regressions, combined map, nested source choices). Exact reproduction of the
  other cities needs the coordinates, which the authors can pass on only with the operator's written permission.
- **Twin Cities.** Reproducible from the original DRUM files, which you download yourself. No derived Twin Cities
  file may be shared or committed (licence CC BY-NC-ND 3.0 US).
- **UrbClim.** The EEA service was unavailable throughout the study; gate G2 was never applied and no UrbClim
  result exists to reproduce.
- **Satellite archives.** Results assume Landsat Collection 2 Level 2, MYD11A1 v061 and ECO_L2T_LSTE v002 as served
  in December 2026. If a provider reprocesses a collection, composites and every map-based result can differ
  slightly; report any such difference rather than adjusting settings.

## 5. Reporting

Record, for each row of the table in section 3, whether it reproduced exactly, reproduced within the stated
tolerance, or could not be run, with the reason. Do not change any settings file or threshold to make a result
match; a difference is a finding to report.

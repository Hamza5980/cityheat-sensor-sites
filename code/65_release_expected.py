#!/usr/bin/env python3
"""65_release_expected.py - copies the shareable, city-level reference outputs into the release folder's expected/
directory, so that an independent run can be compared with them (code/64_verify_reproduction.py).

Only city-level or design-level tables are copied: no station coordinates, no station-level values of Amsterdam
(exact coordinates supplied privately) or of the Twin Cities (CC BY-NC-ND 3.0 US), no hourly series.
Run from the 'City Heat' folder:  python3 code/65_release_expected.py
"""
import os, json, shutil, glob
import pandas as pd

REL = 'release/cityheat-sensor-sites-v13'; E = os.path.join(REL, 'expected'); R = 'results/v13'
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']; US = ['Madison', 'TwinCities']

def put(src, dst):
    os.makedirs(os.path.dirname(os.path.join(E, dst)), exist_ok=True); shutil.copyfile(src, os.path.join(E, dst)); print('copied', dst)

# 1. Candidate counts and eligibility (city level)
rows = []
for c in EU + US:
    m = json.load(open(f'{R}/patterns/models_{c}.json'))
    row = dict(city=c, n_candidates=m['n_candidates'])
    meta = f'results/multicity_v11/meta_{c}.json'
    if c in EU and os.path.exists(meta):
        row['test_year'] = json.load(open(meta))['meta']['year']
    if c in US:
        a = json.load(open(f'{R}/external/audit_{c}.json'))
        row.update(test_year=a['test_year'], stations_with_data=a['stations_with_data'],
                   dropped_colocated=len(a['dropped_colocated']) if isinstance(a['dropped_colocated'], list) else a['dropped_colocated'],
                   coordinate_decimals_min=a['candidate_coordinate_decimals_min'], passes_G3=a['passes_G3'])
    rows.append(row)
os.makedirs(f'{E}/candidates', exist_ok=True)
pd.DataFrame(rows).to_csv(f'{E}/candidates/candidates_v13.csv', index=False); print('wrote candidates/candidates_v13.csv')
a = pd.read_csv('results/audit_table.csv')
a[['city', 'stations_qc_files', 'raw_files', 'pct_values_flagged', 'pct_night_hours_valid', 'eligible_test_city']].to_csv(f'{E}/candidates/fairurbtemp_audit_cities.csv', index=False)
print('wrote candidates/fairurbtemp_audit_cities.csv')

# 2. Preprocessing (counts only)
rows = []
for p in sorted(glob.glob('data/interim/build_log_*.json')):
    b = json.load(open(p)); rows.append({k: v for k, v in b.items() if not isinstance(v, (list, dict))})
pd.DataFrame(rows).to_csv(f'{E}/candidates/hourly_build_counts.csv', index=False); print('wrote candidates/hourly_build_counts.csv')

# 3. Nested selection, addendum 8 and addendum 9 outputs (city or design level)
for f in ['nested/P1_choices_nested.csv', 'nested/P1_P2_nested.csv', 'nested/P4_nested.csv', 'nested/C4_nested.csv',
          'qr_modal2/q2_summary.csv', 'qr_modal2/q2_hyperparameters.csv', 'leakage2/target_summary.csv', 'leakage2/cold_all.csv',
          'durability/dur_variability.csv', 'external/external_descriptive.json']:
    if os.path.exists(f'{R}/{f}'): put(f'{R}/{f}', f)

# 3b. Addendum 10 outputs (city, design or sensor-type level; no station identifiers: E1_sites_*.json and E4_zurich.json stay out)
for f in (['addendum10/E1_summary.csv', 'addendum10/E2_summary.csv', 'addendum10/E3_summary.csv', 'addendum10/E4_weather.csv', 'addendum10/E4_weather_corr.csv',
           'addendum10/E4_zurich_pairs_summary.csv', 'addendum10/E4_zurich_types.csv', 'addendum10/E4_zurich_agreement.csv'] + [f'addendum10/E1_{c}.csv' for c in EU + US]):
    if os.path.exists(f'{R}/{f}'): put(f'{R}/{f}', f)
for f in ['addendum11/H1_lcz_calibrated.csv', 'addendum11/H1_summary.csv', 'addendum11/H2_wind_loo.csv']:   # addendum 11 (post hoc)
    if os.path.exists(f'{R}/{f}'): put(f'{R}/{f}', f)

# 4. Principal figures as built for the manuscript
for p in sorted(glob.glob('Paper - Building and Environment/figures/fig*.pdf')):
    put(p, 'figures/' + os.path.basename(p))

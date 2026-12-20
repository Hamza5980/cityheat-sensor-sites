#!/usr/bin/env python3
"""64_verify_reproduction.py - compares an independent run of the pipeline with the reference outputs in expected/.

Run from the repository root after `bash code/RUN_V13.sh` has finished:
    python3 code/64_verify_reproduction.py [--rtol 1e-6] [--atol 1e-9] [--skip-city Amsterdam] [--expected expected]

For every reference table in expected/, the table of the same name under results/v13/ (or, for candidates/, the
table rebuilt from results/) is read and compared cell by cell: numeric cells within the tolerances, text cells
exactly. Rows of skipped cities (for example Amsterdam, if the operator's exact coordinates were not available)
are left out on both sides and reported. The report is written to results/v13/verification_report.txt and
results/v13/verification_report.csv. Exit status 0 only if every compared table matches.
"""
import os, re, sys, json, glob, argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--rtol', type=float, default=1e-6); ap.add_argument('--atol', type=float, default=1e-9)
ap.add_argument('--skip-city', action='append', default=[]); ap.add_argument('--expected', default='expected'); a = ap.parse_args()
E, R = a.expected, 'results/v13'
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']; US = ['Madison', 'TwinCities']

def candidates_table():
    rows = []
    for c in EU + US:
        p = f'{R}/patterns/models_{c}.json'
        if not os.path.exists(p): continue
        row = dict(city=c, n_candidates=json.load(open(p))['n_candidates'])
        meta = f'results/multicity_v11/meta_{c}.json'
        if c in EU and os.path.exists(meta): row['test_year'] = json.load(open(meta))['meta']['year']
        if c in US and os.path.exists(f'{R}/external/audit_{c}.json'):
            au = json.load(open(f'{R}/external/audit_{c}.json'))
            row.update(test_year=au['test_year'], stations_with_data=au['stations_with_data'],
                       dropped_colocated=len(au['dropped_colocated']) if isinstance(au['dropped_colocated'], list) else au['dropped_colocated'],
                       coordinate_decimals_min=au['candidate_coordinate_decimals_min'], passes_G3=au['passes_G3'])
        rows.append(row)
    return pd.DataFrame(rows)

def drop_skipped(d):
    for col in ('city', 'V', 'H'):
        if col in d.columns: d = d[~d[col].astype(str).isin(a.skip_city)]
    return d.reset_index(drop=True)

def compare(exp, got):
    if list(exp.columns) != list(got.columns): return False, f'columns differ: {set(exp.columns) ^ set(got.columns)}'
    exp, got = drop_skipped(exp), drop_skipped(got)
    keys = list(exp.columns)
    exp = exp.sort_values(keys, kind='mergesort').reset_index(drop=True); got = got.sort_values(keys, kind='mergesort').reset_index(drop=True)
    if len(exp) != len(got): return False, f'rows {len(got)} vs {len(exp)} expected'
    bad = []
    for col in exp.columns:
        x, y = exp[col], got[col]
        xn, yn = pd.to_numeric(x, errors='coerce'), pd.to_numeric(y, errors='coerce')
        if xn.notna().sum() == x.notna().sum() and x.notna().sum() > 0:
            ok = np.isclose(yn.values.astype(float), xn.values.astype(float), rtol=a.rtol, atol=a.atol, equal_nan=True)
        else:
            ok = (x.astype(str).values == y.astype(str).values)
        if not ok.all(): bad.append(f'{col} ({(~ok).sum()} cells)')
    return (not bad), ('; '.join(bad) if bad else 'identical within tolerance')

rows = []
for f in sorted(glob.glob(f'{E}/**/*', recursive=True)):
    if os.path.isdir(f): continue
    rel = os.path.relpath(f, E); sub = rel.split(os.sep)[0]
    if f.endswith('.pdf'):
        rows.append((rel, 'figure', 'compare by eye with ' + os.path.join('Paper - Building and Environment', 'figures', os.path.basename(f)) + ' or results/v13/figures')); continue
    if rel == os.path.join('paper', 'number_check.txt'):
        p = f'{R}/paper/number_check.txt'
        ok = os.path.exists(p) and re.search(r'(^|\s)0 mismatches', open(p).read()) is not None
        rows.append((rel, 'match' if ok else 'DIFFERS', 'number check ends with 0 mismatches' if ok else 'number check missing or has mismatches')); continue
    if rel.endswith('.txt') or rel.endswith('.json'):
        p = f'{R}/{rel}'
        if not os.path.exists(p): rows.append((rel, 'MISSING', p)); continue
        if rel.endswith('.json'):
            ok = json.load(open(p)) == json.load(open(f))
        else:
            ok = open(p).read() == open(f).read()
        rows.append((rel, 'match' if ok else 'DIFFERS', 'identical' if ok else 'content differs')); continue
    if sub == 'candidates':
        if rel.endswith('candidates_v13.csv'): got = candidates_table()
        else:
            src = {'fairurbtemp_audit_cities.csv': 'results/audit_table.csv'}.get(os.path.basename(f))
            if src is None or not os.path.exists(src): rows.append((rel, 'NOT COMPARED', 'rebuilt by code/65_release_expected.py from local files')); continue
            got = pd.read_csv(src)[list(pd.read_csv(f).columns)]
    else:
        p = f'{R}/{rel}'
        if not os.path.exists(p): rows.append((rel, 'MISSING', p)); continue
        got = pd.read_csv(p)
    ok, msg = compare(pd.read_csv(f), got)
    rows.append((rel, 'match' if ok else 'DIFFERS', msg))

rep = pd.DataFrame(rows, columns=['reference', 'status', 'detail'])
os.makedirs(R, exist_ok=True); rep.to_csv(f'{R}/verification_report.csv', index=False)
txt = rep.to_string(index=False) + f"\n\nskipped cities: {', '.join(a.skip_city) or 'none'}; tolerances rtol={a.rtol}, atol={a.atol}\n"
txt += f"{(rep.status == 'match').sum()} match, {(rep.status == 'DIFFERS').sum()} differ, {(rep.status == 'MISSING').sum()} missing, {(rep.status.isin(['figure', 'NOT COMPARED'])).sum()} to check by eye or not compared\n"
open(f'{R}/verification_report.txt', 'w').write(txt); print(txt)
sys.exit(0 if not rep.status.isin(['DIFFERS', 'MISSING']).any() else 1)

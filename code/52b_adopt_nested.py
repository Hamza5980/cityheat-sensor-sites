#!/usr/bin/env python3
"""52b_adopt_nested.py - settings v13 addendum 7: adopt the nested-selection results as the primary results.
Copies results/v13/nested/{P1_choices,P1_P2,P4,C4}_nested.csv into results/v13/stats/ in the stats layout, and builds
stats/bootstrap_<City>.csv (nested P1, P2, P4 rows from nested/bootstrap_<City>.csv plus the unchanged P3 rows) and
stats/bootstrap_all.csv (European cities as above, US rows unchanged). The pre-nested files are kept in
results/v13/_superseded/stats_pre_nested_2026-12-19/ (written once, never overwritten).
Order: 52_nested_selection.py summary -> 45_bootstrap_primary.py <EU city> nested (each) -> this script -> 46_sensors_saved.py summary.
  python3 code/52b_adopt_nested.py [--check]     (--check: build into a temporary folder and compare with results/v13/stats)"""
import os, sys, glob, shutil, tempfile
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'v13')
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']
ST, NE, SU = os.path.join(R, 'stats'), os.path.join(R, 'nested'), os.path.join(R, '_superseded', 'stats_pre_nested_2026-12-19')
check = '--check' in sys.argv; OUT = tempfile.mkdtemp() if check else ST
if not check and not os.path.isdir(SU):
    os.makedirs(SU)
    for f in ['P1_choices', 'P1_P2', 'P4', 'C4', 'C5_skill', 'bootstrap_all'] + [f'bootstrap_{c}' for c in EU]: shutil.copy2(os.path.join(ST, f + '.csv'), SU)
pd.read_csv(os.path.join(NE, 'P1_choices_nested.csv')).to_csv(os.path.join(OUT, 'P1_choices.csv'), index=False)
P = pd.read_csv(os.path.join(NE, 'P1_P2_nested.csv'))
P.insert(2, 'design', 'map-based, nested LOCO best free source, pattern_spread'); P.insert(3, 'comparator', np.where(P.contrast == 'P1', 'random, plain IDW', '7-night campaign design'))
P.to_csv(os.path.join(OUT, 'P1_P2.csv'), index=False)
for f in ('P4', 'C4'): pd.read_csv(os.path.join(NE, f'{f}_nested.csv')).to_csv(os.path.join(OUT, f'{f}.csv'), index=False)
old_all = pd.read_csv(os.path.join(SU, 'bootstrap_all.csv')); parts = []
for c in EU:
    b = pd.concat([pd.read_csv(os.path.join(NE, f'bootstrap_{c}.csv')), old_all[(old_all.city == c) & (old_all.contrast == 'P3')]])
    b = b.sort_values(['contrast', 'k']).reset_index(drop=True); b.to_csv(os.path.join(OUT, f'bootstrap_{c}.csv'), index=False); parts.append(b)
pd.concat(parts + [old_all[~old_all.city.isin(EU)]]).to_csv(os.path.join(OUT, 'bootstrap_all.csv'), index=False)
if check:
    bad = 0
    for f in ['P1_choices', 'P1_P2', 'P4', 'C4', 'bootstrap_all'] + [f'bootstrap_{c}' for c in EU]:
        a, b = pd.read_csv(os.path.join(OUT, f + '.csv')), pd.read_csv(os.path.join(ST, f + '.csv'))
        keys = [c for c in ['city', 'contrast', 'k'] if c in a.columns]; a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
        num = a.select_dtypes('number').columns; same = a.shape == b.shape and list(a.columns) == list(b.columns) and np.allclose(a[num].values, b[num].values, equal_nan=True) and (a.drop(columns=num).astype(str).values == b.drop(columns=num).astype(str).values).all()
        bad += not same; print(f, 'identical' if same else 'DIFFERS')
    print('check:', 'all identical' if not bad else f'{bad} files differ'); shutil.rmtree(OUT)
else: print('nested results adopted into', ST)

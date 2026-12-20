#!/usr/bin/env python3
"""48_source_sensitivity.py - settings v13 sensitivities that are 'reported whatever the outcome':
composite_sensitivity (Landsat and MODIS composites from years before the test year) and addendum 2 (MODIS with the
original good-quality-only rule, and with every produced pixel). Each alternative map replaces its main version as a
pattern source; designs as A1 (pattern_strata, pattern_spread under plain IDW) and A3 (pattern_spread, map-based).
Output: results/v13/sensitivity/source_sensitivity.csv
Run from the 'City Heat' folder:  python3 code/48_source_sensitivity.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L
OUT = os.path.join(L.ROOT, 'results', 'v13', 'sensitivity'); os.makedirs(OUT, exist_ok=True); rows = []
ALT = {'landsat_day': ['landsat_day_prior'], 'modis_night': ['modis_night_prior', 'modis_night_strict', 'modis_night_produced']}
for city in L.EU_TEST + ['Madison', 'TwinCities']:
    d = L.design(city); Xt, w, nid_t = d['Xt'], d['w'], d['nid_t']
    for main, alts in ALT.items():
        for src in [main] + alts:
            if src not in d['free']: continue
            P = d['free'][src]
            for k in [k for k in [2, 4, 8, 16] if k in d['KS']]:
                for rule in ('pattern_strata', 'pattern_spread'):
                    S = L.rule_pattern_strata(P, k) if rule == 'pattern_strata' else L.rule_pattern_spread(P, k)
                    rows.append(dict(city=city, family='A1', main=main, source=src, siting=rule, recon='idw', k=k, rmse=ch.score(ch.idw_resid(Xt, w, S))))
                S = L.rule_pattern_spread(P, k)
                rows.append(dict(city=city, family='A3', main=main, source=src, siting='pattern_spread', recon='pattern', k=k, rmse=ch.score(L.pattern_resid(Xt, nid_t, P, S))))
    print(city, flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'source_sensitivity.csv'), index=False)
m = R.merge(R[R.source == R.main][['city', 'family', 'main', 'siting', 'recon', 'k', 'rmse']], on=['city', 'family', 'main', 'siting', 'recon', 'k'], suffixes=('', '_main'))
m = m[m.source != m.main]; m['diff'] = m.rmse - m.rmse_main
print(m.groupby(['source', 'family', 'siting', 'k'])['diff'].agg(['mean', 'min', 'max', lambda s: int((s < 0).sum()), 'size']).round(3).to_string())

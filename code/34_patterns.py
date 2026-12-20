#!/usr/bin/env python3
"""34_patterns.py - settings v13 pattern sources that use no local reading (addendum 3), per test city.
lc_regression and free_regression are trained leave-one-city-out on the other FAIRUrbTemp cities (all twelve for
Madison and the Twin Cities). Also writes the test-period static pattern, which is used for evaluation only.
Output: results/v13/patterns/patterns_<City>.csv (candidate ids and pattern values, no coordinates), models_<City>.json.

Run from the 'City Heat' folder:  python3 code/34_patterns.py [City ...]
"""
import os, sys, json, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

OUT = os.path.join(L.ROOT, 'results', 'v13', 'patterns'); os.makedirs(OUT, exist_ok=True)
cities = sys.argv[1:] or L.EU_TEST
T_all = L.training_table(L.EU_ALL)
for city in cities:
    d = L.design(city); T = T_all[T_all.city != city]
    S = L.nodata_sources(d, T)
    P = pd.DataFrame(S, index=d['W'].columns); P['pattern_test_EVAL_ONLY'] = d['pattern_test']; P.index.name = 'station_id'
    P.to_csv(os.path.join(OUT, f'patterns_{city}.csv'))
    models = {}
    for name, cols in (('lc_regression', L.LC_COLS), ('free_regression', L.FREE_COLS)):
        m = L.fit_regression(T, cols); models[name] = dict(n_rows=m['n_rows'], cities=m['cities'], intercept=float(m['b'][0]),
                                                            coef_standardised=dict(zip(cols, [float(x) for x in m['b'][1:]])))
    json.dump(dict(city=city, settings='v13 pattern_sources with addendum 3', made=dt.datetime.now().isoformat(timespec='seconds'),
                   n_candidates=int(d['N']), sources=list(S), models=models), open(os.path.join(OUT, f'models_{city}.json'), 'w'), indent=1)
    print(city, d['N'], 'candidates;', ', '.join(f'{k}' for k in S), flush=True)

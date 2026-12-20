#!/usr/bin/env python3
"""35_map_agreement.py - settings v13 explanation C2: Spearman, R-squared and Kendall tau-b between each pattern source
(no local data) and the test-period static pattern, per city; descriptive, no city-level inference.
R-squared = squared Pearson correlation. Output: results/v13/explanation/map_agreement.csv
Run from the 'City Heat' folder:  python3 code/35_map_agreement.py
"""
import os, sys, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau, pearsonr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13lib as L
OUT = os.path.join(L.ROOT, 'results', 'v13', 'explanation'); os.makedirs(OUT, exist_ok=True); rows = []
for city in L.EU_TEST:
    P = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'patterns', f'patterns_{city}.csv'), index_col=0); y = P.pop('pattern_test_EVAL_ONLY')
    for src in P.columns:
        ok = P[src].notna() & y.notna()
        rows.append(dict(city=city, source=src, n=int(ok.sum()), spearman=spearmanr(P[src][ok], y[ok])[0],
                         r2=pearsonr(P[src][ok], y[ok])[0] ** 2 * np.sign(pearsonr(P[src][ok], y[ok])[0]), kendall_tau_b=kendalltau(P[src][ok], y[ok])[0],
                         pattern_sd_K=float(y[ok].std(ddof=0))))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'map_agreement.csv'), index=False)
print(R.pivot(index='city', columns='source', values='spearman').round(2).to_string())
print('\nsigned R2 (sign of the correlation kept):'); print(R.pivot(index='city', columns='source', values='r2').round(2).to_string())
print('\npattern SD (K):', R.drop_duplicates('city').set_index('city').pattern_sd_K.round(2).to_dict())

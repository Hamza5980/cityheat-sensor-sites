#!/usr/bin/env python3
"""70_addendum11.py - settings v13 addendum 11 (config/settings_v13_addendum11_2026-12-31.json): a POST HOC record of two
summaries of the saved addendum 10 outputs, first computed in an outside pre-submission check (not journal peer review). No new run of any design.
H1  climate-zone strata with IDW plus 7-night offsets against the 7-night campaign design (same reconstruction), per city and k
H2  Spearman of offset gain at k = 8 and of static share with test-period wind, leaving out one city at a time and without Birmingham
Output: results/v13/addendum11/H1_lcz_calibrated.csv, H1_summary.csv, H2_wind_loo.csv
Run from the 'City Heat' folder after 68_addendum10.py:  python3 code/70_addendum11.py"""
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A10 = os.path.join(ROOT, 'results', 'v13', 'addendum10'); OUT = os.path.join(ROOT, 'results', 'v13', 'addendum11'); os.makedirs(OUT, exist_ok=True)
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']; US = ['Madison', 'TwinCities']
E = pd.concat([pd.read_csv(os.path.join(A10, f'E1_{c}.csv')) for c in EU + US])
z = E[E.contrast == 'Z_offsets'][['city', 'k', 'design']].rename(columns={'design': 'lcz_offsets'})
c = E[E.contrast == 'Z3'][['city', 'k', 'comparator']].rename(columns={'comparator': 'campaign_design'})
H = z.merge(c, on=['city', 'k']); H['diff_campaign_minus_lcz'] = H.campaign_design - H.lcz_offsets; H['campaign_better'] = H.diff_campaign_minus_lcz < 0
H.to_csv(os.path.join(OUT, 'H1_lcz_calibrated.csv'), index=False)
S = []
for grp, cities in (('Europe', EU), ('US', US)):
    for k in (2, 4, 8, 16):
        h = H[(H.k == k) & H.city.isin(cities)]
        S.append(dict(group=grp, k=k, n_cities=len(h), campaign_better=int(h.campaign_better.sum()), median_ratio_lcz_to_campaign=float((h.lcz_offsets / h.campaign_design).median())))
S = pd.DataFrame(S); S.to_csv(os.path.join(OUT, 'H1_summary.csv'), index=False); print(S.round(3).to_string(index=False))
W = pd.read_csv(os.path.join(A10, 'E4_weather.csv')).set_index('city'); rows = []
for y in ('offset_gain_k8', 'static_share'):
    rows.append(dict(y=y, left_out='none', n=len(W), spearman=float(spearmanr(W.wind_test, W[y])[0])))
    for cc in W.index:
        V = W.drop(cc); rows.append(dict(y=y, left_out=cc, n=len(V), spearman=float(spearmanr(V.wind_test, V[y])[0])))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'H2_wind_loo.csv'), index=False)
for y in ('offset_gain_k8', 'static_share'):
    r = R[(R.y == y) & (R.left_out != 'none')]
    print(y, 'all', round(R[(R.y == y) & (R.left_out == 'none')].spearman.iloc[0], 3), 'without Birmingham', round(r[r.left_out == 'Birmingham'].spearman.iloc[0], 3),
          'leave-one-out range', round(r.spearman.min(), 3), round(r.spearman.max(), 3))

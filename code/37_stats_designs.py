#!/usr/bin/env python3
"""37_stats_designs.py - settings v13 statistics for families F1 and F2 and primary contrasts P1 and P2
(from results/v13/designs/designs_<City>.csv; nine European test cities; k = 2, 4, 8, 16).
Per k: two-sided sign test over cities on per-city mean errors (ties dropped), Wilcoxon signed-rank as secondary;
Holm adjustment within each family, reported beside the raw p.
  F1: each A1 free-map rule (source x rule, plain IDW) against random siting with plain IDW
  F2: map-based mapping, each pattern source with pattern_spread siting, against random/plain IDW and against the
      7-night campaign design (greedy IDW sites plus offsets from the same campaign)
  P1: map-based mapping with the leave-one-city-out best free source (addendum 3) and pattern_spread, against random/IDW
  P2: the same design against the 7-night campaign design
Day-block bootstrap intervals for P1/P2 come from a separate script.
Output: results/v13/stats/F1.csv, F2.csv, P1_P2.csv, P1_choices.csv
Run from the 'City Heat' folder:  python3 code/37_stats_designs.py
"""
import os, sys, glob
import numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13lib as L
OUT = os.path.join(L.ROOT, 'results', 'v13', 'stats'); os.makedirs(OUT, exist_ok=True)
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(L.ROOT, 'results', 'v13', 'designs', 'designs_*.csv')))])
D = D[D.city.isin(L.EU_TEST)]; KT = [2, 4, 8, 16]
NODATA = ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'urbclim', 'fused']
def sel(f, s, si, r): return D[(D.family == f) & (D.source == s) & (D.siting == si) & (D.recon == r)].set_index(['city', 'k']).rmse
RAND = sel('comparator', 'none', 'random', 'idw'); CAMP = sel('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own')
def test(a, b):
    """a, b: per-city errors; negative difference = a better"""
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna(); dlt = j.a - j.b; nz = dlt[dlt != 0]
    better = int((nz < 0).sum()); p = binomtest(better, len(nz), 0.5).pvalue if len(nz) else np.nan
    try: pw = wilcoxon(dlt).pvalue if (dlt != 0).sum() >= 1 else np.nan
    except ValueError: pw = np.nan
    return dict(n_cities=len(j), n_better=better, n_worse=int((nz > 0).sum()), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff_K=float(dlt.mean()), median_ratio=float((j.a / j.b).median()), p_sign=p, p_wilcoxon=pw)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = (~np.isnan(p)).sum(); adj = np.full(len(p), np.nan); run = 0.0
    for rank, i in enumerate([i for i in o if not np.isnan(p[i])]):
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    return adj
rows = []
for src in NODATA:
    for rule in ('pattern_strata', 'pattern_spread', 'pattern_greedy_idw'):
        a = sel('A1', src, rule, 'idw')
        if a.empty: continue
        for k in KT: rows.append(dict(family='F1', source=src, rule=rule, k=k, comparator='random, plain IDW', **test(a.xs(k, level='k'), RAND.xs(k, level='k'))))
F1 = pd.DataFrame(rows); F1['p_sign_holm'] = holm(F1.p_sign); F1.to_csv(os.path.join(OUT, 'F1.csv'), index=False)
rows = []
srcs = [s for s in NODATA + ['campaign_1', 'campaign_7', 'campaign_30', 'partial_campaign_10', 'partial_campaign_20', 'partial_campaign_40'] if (D.source == s).any()]
for src in srcs:
    a = sel('A3', src, 'pattern_spread', 'pattern')
    for k in KT:
        ak = a.xs(k, level='k') if k in a.index.get_level_values('k') else pd.Series(dtype=float)
        if ak.empty: continue
        rows.append(dict(family='F2', source=src, rule='pattern_spread', k=k, comparator='random, plain IDW', **test(ak, RAND.xs(k, level='k'))))
        rows.append(dict(family='F2', source=src, rule='pattern_spread', k=k, comparator='7-night campaign design', **test(ak, CAMP.xs(k, level='k'))))
F2 = pd.DataFrame(rows); F2['p_sign_holm'] = holm(F2.p_sign); F2.to_csv(os.path.join(OUT, 'F2.csv'), index=False)
# P1 / P2: leave-one-city-out best free source with pattern_spread
A3s = D[(D.family == 'A3') & (D.siting == 'pattern_spread') & (D.recon == 'pattern') & D.source.isin(NODATA)]
choice, p1 = [], {}
for k in KT:
    v = A3s[A3s.k == k].pivot(index='city', columns='source', values='rmse')
    for city in L.EU_TEST:
        if city not in v.index: continue
        others = v.drop(index=city); means = others.mean()           # mean over the other cities that have the source
        order = sorted([s for s in NODATA if s in means.index and np.isfinite(means[s])], key=lambda s: (means[s], NODATA.index(s)))
        pick = next(s for s in order if np.isfinite(v.loc[city, s]))
        choice.append(dict(k=k, city=city, chosen=pick, first_choice=order[0], other_city_mean_rmse=float(means[pick]), rmse=float(v.loc[city, pick])))
        p1[(city, k)] = float(v.loc[city, pick])
C = pd.DataFrame(choice); C.to_csv(os.path.join(OUT, 'P1_choices.csv'), index=False)
P = pd.Series(p1); P.index.names = ['city', 'k']; rows = []
for k in KT:
    rows.append(dict(contrast='P1', k=k, design='map-based, LOCO best free source, pattern_spread', comparator='random, plain IDW', **test(P.xs(k, level='k'), RAND.xs(k, level='k'))))
    rows.append(dict(contrast='P2', k=k, design='map-based, LOCO best free source, pattern_spread', comparator='7-night campaign design', **test(P.xs(k, level='k'), CAMP.xs(k, level='k'))))
PP = pd.DataFrame(rows); PP.to_csv(os.path.join(OUT, 'P1_P2.csv'), index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20)
print('P1/P2'); print(PP[['contrast', 'k', 'n_cities', 'n_better', 'n_worse', 'mean_a', 'mean_b', 'median_ratio', 'p_sign', 'p_wilcoxon']].round(3).to_string(index=False))
print('\nLOCO choices:'); print(C.pivot(index='city', columns='k', values='chosen').to_string())
print('\nF1 (A1 free-map siting vs random, plain IDW): better/worse cities, median ratio, Holm p')
print(F1.assign(cell=lambda x: x.n_better.astype(str) + '/' + x.n_worse.astype(str) + ' r' + x.median_ratio.round(2).astype(str) + ' p' + x.p_sign_holm.round(2).astype(str)).pivot(index=['source', 'rule'], columns='k', values='cell').to_string())
print('\nF2 (map-based, pattern_spread): vs random IDW | vs 7-night campaign design')
for comp in ['random, plain IDW', '7-night campaign design']:
    print('  vs', comp); print(F2[F2.comparator == comp].assign(cell=lambda x: x.n_better.astype(str) + '/' + x.n_worse.astype(str) + ' r' + x.median_ratio.round(2).astype(str) + ' p' + x.p_sign_holm.round(2).astype(str)).pivot(index='source', columns='k', values='cell').to_string())

"""08_multicity_summary.py - per-city tables and cross-city statistics (the city is the unit of analysis).
Usage: python3 08_multicity_summary.py <multicity_dir>
Primary set = test cities with >= 20 candidates and usable coordinates. Amsterdam (coordinates rounded to ~1 km) and
Rennes (< 20 candidates in summer) are reported separately and are not in the tests."""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
out = sys.argv[1]; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, 'scores_*.csv'))], ignore_index=True)
M = {os.path.basename(f)[5:-5]: json.load(open(f)) for f in glob.glob(os.path.join(out, 'meta_*.json'))}
meta = pd.DataFrame([m['meta'] for m in M.values()]).set_index('city')
PRIMARY = [c for c in meta.index if meta.n_candidates[c] >= 20 and c not in ('Rennes', 'Berlin', 'Ghent')]
PRIMARY = sorted(PRIMARY, key=lambda c: -meta.n_candidates[c]); print('primary cities:', PRIMARY)
G = S.groupby(['city', 'rule', 'k'])[['rmse_idw', 'gap', 'rmse_offset_7n', 'rmse_offset_own']].mean().reset_index()
ORDER = ['random', 'maximum spread', 'land-cover strata', 'edge rule', 'map clusters', 'climate-zone strata', 'learned value', '1-night campaign', '7-night campaign',
         '30-night campaign', 'same-season history', 'greedy on test period']
# ---- table 1: city overview and sensors needed
t1 = meta.loc[PRIMARY + [c for c in ['Rennes'] if c in meta.index], ['year', 'n_candidates', 'full_rmse_idw', 'full_rmse_offset_7n']].round(3)
need = pd.DataFrame({c: M[c]['meta']['sensors_needed'] for c in t1.index}).T
t1 = t1.join(need[['ceiling', 'campaign_30', 'campaign_7', 'campaign_1', 'max_spread', 'random_mean']].add_prefix('need_')); print(t1.to_string())
t1.to_csv(os.path.join(out, 'table_city_overview.csv'))
# ---- table 2: gap to ceiling by rule and k, per city, and mean
P = G[G.city.isin(PRIMARY)]
gap = P.pivot_table(index=['rule', 'city'], columns='k', values='gap'); gap.to_csv(os.path.join(out, 'table_gap_by_city.csv'))
mg = P.groupby(['rule', 'k']).gap.agg(['mean', 'count']).unstack('k'); mean_gap = mg['mean'].reindex(ORDER).round(3); n_c = mg['count'].reindex(ORDER)
print('\nMEAN GAP TO CEILING (K) across primary cities'); print(mean_gap.to_string()); print('cities per cell'); print(n_c.iloc[:1].to_string())
mean_gap.to_csv(os.path.join(out, 'table_mean_gap.csv'))
# ---- tests: wins across cities
def test(a, b, k):
    x = P[(P.rule == a) & (P.k == k)].set_index('city').rmse_idw; y = P[(P.rule == b) & (P.k == k)].set_index('city').rmse_idw; j = x.index.intersection(y.index)
    dlt = (x[j] - y[j]); wins = int((dlt < 0).sum()); n = int((dlt != 0).sum())
    return dict(a=a, b=b, k=k, n_cities=len(j), a_wins=wins, sign_p=round(binomtest(wins, n, 0.5).pvalue, 3) if n else np.nan,
                wilcoxon_p=round(wilcoxon(dlt).pvalue, 3) if n >= 6 else np.nan, mean_diff_K=round(float(dlt.mean()), 3))
T = []
for k in [2, 4, 8, 16, 32]:
    for a in ['maximum spread', 'land-cover strata', 'edge rule', 'map clusters', 'climate-zone strata', 'learned value', '1-night campaign', '7-night campaign', '30-night campaign', 'same-season history']:
        T.append(test(a, 'random', k))
    for a, b in [('7-night campaign', 'maximum spread'), ('7-night campaign', '1-night campaign'), ('30-night campaign', '7-night campaign'), ('learned value', 'maximum spread')]:
        T.append(test(a, b, k))
T = pd.DataFrame(T); T.to_csv(os.path.join(out, 'table_tests.csv'), index=False)
print('\nWINS OF a OVER b (lower night RMSE), cities as units'); print(T.pivot_table(index=['a', 'b'], columns='k', values='a_wins').astype(int).to_string())
print('n cities per k:', T.groupby('k').n_cities.max().to_dict())
print('sign-test p'); print(T.pivot_table(index=['a', 'b'], columns='k', values='sign_p').to_string())
print('mean difference a - b (K)'); print(T.pivot_table(index=['a', 'b'], columns='k', values='mean_diff_K').to_string())
# ---- calibration: offsets
o = P.assign(off=P.rmse_offset_own.fillna(P.rmse_offset_7n)).groupby(['rule', 'k']).off.mean().unstack('k').reindex(ORDER).round(3)
print('\nMEAN NIGHT RMSE WITH STATION OFFSETS (K)'); print(o.to_string()); o.to_csv(os.path.join(out, 'table_mean_offset_rmse.csv'))
i = P.groupby(['rule', 'k']).rmse_idw.mean().unstack('k').reindex(ORDER).round(3); print('\nMEAN NIGHT RMSE, IDW (K)'); print(i.to_string()); i.to_csv(os.path.join(out, 'table_mean_idw_rmse.csv'))
L = pd.read_csv(os.path.join(out, 'scores_learned.csv')).groupby('city').spearman_pred_vs_true.first().round(2); print('\nlearned rule, rank correlation predicted vs true usefulness:', L.to_dict())

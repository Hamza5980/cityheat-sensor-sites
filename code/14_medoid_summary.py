"""14_medoid_summary.py - temperature-medoid rule against random choice and against the error-minimising campaign choice.
Usage: python3 14_medoid_summary.py <multicity_dir>. The city is the unit of analysis (primary cities as in 08)."""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
out = sys.argv[1]; pd.set_option('display.width', 250)
M = {os.path.basename(f)[5:-5]: json.load(open(f))['meta'] for f in glob.glob(os.path.join(out, 'meta_*.json'))}
PRIMARY = [c for c in M if M[c]['n_candidates'] >= 20 and c not in ('Rennes', 'Berlin', 'Ghent')]
S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, 'secondary_*.csv')) + glob.glob(os.path.join(out, 'medoid_*.csv'))], ignore_index=True)
MEAS = ['rmse', 'mae', 'overlap', 'tail95', 'rmse_off', 'overlap_off']
G = S[S.city.isin(PRIMARY)].groupby(['city', 'rule', 'k'])[MEAS].mean().reset_index()
RULES = ['random', '1-night medoids', '7-night medoids', '30-night medoids', '1-night campaign', '7-night campaign', '30-night campaign', 'greedy on test period']
for m in MEAS:
    t = G[G.rule.isin(RULES)].groupby(['rule', 'k'])[m].mean().unstack('k').reindex(RULES).round(3); print('\nMEAN', m); print(t.to_string()); t.to_csv(os.path.join(out, f'table_medoid_{m}.csv'))
def test(a, b, k, m):
    x = G[(G.rule == a) & (G.k == k)].set_index('city')[m]; y = G[(G.rule == b) & (G.k == k)].set_index('city')[m]; j = x.index.intersection(y.index)
    dlt = (x[j] - y[j]) * (-1 if m.startswith('overlap') else 1); wins = int((dlt < 0).sum()); n = int((dlt != 0).sum())
    return dict(measure=m, a=a, b=b, k=k, n_cities=len(j), a_wins=wins, sign_p=round(binomtest(wins, n, 0.5).pvalue, 3) if n else np.nan,
                wilcoxon_p=round(wilcoxon(dlt).pvalue, 3) if n >= 6 else np.nan, mean_diff=round(float((x[j] - y[j]).mean()), 3))
T = pd.DataFrame([test(f'{dd}-night medoids', b, k, m) for k in [2, 4, 8, 16, 32] for m in ['rmse', 'overlap', 'rmse_off', 'overlap_off'] for dd in [1, 7, 30]
                  for b in ['random', f'{dd}-night campaign']])
T.to_csv(os.path.join(out, 'table_medoid_tests.csv'), index=False)
for m in ['rmse', 'overlap', 'rmse_off', 'overlap_off']:
    q = T[T.measure == m]; print('\nWINS OF MEDOIDS,', m); print(q.pivot_table(index=['a', 'b'], columns='k', values='a_wins').astype(int).to_string())
    print('mean difference a - b'); print(q.pivot_table(index=['a', 'b'], columns='k', values='mean_diff').to_string())
print('\nper-city night RMSE at k=8'); print(G[(G.k == 8) & G.rule.isin(['random', '7-night medoids', '7-night campaign'])].pivot_table(index='rule', columns='city', values='rmse').round(3).to_string())
print('\nper-city night RMSE at k=2'); print(G[(G.k == 2) & G.rule.isin(['random', '7-night medoids', '7-night campaign', '30-night medoids'])].pivot_table(index='rule', columns='city', values='rmse').round(3).to_string())

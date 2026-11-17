"""12_secondary_summary.py - tables and cross-city tests for the secondary measures, and the paired test of
same-season history against campaigns. Usage: python3 12_secondary_summary.py <multicity_dir>
The city is the unit of analysis; primary cities as in 08_multicity_summary.py."""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
out = sys.argv[1]; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, 'secondary_*.csv'))], ignore_index=True)
M = {os.path.basename(f)[5:-5]: json.load(open(f))['meta'] for f in glob.glob(os.path.join(out, 'meta_*.json'))}
PRIMARY = sorted([c for c in M if M[c]['n_candidates'] >= 20 and c not in ('Rennes', 'Berlin', 'Ghent')], key=lambda c: -M[c]['n_candidates'])
MEAS = ['rmse', 'mae', 'overlap', 'tail95', 'rmse_off', 'mae_off', 'overlap_off', 'tail95_off']
G = S.groupby(['city', 'rule', 'k'])[MEAS].mean().reset_index(); P = G[G.city.isin(PRIMARY)]
# cross-check against the main scores
O = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, 'scores_*.csv'))], ignore_index=True).groupby(['city', 'rule', 'k']).rmse_idw.mean()
chk = P.set_index(['city', 'rule', 'k']).rmse.sub(O).dropna(); print('rmse check against main scores: n', len(chk), 'max abs diff', float(chk.abs().max()))
ORDER = ['random', 'maximum spread', 'land-cover strata', 'edge rule', 'map clusters', 'climate-zone strata', 'learned value', '1-night campaign', '7-night campaign',
         '30-night campaign', 'same-season history', 'greedy on test period']
R = P[P.rule != 'full network']
for m in MEAS:
    t = R.groupby(['rule', 'k'])[m].mean().unstack('k').reindex(ORDER).round(3); print('\nMEAN', m, 'across primary cities'); print(t.to_string())
    t.to_csv(os.path.join(out, f'table_secondary_{m}.csv'))
full = P[P.rule == 'full network'].set_index('city')[MEAS].round(3); print('\nFULL NETWORK'); print(full.to_string()); full.to_csv(os.path.join(out, 'table_secondary_full_network.csv'))
print('\nper-city overlap, k=8'); print(R[R.k == 8].pivot_table(index='rule', columns='city', values='overlap').reindex(ORDER).round(2).to_string())
print('\nper-city overlap with offsets, k=8'); print(R[R.k == 8].pivot_table(index='rule', columns='city', values='overlap_off').reindex(ORDER).round(2).to_string())
def test(a, b, k, m, higher=False):
    x = R[(R.rule == a) & (R.k == k)].set_index('city')[m]; y = R[(R.rule == b) & (R.k == k)].set_index('city')[m]; j = x.index.intersection(y.index)
    dlt = (x[j] - y[j]) * (-1 if higher else 1); wins = int((dlt < 0).sum()); n = int((dlt != 0).sum())
    return dict(measure=m, a=a, b=b, k=k, n_cities=len(j), a_wins=wins, sign_p=round(binomtest(wins, n, 0.5).pvalue, 3) if n else np.nan,
                wilcoxon_p=round(wilcoxon(dlt).pvalue, 3) if n >= 6 else np.nan, mean_diff=round(float((x[j] - y[j]).mean()), 3))
T = []
for k in [2, 4, 8, 16, 32]:
    for m in ['mae', 'overlap', 'tail95']:
        for a in ['maximum spread', 'land-cover strata', 'edge rule', 'map clusters', 'climate-zone strata', 'learned value', '1-night campaign', '7-night campaign', '30-night campaign', 'same-season history']:
            T.append(test(a, 'random', k, m, m == 'overlap'))
    for b in ['7-night campaign', '30-night campaign', '1-night campaign']:
        T.append(test('same-season history', b, k, 'rmse'))
T = pd.DataFrame(T); T.to_csv(os.path.join(out, 'table_secondary_tests.csv'), index=False)
for m in ['mae', 'overlap', 'tail95']:
    print('\nWINS OVER RANDOM,', m); print(T[(T.measure == m) & (T.b == 'random')].pivot_table(index='a', columns='k', values='a_wins').astype(int).reindex(ORDER[1:11]).to_string())
H = T[T.a == 'same-season history']; H = H[H.b != 'random']; print('\nSAME-SEASON HISTORY vs CAMPAIGNS (night RMSE, paired cities)'); print(H[['b', 'k', 'n_cities', 'a_wins', 'sign_p', 'wilcoxon_p', 'mean_diff']].to_string(index=False))
# ---- with station offsets: does site choice still matter, and does calibration help each measure?
T2 = []
for k in [2, 4, 8, 16, 32]:
    for m in ['rmse_off', 'mae_off', 'overlap_off', 'tail95_off']:
        for a in ['7-night campaign', '30-night campaign', 'same-season history']: T2.append(test(a, 'random', k, m, m == 'overlap_off'))
    for rule in ['random', '7-night campaign']:
        for m in ['rmse', 'mae', 'overlap', 'tail95']:
            x = R[(R.rule == rule) & (R.k == k)].set_index('city'); dlt = (x[m + '_off'] - x[m]) * (-1 if m == 'overlap' else 1); wins = int((dlt < 0).sum())
            T2.append(dict(measure=m, a=rule + ' with offsets', b=rule + ' plain', k=k, n_cities=len(x), a_wins=wins, sign_p=round(binomtest(wins, len(x), 0.5).pvalue, 3),
                           wilcoxon_p=np.nan, mean_diff=round(float((x[m + '_off'] - x[m]).mean()), 3)))
T2 = pd.DataFrame(T2); T2.to_csv(os.path.join(out, 'table_secondary_tests_offsets.csv'), index=False)
print('\nWITH OFFSETS: wins over random with offsets'); print(T2[T2.b == 'random'].pivot_table(index=['measure', 'a'], columns='k', values='a_wins').astype(int).to_string())
print('mean difference'); print(T2[T2.b == 'random'].pivot_table(index=['measure', 'a'], columns='k', values='mean_diff').to_string())
print('\nOFFSETS vs PLAIN, same sites: cities where offsets are better'); print(T2[T2.b.str.endswith('plain')].pivot_table(index=['a', 'measure'], columns='k', values='a_wins').astype(int).to_string())
print('mean difference'); print(T2[T2.b.str.endswith('plain')].pivot_table(index=['a', 'measure'], columns='k', values='mean_diff').to_string())
for m in ['overlap', 'overlap_off']:
    q = R[R.rule.isin(['random', '7-night campaign'])].pivot_table(index=['rule', 'k'], columns='city', values=m); print('\nrange across cities,', m); print(pd.DataFrame({'min': q.min(1), 'max': q.max(1)}).round(2).to_string())

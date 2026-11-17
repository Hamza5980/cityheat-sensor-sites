"""18_ridge_selection_summary.py - tables for 17_ridge_selection.py. Usage: python3 18_ridge_selection_summary.py <multicity_dir> [<base_dir>]
<base_dir> (default: <multicity_dir>) holds meta_*.json and review_ridge_*.csv; settings v12 keeps them in results/multicity_v11 and the ridge selections in results/multicity_v12_ridge."""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
out = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else out; pd.set_option('display.width', 250); KS = [2, 4, 8, 16]
M = {os.path.basename(f)[5:-5]: json.load(open(f))['meta'] for f in glob.glob(os.path.join(base, 'meta_*.json'))}
PRIMARY = sorted([c for c in M if M[c]['n_candidates'] >= 20 and c not in ('Rennes', 'Berlin', 'Ghent')], key=lambda c: -M[c]['n_candidates'])
A = pd.concat([pd.read_csv(os.path.join(out, f'ridgesel_{c}.csv')) for c in PRIMARY]); R = pd.concat([pd.read_csv(os.path.join(base, f'review_ridge_{c}.csv')) for c in PRIMARY]); R = R[R.rule != 'full network']
G = pd.concat([A[['city', 'rule', 'k', 'rmse_ridge']], R[['city', 'rule', 'k', 'rmse_ridge']]]).groupby(['city', 'rule', 'k']).rmse_ridge.mean().unstack('rule'); G = G[G.index.get_level_values('k').isin(KS)]
RULES = ['random', 'maximum spread', 'land-cover strata', 'edge rule', 'map clusters', 'climate-zone strata', '7-night campaign', '7-night campaign, ridge-matched', 'greedy on test period', 'ridge greedy reference']
t = G[RULES].groupby('k').mean().T.round(3); print('MEAN NIGHT RMSE UNDER RIDGE (K)'); print(t.to_string()); t.to_csv(os.path.join(out, 'table_ridgesel_rmse.csv'))
gap = G[RULES].sub(G['ridge greedy reference'], axis=0).groupby('k').mean().T.round(3); print('\nMEAN GAP TO THE RIDGE GREEDY REFERENCE (K)'); print(gap.to_string()); gap.to_csv(os.path.join(out, 'table_ridgesel_gap.csv'))
def test(a, b):
    r = []
    for k in KS:
        dlt = (G[a] - G[b]).xs(k, level='k').dropna(); wn = int((dlt < 0).sum()); n = int((dlt != 0).sum())
        r.append(f"k={k}: {wn}/{len(dlt)} (sign p={binomtest(wn, n, 0.5).pvalue:.3f}, wilcoxon p={wilcoxon(dlt).pvalue:.3f}, diff {dlt.mean():+.3f})")
    return ' | '.join(r)
T = []
for a, b in [('7-night campaign, ridge-matched', 'random'), ('7-night campaign, ridge-matched', '7-night campaign'), ('7-night campaign, ridge-matched', 'maximum spread'), ('7-night campaign, ridge-matched', 'land-cover strata'),
             ('7-night campaign, ridge-matched', 'edge rule'), ('7-night campaign, ridge-matched', 'map clusters'), ('7-night campaign, ridge-matched', 'climate-zone strata'), ('7-night campaign', 'random')]:
    print(f'{a} vs {b}:', test(a, b))
    for k in KS:
        dlt = (G[a] - G[b]).xs(k, level='k').dropna(); T.append(dict(a=a, b=b, k=k, n=len(dlt), a_wins=int((dlt < 0).sum()), sign_p=round(binomtest(int((dlt < 0).sum()), int((dlt != 0).sum()), 0.5).pvalue, 3), mean_diff=round(float(dlt.mean()), 3)))
pd.DataFrame(T).to_csv(os.path.join(out, 'table_ridgesel_tests.csv'), index=False)
share = 1 - (G['7-night campaign, ridge-matched'] - G['ridge greedy reference']).groupby('k').mean() / (G['random'] - G['ridge greedy reference']).groupby('k').mean(); print('\nshare of the random gap (under ridge) removed by ridge-matched campaign choice:', share.round(2).to_dict()); share.round(3).rename('share_removed').to_csv(os.path.join(out, 'table_ridgesel_share.csv'))
print('\nper city, ridge-matched campaign minus random (K)'); print((G['7-night campaign, ridge-matched'] - G['random']).unstack('k').round(3).to_string())
# greedy start check (settings v10 folder only)
if not glob.glob(os.path.join(out, 'pairstart_*.csv')): sys.exit(0)
P = pd.concat([pd.read_csv(os.path.join(out, f'pairstart_{c}.csv')) for c in PRIMARY]); Gp = P.groupby(['selection', 'city', 'k'])[['rmse_standard', 'rmse_pairstart']].mean()
d = (Gp.rmse_pairstart - Gp.rmse_standard); print('\nGREEDY START: best-pair start minus standard start, IDW night RMSE (K), mean over cities'); print(d.groupby(['selection', 'k']).agg(['mean', 'min', 'max']).round(4).to_string())
print('share of selections whose first two sites are the best pair:', P[P.k == 2].groupby('selection').same_first_two.mean().round(2).to_dict())
d.groupby(['selection', 'k']).agg(['mean', 'min', 'max']).round(4).to_csv(os.path.join(out, 'table_pairstart.csv'))

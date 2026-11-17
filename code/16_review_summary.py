"""16_review_summary.py - tables for the review checks of 15_review_checks.py. Usage: python3 16_review_summary.py <multicity_dir>
The city is the unit of analysis (primary cities as in 08)."""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import binomtest
out = sys.argv[1]; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
M = {os.path.basename(f)[5:-5]: json.load(open(f))['meta'] for f in glob.glob(os.path.join(out, 'meta_*.json'))}
PRIMARY = sorted([c for c in M if M[c]['n_candidates'] >= 20 and c not in ('Rennes', 'Berlin', 'Ghent')], key=lambda c: -M[c]['n_candidates'])
SWISS = ['Zurich', 'Basel', 'Bern', 'Biel']; KS = [2, 4, 8, 16, 32]
S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, 'secondary_*.csv')) + glob.glob(os.path.join(out, 'medoid_*.csv'))], ignore_index=True)
G = S[S.city.isin(PRIMARY)].groupby(['city', 'rule', 'k']).rmse.mean().unstack('rule')
def wins(a, b, cities=PRIMARY, lower=True):
    r = []
    for k in KS:
        j = [c for c in cities if (c, k) in a.index and (c, k) in b.index and np.isfinite(a[(c, k)]) and np.isfinite(b[(c, k)])]
        dlt = np.array([a[(c, k)] - b[(c, k)] for c in j]); wn = int((dlt < 0).sum()) if lower else int((dlt > 0).sum())
        r.append(dict(k=k, n=len(j), wins=wn, p=round(binomtest(wn, int((dlt != 0).sum()), 0.5).pvalue, 3) if len(j) else np.nan, mean_diff=round(float(dlt.mean()), 3) if len(j) else np.nan))
    return pd.DataFrame(r).set_index('k')
fmt = lambda t: ' | '.join(f"k={k}: {int(t.wins[k])}/{int(t.n[k])} (p={t.p[k]}, diff {t.mean_diff[k]:+.3f})" for k in t.index)
# ---------------- 1. sensors needed, k >= 2
rows = []
for c in PRIMARY:
    r = json.load(open(os.path.join(out, f'review_need_{c}.json')))
    for t in ['0.1', '0.2', '0.3']:
        e = [x if x is not None else 99 for x in r['campaign_7_each'][t]]; dr = np.array([x if x is not None else 99 for x in r['random_draws'][t]]); mc = r['campaign_7_mean_curve'][t]
        rows.append(dict(city=c, tol=t, reference=r['reference'][t], c7_mean_curve=mc, c7_min=min(e), c7_median=float(np.median(e)), c7_max=max(e),
                         c7_share_within_mean_k=np.mean([x <= mc for x in e]) if mc else np.nan, c1_mean_curve=r['campaign_1_mean_curve'][t], c30_mean_curve=r['campaign_30_mean_curve'][t],
                         random_mean_curve=r['random_mean_curve'][t], random_median=float(np.median(dr)), random_p90=float(np.percentile(dr, 90)), random_share_not_reached=float((dr == 99).mean())))
Nd = pd.DataFrame(rows); Nd.to_csv(os.path.join(out, 'table_review_sensors_needed.csv'), index=False)
print('SENSORS NEEDED (k >= 2; 99 = not reached within 32 or the network size)'); print(Nd.to_string(index=False))
for t in ['0.1', '0.2', '0.3']:
    q = Nd[Nd.tol == t]; print(f'tolerance {t}: reference {q.reference.min()}-{q.reference.max()} (median {q.reference.median()}); 7-night mean curve {q.c7_mean_curve.min()}-{q.c7_mean_curve.max()} (median {q.c7_mean_curve.median()}); '
                               f'7-night worst campaign {q.c7_max.min()}-{q.c7_max.max()}; random mean curve {q.random_mean_curve.min()}-{q.random_mean_curve.max()} (median {q.random_mean_curve.median()}); random 90th pct {q.random_p90.min()}-{q.random_p90.max()}')
# ---------------- 2. matched campaign ends
Mt = pd.concat([pd.read_csv(os.path.join(out, f'review_matched_{c}.csv')) for c in PRIMARY]); Gm = Mt.groupby(['city', 'rule', 'k'])[['rmse', 'gap']].mean()
t = Gm.gap.groupby(['rule', 'k']).mean().unstack('k').round(3); print('\nMATCHED ENDS: mean gap to the greedy reference (K)'); print(t.to_string()); t.to_csv(os.path.join(out, 'table_review_matched_gap.csv'))
r = Gm.rmse.unstack('rule')
print('30 vs 7 nights, matched ends:', fmt(wins(r['30-night matched'], r['7-night matched']))); print('7 vs 1 nights, matched ends: ', fmt(wins(r['7-night matched'], r['1-night matched'])))
print('30 vs 7 nights, main design:  ', fmt(wins(G['30-night campaign'], G['7-night campaign'])))
# ---------------- 3. partial campaigns
P = pd.concat([pd.read_csv(os.path.join(out, f'review_partial_{c}.csv')) for c in PRIMARY]); Gp = P.groupby(['city', 'm', 'k'])[['rmse', 'gap']].mean()
print('\nPARTIAL CAMPAIGNS: mean gap (K) and cities'); tp = Gp.gap.groupby(['m', 'k']).agg(['mean', 'count']).unstack('k').round(3); print(tp.to_string()); tp.to_csv(os.path.join(out, 'table_review_partial_gap.csv'))
ref = (G['random'] - G['greedy on test period']).groupby('k').mean().round(3); print('for scale, random gap:', ref[KS].tolist(), ' full 7-night campaign gap:', (G['7-night campaign'] - G['greedy on test period']).groupby('k').mean().round(3)[KS].tolist())
for m in [10, 20, 40]:
    a = Gp.rmse.xs(m, level='m'); cities = sorted(set(a.index.get_level_values('city')))
    print(f'm={m} ({len(cities)} cities) vs random:', fmt(wins(a, G['random'], cities)))
    print(f'm={m} random gap in the same cities:', {k: round(float(np.mean([G["random"][(c, k)] - G["greedy on test period"][(c, k)] for c in cities if (c, k) in a.index])), 3) for k in KS if any((c, k) in a.index for c in cities)})
    print(f'm={m} full 7-night campaign vs partial:', fmt(wins(G['7-night campaign'], a, cities)))
# ---------------- 4. ridge reconstruction
R = pd.concat([pd.read_csv(os.path.join(out, f'review_ridge_{c}.csv')) for c in PRIMARY]); Gr = R[R.rule != 'full network'].groupby(['city', 'rule', 'k'])[['rmse_idw', 'rmse_offset', 'rmse_ridge']].mean()
ORDER = ['random', 'maximum spread', 'land-cover strata', 'edge rule', 'map clusters', 'climate-zone strata', '7-night campaign', 'greedy on test period']
for m in ['rmse_idw', 'rmse_offset', 'rmse_ridge']:
    t = Gr[m].groupby(['rule', 'k']).mean().unstack('k').reindex(ORDER).round(3); print('\nMEAN', m); print(t.to_string()); t.to_csv(os.path.join(out, f'table_review_{m}.csv'))
fu = R[R.rule == 'full network'].set_index('city')[['rmse_idw', 'rmse_offset', 'rmse_ridge']].round(3); print('\nFULL NETWORK'); print(fu.to_string()); print('mean', fu.mean().round(3).to_dict())
rr = Gr.rmse_ridge.unstack('rule')
for b in ORDER[:6]: print(f'RIDGE: 7-night campaign sites vs {b} sites:', fmt(wins(rr['7-night campaign'], rr[b])))
for b in ORDER[1:6]: print(f'RIDGE: {b} vs random:', fmt(wins(rr[b], rr['random'])))
for rule in ['random', '7-night campaign']:
    x = Gr.xs(rule, level='rule'); print(f'{rule} sites: ridge vs IDW+offset:', fmt(wins(x.rmse_ridge, x.rmse_offset)), ' || ridge vs plain IDW:', fmt(wins(x.rmse_ridge, x.rmse_idw)))
T = pd.DataFrame([dict(comparison=f'ridge: 7-night campaign vs {b}', **{f'k{k}': int(v) for k, v in wins(rr['7-night campaign'], rr[b]).wins.items()}) for b in ORDER[:6]]); T.to_csv(os.path.join(out, 'table_review_ridge_wins.csv'), index=False)
# ---------------- 5. cities outside Switzerland
NS = [c for c in PRIMARY if c not in SWISS]; print('\nNON-SWISS CITIES:', NS)
for a, b in [('7-night campaign', 'random'), ('1-night campaign', 'random'), ('7-night campaign', 'maximum spread'), ('30-night campaign', '7-night campaign'), ('maximum spread', 'random'), ('land-cover strata', 'random'),
             ('edge rule', 'random'), ('map clusters', 'random'), ('climate-zone strata', 'random'), ('learned value', 'random'), ('7-night campaign', '7-night medoids')]:
    print(f'{a} vs {b}:', fmt(wins(G[a], G[b], NS)), ' || Swiss:', ' '.join(f"{int(x)}/{int(n)}" for x, n in zip(wins(G[a], G[b], SWISS).wins, wins(G[a], G[b], SWISS).n)))
gap = lambda rule, cities: [round(float(np.mean([G[rule][(c, k)] - G['greedy on test period'][(c, k)] for c in cities if (c, k) in G.index and np.isfinite(G[rule][(c, k)])])), 3) for k in KS]
print('mean gap non-Swiss: random', gap('random', NS), '7-night', gap('7-night campaign', NS)); print('mean gap Swiss:     random', gap('random', SWISS), '7-night', gap('7-night campaign', SWISS))

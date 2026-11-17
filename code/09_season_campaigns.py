"""09_season_campaigns.py - does a campaign help because of its length or because it sits right before the test period?
Design written before running (14 Nov 2026). Same candidates, same test period (1 Jul-31 Aug of the test year) and same
ceiling as 07_multicity.py. Campaigns of 7 and 30 nights (8 replicates each, greedy on campaign data) are placed in:
  late spring ....... 15 May-30 Jun of the test year (the main design)
  early spring ...... 15 Mar-30 Apr of the test year
  winter ............ 1 Jan-28 Feb of the test year
  previous autumn ... 1 Oct-15 Nov of the year before
  previous summer ... 1 Jul-31 Aug of the year before (same season, one year earlier)
A window is used in a city only if at least 80% of the candidates have at least 50% valid night hours in it.
Usage: python3 09_season_campaigns.py <interim_dir> <out_dir>
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
from scipy.stats import binomtest
interim, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); KALL = [2, 4, 8, 16, 32]
CITIES = ['Zurich', 'Basel', 'Turku', 'Bern', 'Freiburg', 'Biel', 'NoviSad', 'Amsterdam', 'Birmingham']
WIN = {'late spring': lambda y: (f'{y}-05-15', f'{y}-06-30'), 'early spring': lambda y: (f'{y}-03-15', f'{y}-04-30'), 'winter': lambda y: (f'{y}-01-01', f'{y}-02-28'),
       'previous autumn': lambda y: (f'{y-1}-10-01', f'{y-1}-11-15'), 'previous summer': lambda y: (f'{y-1}-07-01', f'{y-1}-08-31')}
rows = []
for city in CITIES:
    d = ch.summer_design(interim, city); X = d['X']; w = ch.idw_weights(d['D']); Xt = X[d['test']]; N = X.shape[1]; nid = d['nid']
    nm = ch.night_mask(d['W'], city); KS = [k for k in KALL if k <= N - 2]; kmax = min(32, N - 1); y = d['year']
    oc = ch.greedy(Xt, w, kmax, ch.score); ceil = {k: ch.score(ch.idw_resid(Xt, w, oc[:k])) for k in KS}
    for name, fn in WIN.items():
        a, b = fn(y); m = nm & (nid >= a) & (nid <= b); nights = pd.DatetimeIndex(sorted(set(nid[m])))
        if len(nights) < 40 or ((~np.isnan(X[m])).mean(0) >= 0.5).mean() < 0.8: print(city, name, 'not available', flush=True); continue
        for days in [7, 30]:
            for rep, i in enumerate(np.unique(np.linspace(days - 1, len(nights) - 1, 8).round().astype(int))):
                mk = m & (nid > nights[i] - pd.Timedelta(days=days)) & (nid <= nights[i]); Xc = X[mk]; o = ch.greedy(Xc, w, kmax, ch.score)
                for k in KS:
                    R = ch.idw_resid(Xt, w, o[:k]); Ro = R + ch.offsets(ch.idw_resid(Xc, w, o[:k]))[None, :]
                    rows.append(dict(city=city, window=name, days=days, rep=rep, k=k, rmse_idw=ch.score(R), gap=ch.score(R) - ceil[k], rmse_offset=ch.score(Ro)))
        print(city, name, 'done', flush=True)
S = pd.DataFrame(rows); S.to_csv(os.path.join(out, 'season_campaign_scores.csv'), index=False)
G = S.groupby(['city', 'window', 'days', 'k'])[['rmse_idw', 'gap', 'rmse_offset']].mean().reset_index(); pd.set_option('display.width', 220)
ORD = ['late spring', 'early spring', 'winter', 'previous autumn', 'previous summer']
print('cities per window:', G.groupby('window').city.nunique().reindex(ORD).to_dict())
for days in [7, 30]:
    g = G[G.days == days]
    print(f'\n{days}-night campaigns: mean gap to ceiling (K), all cities having the window'); print(g.pivot_table(index='window', columns='k', values='gap').reindex(ORD).round(3).to_string())
    print(f'{days}-night: mean RMSE with offsets from that campaign (K)'); print(g.pivot_table(index='window', columns='k', values='rmse_offset').reindex(ORD).round(3).to_string())
    T = []
    for wname in ORD[1:]:
        for k in KALL:
            a = g[(g.window == 'late spring') & (g.k == k)].set_index('city'); b = g[(g.window == wname) & (g.k == k)].set_index('city'); j = a.index.intersection(b.index)
            if len(j) == 0: continue
            dlt = a.gap[j] - b.gap[j]; do = a.rmse_offset[j] - b.rmse_offset[j]
            T.append(dict(other=wname, k=k, n=len(j), late_spring_wins=int((dlt < 0).sum()), p=round(binomtest(int((dlt < 0).sum()), int((dlt != 0).sum())).pvalue, 3),
                          mean_gap_late=round(a.gap[j].mean(), 3), mean_gap_other=round(b.gap[j].mean(), 3), offset_wins=int((do < 0).sum()), mean_off_late=round(a.rmse_offset[j].mean(), 3), mean_off_other=round(b.rmse_offset[j].mean(), 3)))
    T = pd.DataFrame(T); T.to_csv(os.path.join(out, f'season_tests_{days}n.csv'), index=False); print(f'{days}-night: late spring vs other windows, paired on cities'); print(T.to_string(index=False))
R = pd.read_csv(os.path.join(out, 'table_gap_by_city.csv')) if os.path.exists(os.path.join(out, 'table_gap_by_city.csv')) else None

#!/usr/bin/env python3
"""58_durability.py - settings v13 addendum 8, C1: calibration durability across years. Universe U = test-year candidates
with >= 80% valid night hours in the earlier campaign window (fixed locations and targets); permanent sites S chosen by greedy
IDW on the earlier campaign; test-year error with plain IDW, with offsets from the earlier campaign (transferred) and with
offsets from the same-position campaign of the test year (same-year reference).
  CITYHEAT_CACHE=results/v13/_greedy_cache python3 code/58_durability.py <City> [lag ...] [fixed]  -> results/v13/durability/dur_<City>_L<lag>[_fixed].csv
  python3 code/58_durability.py summary"""
import os, sys, glob, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'durability'); os.makedirs(OUT, exist_ok=True)
LAGS = {'Amsterdam': [1], 'Basel': [1, 2], 'Bern': [1], 'Freiburg': [1], 'Turku': [1, 2], 'Zurich': [1], 'Madison': [1, 2, 3, 4, 5, 6], 'TwinCities': [1]}
def window(d, y):
    nm = ch.night_mask(d['W'], d['city']); nid = d['nid']
    return nm & (nid >= f'{y}-05-15') & (nid <= f'{y}-06-30')
def masks_in(d, camp, days=7, n_rep=8):
    nights = pd.DatetimeIndex(sorted(set(d['nid'][camp]))); idx = np.unique(np.linspace(days - 1, len(nights) - 1, n_rep).round().astype(int))
    return [camp & (d['nid'] > nights[i] - pd.Timedelta(days=days)) & (d['nid'] <= nights[i]) for i in idx]
if sys.argv[1] != 'summary':
    city = sys.argv[1]; args = sys.argv[2:]; fixed = 'fixed' in args; lags = [int(a) for a in args if a.isdigit()] or LAGS[city]
    t0 = time.time(); d = L.design(city); X, w, N, Y = d['X'], d['w'], d['N'], d['year']; Wd = d['W']
    eligible = {}
    for lag in LAGS[city]:
        cw = window(d, Y - lag); eligible[lag] = (Wd[cw].notna().mean() >= 0.8).values if len(set(d['nid'][cw])) >= 47 else np.zeros(N, bool)
    for lag in lags:
        U = np.where(np.logical_and.reduce([eligible[l] for l in LAGS[city]]) if fixed else eligible[lag])[0]
        if len(U) < 20: print(city, lag, 'universe', len(U), '< 20: skipped'); continue
        XU, wU, XtU = X[:, U], w[np.ix_(U, U)], d['Xt'][:, U]
        early = masks_in(d, window(d, Y - lag)); same = ch.campaign_masks(d, 7); rows = []
        KS = [k for k in [2, 4, 8, 16] if k <= len(U) - 2]
        for r, (me, ms) in enumerate(zip(early, same)):
            Xe, Xs = XU[me], XU[ms]; S = ch.greedy(Xe, wU, max(KS), ch.score)
            for k in KS:
                Rt = ch.idw_resid(XtU, wU, S[:k]); oe = ch.offsets(ch.idw_resid(Xe, wU, S[:k])); os_ = ch.offsets(ch.idw_resid(Xs, wU, S[:k]))
                e0, et, es = ch.score(Rt), ch.score(Rt + oe[None, :]), ch.score(Rt + os_[None, :])
                rows.append(dict(city=city, lag=lag, universe='fixed lags 1-6' if fixed else 'per lag', n_universe=len(U), campaign=r, k=k,
                                 E_none=e0, E_transfer=et, E_same=es, G_transfer=e0 - et, G_same=e0 - es))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'dur_{city}_L{lag}{"_fixed" if fixed else ""}.csv'), index=False)
        print(city, lag, len(U), f'{time.time() - t0:.0f} s', flush=True)
else:
    A = pd.concat([pd.read_csv(f) for f in [f for f in glob.glob(os.path.join(OUT, 'dur_*_L*.csv'))]])
    M = A.groupby(['city', 'lag', 'universe', 'n_universe', 'k'])[['E_none', 'E_transfer', 'E_same', 'G_transfer', 'G_same']].mean().reset_index()
    M['retained_pct'] = 100 * M.G_transfer / M.G_same; M.to_csv(os.path.join(OUT, 'dur_city_means.csv'), index=False)
    pd.set_option('display.width', 200); print(M.round(3).to_string(index=False))
    eu = M[(M.universe == 'per lag') & (M.lag == 1) & M.city.isin(L.EU_TEST)]
    print('\nEurope lag 1 (cities):', eu.groupby('k').agg(cities=('city', 'size'), G_same=('G_same', 'mean'), G_transfer=('G_transfer', 'mean'),
          ret_median=('retained_pct', 'median'), ret_min=('retained_pct', 'min'), ret_max=('retained_pct', 'max'), transfer_helps=('G_transfer', lambda v: int((v > 0).sum()))).round(3).to_string())

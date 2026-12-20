#!/usr/bin/env python3
"""46_sensors_saved.py - settings v13 C5 (addendum 6): sensors needed at 10/20/30% tolerance and skill against random.
Output: results/v13/stats/C5_sensors_<City>.json; run 'summary' to write results/v13/stats/C5.csv
Run from the 'City Heat' folder:  python3 code/46_sensors_saved.py <City>   |   python3 code/46_sensors_saved.py summary
"""
import os, sys, json, glob, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L
OUT = os.path.join(L.ROOT, 'results', 'v13', 'stats'); TOL = (0.1, 0.2, 0.3)
def need(curve, full, tol):
    return next((k for k, v in curve if k >= 2 and np.isfinite(v) and v <= (1 + tol) * full), None)
if sys.argv[1] != 'summary':
    city = sys.argv[1]; d = L.design(city); X, Xt, w, N, nid_t = d['X'], d['Xt'], d['w'], d['N'], d['nid_t']; kmax = d['kmax']
    full = ch.score(ch.idw_resid(Xt, w, range(N)))
    P = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'patterns', f'patterns_{city}.csv'), index_col=0)['fused'].values.astype(float)
    rng = np.random.default_rng(ch.SEED); perms = [rng.permutation(N) for _ in range(200)]
    rc = np.zeros(kmax)
    for p in perms:
        m = ch.IDW(Xt, w)
        for k in range(kmax): m.add(int(p[k])); rc[k] += ch.score(m.resid())
    rc /= len(perms)
    masks = ch.campaign_masks(d, 7); camp = [ch.greedy(X[mk], w, kmax, ch.score) for mk in masks]
    cidw = [float(np.mean([ch.score(ch.idw_resid(Xt, w, o[:k])) for o in camp])) for k in range(1, kmax + 1)]
    coff = [float(np.mean([ch.score(ch.idw_resid(Xt, w, o[:k]) + ch.offsets(ch.idw_resid(X[mk], w, o[:k]))[None, :]) for o, mk in zip(camp, masks)])) for k in range(1, kmax + 1)]
    free = [np.nan] + [ch.score(L.pattern_resid(Xt, nid_t, P, L.rule_pattern_spread(P, k))) for k in range(2, kmax + 1)]
    curves = {'random': rc.tolist(), 'campaign7_idw': cidw, 'campaign7_offsets': coff, 'free_fused_mapbased': free}
    res = dict(city=city, n=N, kmax=kmax, full_idw=full, curves=curves,
               need={c: {str(t): need(list(zip(range(1, kmax + 1), v)), full, t) for t in TOL} for c, v in curves.items()})
    json.dump(res, open(os.path.join(OUT, f'C5_sensors_{city}.json'), 'w'), indent=1)
    print(city, 'full', round(full, 3), {c: res['need'][c]['0.2'] for c in curves}, flush=True)
else:
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, 'C5_sensors_*.json'))):
        r = json.load(open(f))
        for t in ('0.1', '0.2', '0.3'):
            row = dict(city=r['city'], n=r['n'], tol=float(t), **{f'k_{c}': r['need'][c][t] for c in r['need']})
            for c in ('campaign7_idw', 'campaign7_offsets', 'free_fused_mapbased'):
                a, b = row['k_random'], row[f'k_{c}']; row[f'saved_{c}'] = (a - b) if (a is not None and b is not None) else None
            rows.append(row)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'C5.csv'), index=False)
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(L.ROOT, 'results', 'v13', 'designs', 'designs_*.csv'))])
    q = lambda c, f, s, si, r: D[(D.city == c) & (D.family == f) & (D.source == s) & (D.siting == si) & (D.recon == r)].set_index('k').rmse
    C = pd.read_csv(os.path.join(OUT, 'P1_choices.csv')); US = {2: 'landsat_day', 4: 'fused', 8: 'fused', 16: 'fused'}; sk = []
    for city in sorted(D.city.unique()):
        rnd = q(city, 'comparator', 'none', 'random', 'idw')
        for k in [2, 4, 8, 16]:
            if k not in rnd.index: continue
            src = US[k] if city in ('Madison', 'TwinCities') else C[(C.city == city) & (C.k == k)].chosen.iloc[0]
            e = dict(free=q(city, 'A3', src, 'pattern_spread', 'pattern')[k], campaign_offsets=q(city, 'comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own')[k],
                     campaign_idw=q(city, 'comparator', 'campaign_7', 'campaign_greedy_idw', 'idw')[k])
            sk.append(dict(city=city, k=k, **{f'skill_{n}': 100 * (1 - v / rnd[k]) for n, v in e.items()}))
    K = pd.DataFrame(sk); K.to_csv(os.path.join(OUT, 'C5_skill.csv'), index=False)
    print(S[S.tol == 0.2][['city', 'n', 'k_random', 'k_campaign7_idw', 'k_campaign7_offsets', 'k_free_fused_mapbased']].to_string(index=False))
    EU = L.EU_TEST; print('\nmean skill (%), Europe:'); print(K[K.city.isin(EU)].groupby('k')[['skill_free', 'skill_campaign_idw', 'skill_campaign_offsets']].mean().round(1).to_string())
    print('US:'); print(K[~K.city.isin(EU)].groupby(['city', 'k'])[['skill_free', 'skill_campaign_idw', 'skill_campaign_offsets']].mean().round(1).to_string())

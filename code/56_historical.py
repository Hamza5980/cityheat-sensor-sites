#!/usr/bin/env python3
"""56_historical.py - settings v13 addendum 8, M1: the free-map design with every satellite input restricted to observations
from before each city's test year (Landsat and MODIS prior composites; ECOSTRESS prior in Basel, Biel, Freiburg), the
regressions refitted on those inputs, nested leave-one-city-out source selection (addendum 7), P1, P2, P4 and the US test.
  python3 code/56_historical.py table           -> results/v13/historical/training_table_hist.pkl
  python3 code/56_historical.py city <City>     -> results/v13/historical/hist_<City>.csv (nested errors, own errors, block errors)
  python3 code/56_historical.py summary"""
import os, sys, glob, pickle, warnings
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'historical'); os.makedirs(OUT, exist_ok=True)
KT = [2, 4, 8, 16]; NOD = ['lc_regression', 'free_regression_hist', 'landsat_day_prior', 'modis_night_prior', 'ecostress_night_prior', 'fused_hist']
HCOLS = list(ch.FEATS7) + ['landsat_day_prior_dev', 'modis_night_prior_dev']
EP = pd.read_csv(os.path.join(L.ROOT, 'data', 'interim', 'free_map_values_hist_v13.csv'))
def hist_free(d):
    f = {m: d['free'][m] for m in ('landsat_day_prior', 'modis_night_prior') if m in d['free']}
    e = EP[EP.city == d['city']].set_index('station_id').reindex(d['W'].columns).ecostress_night_prior
    if e.notna().all() and len(e): f['ecostress_night_prior'] = e.values.astype(float)
    return f
def table():
    rows = []
    for c in L.EU_ALL:
        d = L.design(c); F = d['F'][ch.FEATS7].copy(); F['city'] = c; F['target'] = d['pattern_test']; hf = hist_free(d)
        for m in ('landsat_day_prior', 'modis_night_prior'): F[m + '_dev'] = hf[m] - hf[m].mean() if m in hf else np.nan
        rows.append(F)
    return pd.concat(rows)
def sources(d, T_train):
    assert d['city'] not in set(T_train.city), 'leakage: held-out city in training table'
    hf = hist_free(d); F = d['F'][ch.FEATS7].copy(); S = {'lc_regression': L.apply_regression(L.fit_regression(T_train, L.LC_COLS), F)}
    if all(m in hf for m in ('landsat_day_prior', 'modis_night_prior')):
        for m in ('landsat_day_prior', 'modis_night_prior'): F[m + '_dev'] = hf[m] - hf[m].mean()
        S['free_regression_hist'] = L.apply_regression(L.fit_regression(T_train, HCOLS), F)
    S.update(hf); S['fused_hist'] = np.mean([L.zscore(S[k]) for k in ['lc_regression', 'landsat_day_prior', 'modis_night_prior', 'ecostress_night_prior'] if k in S], axis=0)
    return S
def spread_err(d, P, k): return ch.score(L.pattern_resid(d['Xt'], d['nid_t'], P, L.rule_pattern_spread(P, k)))
mode = sys.argv[1]
if mode == 'table':
    T = table(); pickle.dump(T, open(os.path.join(OUT, 'training_table_hist.pkl'), 'wb')); print(T.groupby('city')[['landsat_day_prior_dev', 'modis_night_prior_dev']].apply(lambda g: g.notna().mean()).to_string())
elif mode == 'city':
    V = sys.argv[2]; T = pickle.load(open(os.path.join(OUT, 'training_table_hist.pkl'), 'rb')); d = L.design(V); rows = []
    KS = [k for k in KT if k in d['KS']]
    own = sources(d, T[T.city != V])
    for s, P in own.items():
        for k in KS: rows.append(dict(kind='own', V=V, H='none', source=s, k=k, rmse=spread_err(d, P, k)))
    if V in L.EU_TEST:
        for H in [c for c in L.EU_TEST if c != V]:
            S = sources(d, T[~T.city.isin([H, V])])
            for s in ('lc_regression', 'free_regression_hist', 'fused_hist'):
                if s in S:
                    for k in KS: rows.append(dict(kind='nested', V=V, H=H, source=s, k=k, rmse=spread_err(d, S[s], k)))
    # left-out spatial blocks (settings v13; as code 39, map-based branch) for every historical source of the city's own design
    lat, lon = d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float); N = d['N']
    xy = np.column_stack([(lon - lon.mean()) * 111.32 * np.cos(np.radians(lat.mean())), (lat - lat.mean()) * 111.32])
    blocks = KMeans(n_clusters=5, n_init=10, random_state=ch.SEED).fit_predict(xy)
    for b in range(5):
        blk = np.where(blocks == b)[0]; rest = np.where(blocks != b)[0]
        for s, P in own.items():
            Pr = np.full(N, np.nan); Pr[rest] = P[rest]
            for k in [k for k in KT if k <= len(rest) - 2]:
                S_ = L.rule_pattern_spread(Pr, k); Pf = np.full(N, np.nan); Pf[S_] = P[S_]; Pf[blk] = P[blk]
                Rb = L.pattern_resid(d['Xt'], d['nid_t'], Pf, S_)[:, blk]
                rows.append(dict(kind='block', V=V, H='none', source=s, k=k, block=b, rmse=float(np.nanmean(ch.station_rmse(Rb)))))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'hist_{V}.csv'), index=False); print(V, len(rows), 'rows', flush=True)
else:
    from scipy.stats import binomtest, wilcoxon
    A = pd.concat([pd.read_csv(f) for f in [f for f in glob.glob(os.path.join(OUT, 'hist_*.csv')) if os.path.basename(f) not in ('hist_choices.csv', 'hist_contrasts.csv', 'hist_us.csv')]])
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'designs', 'designs_*.csv'))])
    sel = lambda f, s, si, r: D[(D.family == f) & (D.source == s) & (D.siting == si) & (D.recon == r)].set_index(['city', 'k']).rmse
    RAND = sel('comparator', 'none', 'random', 'idw'); CAMP = sel('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own')
    MAIN = pd.read_csv(os.path.join(R, 'stats', 'P1_choices.csv')).set_index(['city', 'k'])
    def test(a, b):
        j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna(); dl = j.a - j.b; nz = dl[dl != 0]; bt = int((nz < 0).sum())
        try: pw = wilcoxon(dl).pvalue
        except ValueError: pw = np.nan
        return dict(n_cities=len(j), n_better=bt, n_worse=int((nz > 0).sum()), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()), median_ratio=float((j.a / j.b).median()),
                    p_sign=binomtest(bt, len(nz), 0.5).pvalue if len(nz) else np.nan, p_wilcoxon=pw)
    own = A[A.kind == 'own'].pivot_table(index=['V', 'k'], columns='source', values='rmse'); choice = []
    for H in L.EU_TEST:
        sat = A[(A.kind == 'own') & (A.V != H) & A.V.isin(L.EU_TEST) & A.source.isin(['landsat_day_prior', 'modis_night_prior', 'ecostress_night_prior'])]
        nes = A[(A.kind == 'nested') & (A.H == H)]
        Ve = pd.concat([sat, nes])
        for k in KT:
            means = Ve[Ve.k == k].pivot_table(index='V', columns='source', values='rmse').mean()
            order = sorted([s for s in NOD if s in means.index and np.isfinite(means[s])], key=lambda s: (means[s], NOD.index(s)))
            pick = next(s for s in order if np.isfinite(own.loc[(H, k)].get(s, np.nan)))
            m = MAIN.loc[(H, k)]
            choice.append(dict(city=H, k=k, chosen_hist=pick, chosen_main=m.chosen, rmse_hist=float(own.loc[(H, k), pick]),
                               rmse_main=float(D[(D.city == H) & (D.family == 'A3') & (D.source == m.chosen) & (D.siting == 'pattern_spread') & (D.recon == 'pattern') & (D.k == k)].rmse.iloc[0])))
    for c, ks in (('Madison', {2: 'landsat_day_prior', 4: 'fused_hist', 8: 'fused_hist', 16: 'fused_hist'}), ('TwinCities', {2: 'landsat_day_prior', 4: 'fused_hist', 8: 'fused_hist', 16: 'fused_hist'})):
        for k, s in ks.items():
            v = own.loc[(c, k)].get(s, np.nan) if (c, k) in own.index else np.nan
            mainsrc = 'landsat_day' if k == 2 else 'fused'
            choice.append(dict(city=c, k=k, chosen_hist=s if np.isfinite(v) else 'unavailable', chosen_main=mainsrc, rmse_hist=float(v),
                               rmse_main=float(D[(D.city == c) & (D.family == 'A3') & (D.source == mainsrc) & (D.siting == 'pattern_spread') & (D.recon == 'pattern') & (D.k == k)].rmse.iloc[0])))
    C = pd.DataFrame(choice); C['change_K'] = C.rmse_hist - C.rmse_main; C.to_csv(os.path.join(OUT, 'hist_choices.csv'), index=False)
    E = C[C.city.isin(L.EU_TEST)].set_index(['city', 'k']).rmse_hist
    rows = [dict(contrast=c, k=k, **test(E.xs(k, level='k'), (RAND if c == 'P1' else CAMP).xs(k, level='k'))) for k in KT for c in ('P1', 'P2')]
    # P4 at the left-out blocks: chosen historical source vs the campaign design (ldo files); k = 16 on cities with all five blocks feasible
    BL = A[A.kind == 'block']; LD = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'ldo', 'ldo_*.csv'))])
    nb = LD[LD.design == 'campaign_greedy_idw'].groupby(['city', 'k']).block.nunique(); campB = LD[LD.design == 'campaign_greedy_idw'].groupby(['city', 'k']).rmse.mean()
    p4 = {}
    for _, r in C[C.city.isin(L.EU_TEST)].iterrows():
        if r.k == 16 and nb.get((r.city, 16), 0) < 5: continue
        b = BL[(BL.V == r.city) & (BL.source == r.chosen_hist) & (BL.k == r.k)]
        if len(b): p4[(r.city, r.k)] = float(b.rmse.mean())
    P4a = pd.Series(p4); P4a.index.names = ['city', 'k']; campB.index.names = ['city', 'k']
    rows += [dict(contrast='P4', k=k, **test(P4a.xs(k, level='k'), campB.xs(k, level='k'))) for k in KT]
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'hist_contrasts.csv'), index=False)
    pd.set_option('display.width', 220); print(C.round(3).to_string(index=False)); print(S.round(3).to_string(index=False))
    e = C[C.city.isin(L.EU_TEST)]; print('\nEU: choices differing in source family from main:', int((e.chosen_hist.str.replace('_prior', '').str.replace('_hist', '') != e.chosen_main).sum()), 'of', len(e),
          '| mean |change| K:', round(float(e.change_K.abs().mean()), 3), '| mean change K:', round(float(e.change_K.mean()), 3))
    us = C[~C.city.isin(L.EU_TEST)].copy(); us['campaign'] = [float(CAMP.get((r.city, r.k), np.nan)) for _, r in us.iterrows()]; us['random'] = [float(RAND.get((r.city, r.k), np.nan)) for _, r in us.iterrows()]
    print(us.round(3).to_string(index=False)); us.to_csv(os.path.join(OUT, 'hist_us.csv'), index=False)

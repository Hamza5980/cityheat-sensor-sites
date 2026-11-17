"""07_multicity.py - site selection under three levels of local knowledge, every city (settings v4).
  python3 07_multicity.py city <interim> <out_dir> <City>     per-city runs (no cross-city information is used)
  python3 07_multicity.py learned <interim> <out_dir>         learned-value rule, leave-one-city-out
Scenario A rules never see a temperature reading from the held-out city. The ceiling (greedy on the test period) leaks by design.
"""
import sys, os, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
mode, interim, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True); KALL = [2, 4, 8, 16, 32]; T0 = time.time()
def prep(city):
    d = ch.summer_design(interim, city)
    if d is None: return None
    d['w'] = ch.idw_weights(d['D']); d['Xt'] = d['X'][d['test']]; d['gt'] = np.asarray(d['nid'][d['test']]); d['N'] = d['X'].shape[1]
    d['KS'] = [k for k in KALL if k <= d['N'] - 2]; d['kmax'] = min(32, d['N'] - 1)
    d['area'] = ch.bbox_area_km2(d['inv'].lat, d['inv'].lon); d['camps7'] = [d['X'][m] for m in ch.campaign_masks(d, 7)]
    return d
def eval_sites(d, S, Rc=None):
    R = ch.idw_resid(d['Xt'], d['w'], S); r = dict(rmse_idw=ch.score(R), mae_idw=float(np.nanmean(np.nanmean(np.abs(R), 0))))
    r['rmse_offset_7n'] = float(np.mean([ch.score(R + ch.offsets(ch.idw_resid(Xc, d['w'], S))[None, :]) for Xc in d['camps7']]))
    if Rc is not None: lo, hi = ch.boot_diff(R, Rc, d['gt'], B=500); r.update(gap=r['rmse_idw'] - ch.score(Rc), gap_lo=lo, gap_hi=hi)
    return r

if mode == 'city':
    city = sys.argv[4]; d = prep(city)
    if d is None or d['N'] < 6: print(city, 'no usable summer'); sys.exit(0)
    X, w, Xt, N, KS, kmax = d['X'], d['w'], d['Xt'], d['N'], d['KS'], d['kmax']; rows = []; curves = {}
    lat, lon = d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float)
    Rf = ch.idw_resid(Xt, w, range(N)); full = ch.score(Rf)
    full_off = float(np.mean([ch.score(Rf + ch.offsets(ch.idw_resid(Xc, w, range(N)))[None, :]) for Xc in d['camps7']]))
    oc = ch.greedy(Xt, w, kmax, ch.score); RC = {k: ch.idw_resid(Xt, w, oc[:k]) for k in range(1, kmax + 1)}
    curves['ceiling'] = [ch.score(RC[k]) for k in range(1, kmax + 1)]
    for k in KS:
        r = eval_sites(d, oc[:k]); r['gap'] = 0.0; rows.append(dict(scenario='ceiling', rule='greedy on test period', rep=0, k=k, **r))
    # A: no local data
    rng = np.random.default_rng(ch.SEED); rc = np.zeros((200, kmax))
    for i in range(200):
        p = rng.permutation(N); m = ch.IDW(Xt, w)
        for k in range(kmax): m.add(int(p[k])); rc[i, k] = ch.score(m.resid())
    curves['random_mean'] = rc.mean(0).tolist(); d_rand = {k: rc[:, k - 1] for k in KS}
    for k in KS: rows.append(dict(scenario='A', rule='random', rep=0, k=k, rmse_idw=rc[:, k - 1].mean(), gap=rc[:, k - 1].mean() - ch.score(RC[k]),
                                  p05=np.percentile(rc[:, k - 1], 5), p95=np.percentile(rc[:, k - 1], 95)))
    oms = ch.max_spread(d['D'], kmax, lat, lon); curves['max_spread'] = [ch.score(ch.idw_resid(Xt, w, oms[:k])) for k in range(1, kmax + 1)]
    A = {'maximum spread': lambda k: oms[:k], 'land-cover strata': lambda k: ch.rule_strata(d['F'], k),
         'edge rule': lambda k: ch.rule_edge(d['F'], d['D'], k, d['area']), 'map clusters': lambda k: ch.rule_clusters(d['F'], k),
         'climate-zone strata': lambda k: ch.rule_lcz_strata(d['F'], d['D'], k)}
    sites = {}
    for name, fn in A.items():
        for k in KS:
            S = fn(k); r = eval_sites(d, S, RC[k]); r['beats_random_share'] = float(np.mean(d_rand[k] > r['rmse_idw']))
            rows.append(dict(scenario='A', rule=name, rep=0, k=k, **r)); sites[f'{name}|{k}'] = [d['W'].columns[i] for i in S]
    # B: campaigns (greedy for IDW on campaign data; offsets from the same campaign)
    for days in [1, 7, 30]:
        cur = []
        for rep, mk in enumerate(ch.campaign_masks(d, days)):
            Xc = X[mk]; o = ch.greedy(Xc, w, kmax, ch.score); cur.append([ch.score(ch.idw_resid(Xt, w, o[:k])) for k in range(1, kmax + 1)])
            for k in KS:
                R = ch.idw_resid(Xt, w, o[:k]); Ro = R + ch.offsets(ch.idw_resid(Xc, w, o[:k]))[None, :]
                rows.append(dict(scenario='B', rule=f'{days}-night campaign', rep=rep, k=k, rmse_idw=ch.score(R), gap=ch.score(R) - ch.score(RC[k]), rmse_offset_own=ch.score(Ro)))
        curves[f'campaign_{days}'] = np.mean(cur, 0).tolist()
    # C: same-season history, if most candidates have it
    Xp = X[d['prior']]; has = (~np.isnan(Xp)).mean(0) >= 0.5 if len(Xp) else np.zeros(N, bool)
    if has.mean() >= 0.8:
        o = ch.greedy(Xp, w, kmax, ch.score); curves['history'] = [ch.score(ch.idw_resid(Xt, w, o[:k])) for k in range(1, kmax + 1)]
        for k in KS: rows.append(dict(scenario='C', rule='same-season history', rep=0, k=k, **eval_sites(d, o[:k], RC[k])))
    # usefulness target for the learned rule (this city's campaign-window and test nights; only ever used to train for OTHER cities)
    u, cnt = ch.usefulness(X[d['camp'] | d['test']], w)
    U = d['F'][ch.FEATS7 + ['valid_500m', 'valid_100m']].copy(); U['usefulness'] = u; U['city'] = city; U.to_csv(os.path.join(out, f'usefulness_{city}.csv'))
    need = lambda c: next((k for k, v in enumerate(c, 1) if v <= 1.2 * full), None)
    meta = dict(city=city, year=d['year'], n_candidates=N, n_total=d['n_total'], n_dropped_colocated=d['n_dropped_colocated'], test_hours=int(d['test'].sum()),
                full_rmse_idw=full, full_rmse_offset_7n=full_off, KS=KS, sensors_needed={c: need(v) for c, v in curves.items()},
                coords_valid_500m=bool(d['F'].valid_500m.all()), has_history=bool(has.mean() >= 0.8), seconds=round(time.time() - T0))
    pd.DataFrame(rows).assign(city=city).to_csv(os.path.join(out, f'scores_{city}.csv'), index=False)
    json.dump(dict(meta=meta, curves=curves, sites=sites), open(os.path.join(out, f'meta_{city}.json'), 'w'), indent=1)
    print(json.dumps(meta))

if mode == 'learned':
    from sklearn.ensemble import HistGradientBoostingRegressor
    import glob
    U = pd.concat([pd.read_csv(f).rename(columns={'Unnamed: 0': 'station_id'}) for f in sorted(glob.glob(os.path.join(out, 'usefulness_*.csv')))], ignore_index=True)
    U = U[U.groupby('city').valid_500m.transform('any')].copy()   # drop cities whose coordinates are all coarser than 3 decimals (Amsterdam); shorter strings elsewhere are dropped trailing zeros
    Z = U.groupby('city')[ch.FEATS7].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) or 1)); Z.columns = [c + '_z' for c in ch.FEATS7]
    U = pd.concat([U, Z], axis=1); U['target'] = U.groupby('city').usefulness.rank(pct=True); cols = ch.FEATS7 + list(Z.columns); rows = []
    for city in sorted(U.city.unique()):
        d = prep(city)
        if d is None or d['N'] < 20: continue
        tr = U[U.city != city]; te = U[U.city == city].set_index('station_id').loc[d['W'].columns]
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=ch.SEED).fit(tr[cols], tr.target)
        pred = m.predict(te[cols]); order = np.argsort(-pred, kind='stable'); rho = float(pd.Series(pred).corr(te.usefulness.reset_index(drop=True), method='spearman'))
        oc = ch.greedy(d['Xt'], d['w'], d['kmax'], ch.score); S0 = pd.read_csv(os.path.join(out, f'scores_{city}.csv'))
        for k in d['KS']:
            S = ch.spaced_top(order, d['D'], k, d['area']); r = eval_sites(d, S, ch.idw_resid(d['Xt'], d['w'], oc[:k]))
            rows.append(dict(scenario='A', rule='learned value', rep=0, k=k, city=city, **r, spearman_pred_vs_true=rho, n_train_cities=tr.city.nunique(), n_train_sites=len(tr)))
        print(city, 'trained on', tr.city.nunique(), 'cities,', len(tr), 'sites; rank correlation with true usefulness', round(rho, 2), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'scores_learned.csv'), index=False); print('DONE')

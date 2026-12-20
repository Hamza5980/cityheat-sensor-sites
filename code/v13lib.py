"""v13lib.py - shared functions for the settings v13 experiments (addenda 1-3 in config/).
Pattern sources, new siting rules and the map-based (pattern-scaled) reconstruction. Uses cityheat.py unchanged."""
import os, json, numpy as np, pandas as pd
import cityheat as ch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INTERIM = os.path.join(ROOT, 'data', 'interim')
EU_TEST = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']
EU_ALL = ['Amsterdam', 'Basel', 'Berlin', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'Ghent', 'NoviSad', 'Rennes', 'Turku', 'Zurich']
SEED_NEW = 20261218
LAM = 1.0


# ------------------------------------------------------------------ anomalies and patterns
def anomaly(X):
    """night anomaly: station minus the mean over all candidates with data in the same hour"""
    return X - np.nanmean(X, axis=1, keepdims=True)
def static_pattern(X, rows):
    """station mean night anomaly over the given hours (NaN where a station has no data there)"""
    A = anomaly(X[rows]); n = (~np.isnan(A)).sum(0)
    return np.where(n > 0, np.nansum(A, 0) / np.maximum(n, 1), np.nan)
def zscore(v):
    v = np.asarray(v, float); s = np.nanstd(v); return (v - np.nanmean(v)) / (s if s > 0 else 1.0)


# ------------------------------------------------------------------ ridge (penalty 1, intercept unpenalised)
def ridge_fit(Z, y, lam=LAM):
    A = np.column_stack([np.ones(len(Z)), Z]); P = lam * np.eye(A.shape[1]); P[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + P, A.T @ y)
def ridge_predict(b, Z): return b[0] + Z @ b[1:]


# ------------------------------------------------------------------ city design with free-map values
_FREE = {}
def free_values(city):
    if city not in _FREE:
        p = os.path.join(INTERIM, 'free_map_values_v13.csv') if city in EU_ALL else os.path.join(ROOT, 'data', 'external', 'free_map_values_external.csv')
        V = pd.read_csv(p); _FREE[city] = V[V.city == city].set_index('station_id')
    return _FREE[city]
US_CITIES = {'Madison': ('data/external/madison/interim/hourly_qc_Madison.parquet', 'data/external/map_features_Madison.csv'),
             'TwinCities': ('data/external/twincities/interim/hourly_qc_TwinCities.parquet', 'data/external/map_features_TwinCities.csv')}
for _c in US_CITIES: ch.TZ.setdefault(_c, 'America/Chicago')
def us_summer_design(city):
    """settings v13 external_test: the settings v6 co-location rule and summer design (as cityheat.load_city and
    cityheat.summer_design, copied) on the provider-QC hourly data; night 22:00-05:00 America/Chicago"""
    hp, fp = US_CITIES[city]; W = pd.read_parquet(os.path.join(ROOT, hp))
    F = pd.read_csv(os.path.join(ROOT, fp)).set_index('station_id'); W = W[[c for c in W.columns if c in F.index]]; inv = F.loc[W.columns].copy()
    D = ch.dist_km(inv.lat, inv.lon) * 1000; np.fill_diagonal(D, np.inf); nvalid = W.notna().sum().values; drop = set()
    for i, j in zip(*np.where(np.triu(D < 30.0))):
        if i in drop or j in drop: continue
        drop.add(i if nvalid[i] < nvalid[j] else j)
    keep = [c for n, c in enumerate(W.columns) if n not in drop]; W, inv = W[keep], inv.loc[keep]
    nm = ch.night_mask(W, city); nid = ch.night_id(W, city); best = None
    for y in sorted(set(nid.year)):
        test = nm & (nid >= f'{y}-07-01') & (nid <= f'{y}-08-31'); camp = nm & (nid >= f'{y}-05-15') & (nid <= f'{y}-06-30')
        if len(set(nid[test])) < 62 or len(set(nid[camp])) < 47: continue
        k = (W[test].notna().mean() >= 0.8) & (W[camp].notna().mean() >= 0.8)
        if best is None or int(k.sum()) >= best['n']: best = dict(n=int(k.sum()), year=int(y), test=test, camp=camp, keep=k.values)
    A = json.load(open(os.path.join(ROOT, 'results', 'v13', 'external', f'audit_{city}.json')))
    assert best['year'] == A['test_year'] and best['n'] == A['n_candidates'], 'US design differs from the G3 audit'
    W2 = W.loc[:, best['keep']]; inv2 = inv.loc[W2.columns]; F2 = F.loc[W2.columns]
    prior = nm & (nid.month.isin([7, 8])) & (nid.year < best['year'])
    return dict(city=city, year=best['year'], W=W2, inv=inv2, F=F2, X=W2.values.astype(float), test=best['test'], camp=best['camp'], prior=prior, nid=nid,
                D=ch.dist_km(inv2.lat, inv2.lon), n_dropped_colocated=len(drop), n_total=W.shape[1])
def design(city):
    """settings v6 summer design plus test-period static pattern (evaluation only) and free-map station values at candidates"""
    d = us_summer_design(city) if city in US_CITIES else ch.summer_design(INTERIM, city)
    d['w'] = ch.idw_weights(d['D']); d['Xt'] = d['X'][d['test']]; d['N'] = d['X'].shape[1]
    d['KS'] = [k for k in [2, 4, 8, 16, 32] if k <= d['N'] - 2]; d['kmax'] = min(32, d['N'] - 1)
    d['area'] = ch.bbox_area_km2(d['inv'].lat, d['inv'].lon)
    d['nid_t'] = np.asarray(d['nid'][d['test']])
    d['pattern_test'] = static_pattern(d['X'], d['test'])          # EVALUATION ONLY (C2, training target for other cities)
    V = free_values(city).reindex(d['W'].columns)
    d['free'] = {c: V[c].values.astype(float) for c in ['landsat_day', 'landsat_day_prior', 'modis_night', 'modis_night_prior',
                                                         'modis_night_strict', 'modis_night_produced', 'ecostress_night'] if c in V and V[c].notna().all()}
    return d


# ------------------------------------------------------------------ pattern sources without local data (leave-one-city-out)
def training_table(cities):
    """one row per candidate of each city: ten features, within-city centred free-map values, target = test-period static pattern"""
    rows = []
    for c in cities:
        d = design(c); F = d['F'][ch.FEATS7].copy(); F['city'] = c; F['target'] = d['pattern_test']
        for m in ('landsat_day', 'modis_night'): F[m + '_dev'] = d['free'][m] - d['free'][m].mean()
        rows.append(F)
    return pd.concat(rows)
def fit_regression(T, cols):
    T = T.dropna(subset=cols + ['target']); mu, sd = T[cols].mean(), T[cols].std(ddof=0).replace(0, 1)
    b = ridge_fit(((T[cols] - mu) / sd).values, T.target.values)
    return dict(cols=cols, mu=mu, sd=sd, b=b, n_rows=len(T), cities=sorted(T.city.unique()))
def apply_regression(m, F):
    return ridge_predict(m['b'], ((F[m['cols']] - m['mu']) / m['sd']).values)
LC_COLS = list(ch.FEATS7)
FREE_COLS = list(ch.FEATS7) + ['landsat_day_dev', 'modis_night_dev']
def nodata_sources(d, T_train):
    """pattern sources that use no reading from the held-out city; T_train must exclude the city"""
    assert d['city'] not in set(T_train.city), 'leakage: held-out city in training table'
    F = d['F'][ch.FEATS7].copy()
    for m in ('landsat_day', 'modis_night'): F[m + '_dev'] = d['free'][m] - d['free'][m].mean()
    S = {'lc_regression': apply_regression(fit_regression(T_train, LC_COLS), F),
         'free_regression': apply_regression(fit_regression(T_train, FREE_COLS), F),
         'landsat_day': d['free']['landsat_day'], 'modis_night': d['free']['modis_night']}
    if 'ecostress_night' in d['free']: S['ecostress_night'] = d['free']['ecostress_night']
    S['fused'] = np.mean([zscore(S[k]) for k in ['lc_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'urbclim'] if k in S], axis=0)
    return S


# ------------------------------------------------------------------ pattern sources from local campaigns
def campaign_patterns(d, n):
    return [static_pattern(d['X'], mk) for mk in ch.campaign_masks(d, n)]
def partial_subsets(N, n_rep=8):
    """the subsets of settings v9 (15_review_checks.py 'partial'), reproduced draw for draw; n_rep = number of 7-night campaigns"""
    rng = np.random.default_rng(ch.SEED); out = {}
    for m in [10, 20, 40]:
        if m > N - 2: continue
        for rep in range(n_rep):
            for s in range(10): out[(m, rep, s)] = np.sort(rng.choice(N, m, replace=False))
    return out
def partial_pattern(d, mk, sub):
    """static pattern of a 7-night campaign at the sites `sub`, extended to all candidates by within-city ridge on the features"""
    Xc = d['X'][mk][:, sub]; p_sub = static_pattern(Xc, np.ones(len(Xc), bool))
    F = d['F'][ch.FEATS7]; mu, sd = F.mean(), F.std(ddof=0).replace(0, 1); Z = ((F - mu) / sd).values
    ok = ~np.isnan(p_sub); P = np.full(d['N'], np.nan)
    if ok.sum() >= 3:
        b = ridge_fit(Z[sub[ok]], p_sub[ok]); P = ridge_predict(b, Z)
    P[sub[ok]] = p_sub[ok]                                           # measured sites keep their measured value
    return P


# ------------------------------------------------------------------ siting rules (settings v13 siting_rules_new)
def rule_pattern_strata(P, k):
    idx = np.where(np.isfinite(P))[0]; o = idx[np.argsort(P[idx], kind='stable')]
    return [int(g[len(g) // 2]) for g in np.array_split(o, k)]
def rule_pattern_spread(P, k):
    idx = np.where(np.isfinite(P))[0]; q = np.quantile(P[idx], np.linspace(0, 1, k)) if k > 1 else [np.median(P[idx])]; S = []
    for t in q:
        free = [i for i in idx if i not in S]; S.append(int(free[int(np.argmin(np.abs(P[free] - t)))]))
    return S
def rule_pattern_extremes(P, D, k, area):
    idx = np.where(np.isfinite(P))[0]; warm = idx[np.argsort(-P[idx], kind='stable')]; cool = idx[np.argsort(P[idx], kind='stable')]
    kw, kc = int(np.ceil(k / 2)), int(np.floor(k / 2))
    S = ch.spaced_top(warm, D, kw, area) if kw else []
    if kc: S += ch.spaced_top([c for c in cool if c not in S], D, kc, area)
    return [int(s) for s in S]
def rule_pattern_greedy_idw(P, w, k):
    idx = np.where(np.isfinite(P))[0]; Xp = np.full((1, len(P)), np.nan); Xp[0, idx] = P[idx]
    return ch.greedy(Xp, w, k, ch.score)
def rule_core_rural(F):
    b = F.built_share_500m.values; return [int(np.argmax(b)), int(np.argmin(b))]
def rule_qr_pivot(Xc, k):
    """B6: leading spatial modes of campaign night anomalies, QR with column pivoting, first k pivots"""
    from scipy.linalg import qr
    A = anomaly(Xc); mu = np.nanmean(A, 0); A = np.where(np.isnan(A), np.where(np.isnan(mu), 0.0, mu)[None, :], A)
    U, s, Vt = np.linalg.svd(A - A.mean(0), full_matrices=False); r = int(min(k, (s > 1e-10).sum()))
    _, _, piv = qr(Vt[:max(r, 1)], pivoting=True, mode='economic')
    S = [int(p) for p in piv[:k]]
    if len(S) < k: S += [int(c) for c in np.argsort(-np.nanvar(A, 0)) if c not in S][:k - len(S)]
    return S


# ------------------------------------------------------------------ map-based (pattern-scaled) reconstruction
def pattern_resid(X, nid, P, S):
    """T(x,h) = mean of chosen at h + a_n (P(x) - mean P of chosen with data at h); a_n per night, least squares without
    intercept pooled over the night, set to 0 if negative or fewer than 2 chosen sites; a chosen site is predicted from the others"""
    S = [int(s) for s in S]; N = X.shape[1]; R = np.full(X.shape, np.nan)
    nights, inv = np.unique(np.asarray(nid), return_inverse=True)
    def predict(Ssub, targets):
        Xs = X[:, Ssub]; Ps = P[Ssub]; okP = np.isfinite(Ps); Xs = np.where(okP[None, :], Xs, np.nan)
        M = ~np.isnan(Xs); cnt = M.sum(1); mh = np.where(cnt > 0, np.nansum(Xs, 1) / np.maximum(cnt, 1), np.nan)
        pm = np.where(cnt > 0, (M * np.where(okP, Ps, 0)[None, :]).sum(1) / np.maximum(cnt, 1), np.nan)
        dT = np.where(M, Xs - mh[:, None], 0.0); dP = np.where(M, np.where(okP, Ps, 0)[None, :] - pm[:, None], 0.0)
        num = np.bincount(inv, (dT * dP).sum(1), len(nights)); den = np.bincount(inv, (dP * dP).sum(1), len(nights))
        two = np.bincount(inv, (cnt >= 2).astype(float), len(nights)) > 0
        a = np.where((den > 0) & two, num / np.where(den > 0, den, 1), 0.0); a = np.where(a > 0, a, 0.0)
        ah = a[inv]; Pt = P[targets]
        pred = mh[:, None] + ah[:, None] * np.where(np.isfinite(Pt), Pt[None, :] - pm[:, None], 0.0)
        return np.where(cnt[:, None] >= 1, pred, np.nan)
    others = [j for j in range(N) if j not in S]
    if others: R[:, others] = predict(S, others) - X[:, others]
    for j in S:
        Sj = [c for c in S if c != j]
        if Sj: R[:, j] = predict(Sj, [j])[:, 0] - X[:, j]
    return R


# ------------------------------------------------------------------ ridge reconstruction of settings v9 (copied from 15_review_checks.py)
def ridge_resid(Xc, Xt, S):
    N = Xt.shape[1]
    def dsg(Z):
        m = np.nanmean(Z, 1); return m, np.where(np.isnan(Z), 0.0, Z - m[:, None])
    def fit_predict(cols, targets):
        mc, Dc = dsg(Xc[:, cols]); mt, Dt = dsg(Xt[:, cols]); A = np.column_stack([np.ones(len(mc)), Dc]); At = np.column_stack([np.ones(len(mt)), Dt])
        pen = LAM * np.eye(A.shape[1]); pen[0, 0] = 0.0; ok = ~np.isnan(mc); P = np.full((Xt.shape[0], len(targets)), np.nan)
        Y = Xc[:, targets] - mc[:, None]; comp = ~np.isnan(Y[ok]).any(0) if ok.any() else np.zeros(len(targets), bool)
        if comp.any():
            Ao = A[ok]; B = np.linalg.solve(Ao.T @ Ao + pen, Ao.T @ Y[ok][:, comp]); P[:, comp] = mt[:, None] + At @ B
        for i in np.where(~comp)[0]:
            r = ok & ~np.isnan(Y[:, i])
            if r.sum() < 5: P[:, i] = mt; continue
            b = np.linalg.solve(A[r].T @ A[r] + pen, A[r].T @ Y[r, i]); P[:, i] = mt + At @ b
        return P
    S = [int(s) for s in S]; R = np.full(Xt.shape, np.nan); others = [j for j in range(N) if j not in S]
    if others: R[:, others] = fit_predict(S, others) - Xt[:, others]
    for j in S:
        Sj = [c for c in S if c != j]
        if Sj: R[:, j] = fit_predict(Sj, [j])[:, 0] - Xt[:, j]
    return R


# ------------------------------------------------------------------ secondary measures of settings v7 (copied from 11_secondary_measures.py)
def warm_setup(d):
    Xt, gt = d['Xt'], d['nid_t']; nights = np.unique(gt); cm = []
    for n in nights:
        o = Xt[gt == n]; c = (~np.isnan(o)).sum(0); cm.append(np.nanmean(np.where(c >= 4, np.nansum(o, 0) / np.maximum(c, 1), np.nan)))
    cm = np.array(cm); warm = nights[cm > np.percentile(cm, 90)]; wr = np.isin(gt, warm)
    d['warm'] = dict(warm=warm, wr=wr, gw=gt[wr], Xw=Xt[wr])
def warm_measures(d, R):
    if 'warm' not in d: warm_setup(d)
    W = d['warm']; wr, gw, Xw = W['wr'], W['gw'], W['Xw']; Rw = R[wr]; Pw = Rw + Xw; ov = []
    for n in W['warm']:
        r = gw == n; o, p = Xw[r], Pw[r]; ok = ~np.isnan(o) & ~np.isnan(p); c = ok.sum(0); use = c >= 4
        if use.sum() < 8: continue
        om = np.where(ok, o, 0).sum(0)[use] / c[use]; pm = np.where(ok, p, 0).sum(0)[use] / c[use]; q = int(np.ceil(use.sum() / 4))
        ov.append(len(set(np.argsort(-om, kind='stable')[:q]) & set(np.argsort(-pm, kind='stable')[:q])) / q)
    return dict(warm_overlap=float(np.mean(ov)) if ov else np.nan, tail_error=float(np.nanpercentile(np.abs(Rw), 95)))

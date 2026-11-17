"""03_freiburg_reproduction.py - Gate 1: thin the Freiburg network and compare with
Plein, Dormann & Christen (42 -> 4 stations: Ta RMSE 0.69 K -> 0.83 K, +20%).

Not an exact replication. Differences that cannot be removed with FAIRUrbTemp:
  * 40 stations (not 42), hourly (not 10-min), temperature only (no vapour pressure, sky view, elevation)
  * test period Sep-Dec 2023 (their year two ran to Aug 2024; FAIRUrbTemp ends Dec 2023)
Selection period = their year one (2022-09-01 .. 2023-08-31). No test-period data enters selection or fitting.

Reconstructions:
  IDW   inverse-distance weighting (power 2) of the k selected stations  -> our primary method, no training
  GB    gradient boosting per target station on the k selected stations + hour + day of year,
        trained on the selection period -> closest analogue of their XGBoost imputation (needs target history)
Selection: greedy forward on the selection period (IDW: IDW error; GB: linear-reconstruction error from covariances).\nAlso scored: the four stations Plein et al. retained (FRDREI, FRUNIK, FRLORE, FRLAND) and random subsets.
Error = RMSE per station over the test period, averaged over ALL 40 stations; each station is predicted from the\nretained stations other than itself (as in Plein et al.), so the target set is the same for every k and k = 40 is\nleave-one-out. (v1 scored unselected stations only; greedy selection then removes hard stations from the target\nset and the error falls below the full network's. v1 output kept as freiburg_thinning_v1_unselected_metric.csv.)
Resumable: gradient-boosting error matrices are cached in <interim_dir>/freiburg_gb/; rerun until it prints DONE.
Usage: python3 03_freiburg_reproduction.py <interim_dir> <raw_dir> <results_dir>
"""
import sys, os, io, zipfile, json, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
interim, raw, res = sys.argv[1:4]
SEED = 20261112; rng = np.random.default_rng(SEED)
KS = [2, 3, 4, 7, 8, 10, 14, 16, 21, 28, 32, 35]; KS_GB = [2, 3, 4, 7, 10, 14, 21, 28, 35]
NIGHT = [22, 23, 0, 1, 2, 3, 4]

W = pd.read_parquet(os.path.join(interim, 'hourly_qc_Freiburg.parquet')).drop(columns=['DEU_FR_FRHIFW'])
md = pd.read_csv(io.BytesIO(zipfile.ZipFile(os.path.join(raw, 'Final_Metadata.zip')).read(
    'Final_Metadata/Freiburg/station_metadata_Freibourg.tsv')), sep='\t').set_index('station_number').loc[W.columns]
st = [c.replace('DEU_FR_', '') for c in W.columns]; N = len(st)
lat, lon = np.radians(md.latitude.values), np.radians(md.longitude.values)
dx = (lon[:, None] - lon[None, :]) * np.cos(lat.mean()) * 6371.0; dy = (lat[:, None] - lat[None, :]) * 6371.0
D = np.hypot(dx, dy); IDWW = 1.0 / np.maximum(D, 1e-6) ** 2; np.fill_diagonal(IDWW, 0)
loc = W.index.tz_localize('UTC').tz_convert('Europe/Berlin')
sel = (W.index >= '2022-09-01') & (W.index < '2023-09-01'); tst = (W.index >= '2023-09-01') & (W.index < '2024-01-01')
night = np.isin(loc.hour, NIGHT)
X = W.values.astype(float)

def idw_all(Xp, S):
    """signed IDW error (hours x N) at EVERY station; station j is predicted from S without j"""
    S = list(S); XS = Xp[:, S]; M = ~np.isnan(XS); w = IDWW[np.ix_(range(N), S)].T.copy()   # (k, N); IDWW diagonal is 0
    den = M @ w
    return (np.where(M, XS, 0) @ w) / np.where(den > 0, den, np.nan) - Xp
rmse_st = lambda E: np.sqrt(np.nanmean(E ** 2, axis=0))
score = lambda E: float(np.nanmean(rmse_st(E)))
def greedy(fn, kmax):
    """greedy forward selection minimising fn(S); starts from the best pair"""
    S = list(min(((a, b) for a in range(N) for b in range(a + 1, N)), key=lambda p: fn(list(p))))
    while len(S) < kmax:
        S.append(min((c for c in range(N) if c not in S), key=lambda c: fn(S + [c])))
    return S
def linear_score_factory(Xp):
    """mean over all stations of the linear-regression residual SD given the other retained stations.
    Gaps filled with hourly network median + station mean offset so the covariance is well defined."""
    med = np.nanmedian(Xp, axis=1, keepdims=True); off = np.nanmean(Xp - med, axis=0, keepdims=True)
    F = np.where(np.isnan(Xp), med + off, Xp); F = F[~np.isnan(F).any(axis=1)]; C = np.cov(F, rowvar=False)
    def rv(j, P):
        b = np.linalg.solve(C[np.ix_(P, P)] + 1e-4 * np.eye(len(P)), C[P, j]); return max(C[j, j] - C[j, P] @ b, 0)
    return lambda S: float(np.mean([np.sqrt(rv(j, [s for s in S if s != j])) for j in range(N)]))
hod, doy = loc.hour.values, loc.dayofyear.values
def gb_err(S, T=None, Xall=X):
    """per-target gradient boosting trained on the selection period; returns test-period signed errors"""
    S = list(S); T = [j for j in range(N) if j not in S] if T is None else T
    E = np.full((tst.sum(), len(T)), np.nan)
    for n, j in enumerate(T):
        P = [s for s in S if s != j]
        F = np.column_stack([Xall[:, P], hod, doy]); y = Xall[:, j]
        tr = sel & ~np.isnan(y) & (~np.isnan(Xall[:, P])).any(axis=1)
        te = tst & ~np.isnan(y) & (~np.isnan(Xall[:, P])).any(axis=1)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.1, early_stopping=True, random_state=SEED).fit(F[tr], y[tr])
        E[te[tst], n] = m.predict(F[te]) - y[te]
    return E, T
day = np.asarray((loc[tst] - pd.Timedelta(hours=12)).tz_localize(None).normalize().factorize()[0])
def boot_ratio(Ek, Ef, mask, B=1000):
    """block bootstrap over days of mean-station-RMSE(k) / mean-station-RMSE(full)"""
    def agg(E):
        E = np.where(mask[:, None], E, np.nan); d = pd.DataFrame(E ** 2).groupby(day)
        return d.sum(min_count=1).fillna(0).values, d.count().values
    sk, ck = agg(Ek); sf, cf = agg(Ef); nd = sk.shape[0]; r = np.random.default_rng(SEED); out = []
    m = lambda s, c: np.nanmean(np.sqrt(np.where(c > 0, s / np.maximum(c, 1), np.nan)))
    for _ in range(B):
        i = r.integers(0, nd, nd); out.append(m(sk[i].sum(0), ck[i].sum(0)) / m(sf[i].sum(0), cf[i].sum(0)))
    return np.percentile(out, [2.5, 97.5])

cache = os.path.join(interim, 'freiburg_gb'); os.makedirs(cache, exist_ok=True); T0 = time.time(); BUDGET = 125
def cached_gb(name, S):
    """gradient-boosting test-period error matrix (hours x N) at every station, cached on disk"""
    f = os.path.join(cache, name + '.npy')
    if os.path.exists(f): return np.load(f)
    if time.time() - T0 > BUDGET: print('PAUSED - rerun to continue', flush=True); sys.exit(0)
    E, _ = gb_err(S, list(range(N))); np.save(f, E); print('  fitted', name, round(time.time() - T0), 's', flush=True); return E

rows, picks = [], {}
allh = np.ones(len(W), bool); ix = {s: i for i, s in enumerate(st)}
PLEIN4 = [ix[s] for s in ['FRDREI', 'FRUNIK', 'FRLORE', 'FRLAND']]
EFG = cached_gb('full_loo', list(range(N)))
order_gb = greedy(linear_score_factory(X[sel]), max(KS_GB)); picks['gb_linear_greedy_allhours'] = [st[i] for i in order_gb]
def row(method, hours, label, k, Ek, Ef, mt, **kw):
    lo, hi = boot_ratio(Ek, Ef, mt) if k < N else (np.nan, np.nan)
    return dict(method=method, hours=hours, subset=label, k=k, rmse=score(Ek), mae=float(np.nanmean(np.nanmean(np.abs(Ek), axis=0))),
                rmse_full=score(Ef), ratio=score(Ek) / score(Ef), ratio_lo=lo, ratio_hi=hi, **kw)
for hours, hmask in [('all', allh), ('night', night)]:
    Xs = np.where((sel & hmask)[:, None], X, np.nan)[sel]; Xt = np.where((tst & hmask)[:, None], X, np.nan)[tst]; mt = hmask[tst]
    # ---- IDW
    Ef = idw_all(Xt, range(N))
    order = greedy(lambda S: score(idw_all(Xs, S)), max(KS)); picks[f'idw_greedy_{hours}'] = [st[i] for i in order]
    for k in KS:
        r_ = np.random.default_rng(SEED + k); rnd = [score(idw_all(Xt, r_.choice(N, k, replace=False))) for _ in range(200)]
        rows.append(row('IDW', hours, 'greedy', k, idw_all(Xt, order[:k]), Ef, mt, rmse_random_mean=np.mean(rnd),
                        rmse_random_p05=np.percentile(rnd, 5), rmse_random_p95=np.percentile(rnd, 95)))
    rows.append(row('IDW', hours, 'Plein et al. four', 4, idw_all(Xt, PLEIN4), Ef, mt))
    rows.append(row('IDW', hours, 'full network', N, Ef, Ef, mt))
    # ---- gradient boosting (trained on all selection-period hours; scored on `hours`)
    Efg = np.where(mt[:, None], EFG, np.nan); g = lambda name, S: np.where(mt[:, None], cached_gb(name, S), np.nan)
    rows.append(row('GB', hours, 'Plein et al. four', 4, g('v2_plein4', PLEIN4), Efg, mt))
    for k in KS_GB:
        kw = {}
        if k == 4:
            rnd = [score(g(f'v2_random_k4_draw{d}', list(np.random.default_rng(SEED + d).choice(N, 4, replace=False)))) for d in range(10)]
            kw = dict(rmse_random_mean=np.mean(rnd), rmse_random_p05=np.min(rnd), rmse_random_p95=np.max(rnd))
        rows.append(row('GB', hours, 'greedy', k, g(f'v2_greedy_k{k}', order_gb[:k]), Efg, mt, **kw))
    rows.append(row('GB', hours, 'full network', N, Efg, Efg, mt))
pd.DataFrame(rows).to_csv(os.path.join(res, 'freiburg_thinning.csv'), index=False)
json.dump(picks, open(os.path.join(res, 'freiburg_selected_order.json'), 'w'), indent=1)
print('DONE', flush=True)

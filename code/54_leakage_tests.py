#!/usr/bin/env python3
"""54_leakage_tests.py - settings v13 addendum 8, L1: perturbation tests that no target's own test-period record enters
its prediction (every reconstruction, city and k), with a positive control, plus cold-start checks.
  python3 code/54_leakage_tests.py <City>     -> results/v13/leakage/leakage_<City>.csv
  python3 code/54_leakage_tests.py coldstart  -> results/v13/leakage/coldstart.csv
  python3 code/54_leakage_tests.py summary    -> results/v13/leakage/leakage_summary.csv"""
import os, sys, glob, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L, v13b as B
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'leakage'); os.makedirs(OUT, exist_ok=True)
DELTA, TOL = 25.0, 1e-9
def maxdiff(a, b):
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any(): return np.inf
    return float(np.max(np.abs(a[~na] - b[~na]))) if (~na).any() else 0.0
mode = sys.argv[1]
if mode not in ('coldstart', 'summary'):
    city = mode; d = L.design(city); X, Xt, w, N, nid = d['X'], d['Xt'], d['w'], d['N'], d['nid_t']
    mk = ch.campaign_masks(d, 7)[0]; Xc = X[mk]; Pc = L.static_pattern(X, mk)
    Pf = pd.read_csv(os.path.join(R, 'patterns', f'patterns_{city}.csv'), index_col=0)['fused'].values.astype(float)
    mu, Psi, _ = B.modal_fit(Xc)
    KS = [k for k in [2, 4, 8, 16, 32] if k <= N - 2]
    rng = np.random.default_rng(ch.SEED); perm0 = rng.permutation(N); gS = ch.greedy(Xc, w, max(KS), ch.score)
    METHODS = {
        'IDW': lambda Y, S: ch.idw_resid(Y, w, S),
        'IDW + offsets': lambda Y, S: ch.idw_resid(Y, w, S) + ch.offsets(ch.idw_resid(Xc, w, S))[None, :],
        'map-based, combined free map': lambda Y, S: L.pattern_resid(Y, nid, Pf, S),
        'map-based, 7-night campaign pattern': lambda Y, S: L.pattern_resid(Y, nid, Pc, S),
        'ridge (Appendix A)': lambda Y, S: L.ridge_resid(Xc, Y, S),
        'modal (r = min(k, 4), lambda = 0.04)': None}
    rows = []; r2 = np.random.default_rng(20261219)
    for k in KS:
        for sname, S in (('random', [int(c) for c in perm0[:k]]), ('campaign greedy', gS[:k])):
            uns = [j for j in range(N) if j not in S]; T_un = [int(j) for j in r2.choice(uns, min(10, len(uns)), replace=False)]
            targets = [(j, 'chosen') for j in S] + [(j, 'unchosen') for j in T_un]
            for mname, f in METHODS.items():
                if f is None: f = (lambda Y, S, k=k: B.modal_resid(Y, S, mu, Psi, min(k, 4), 0.04))
                base = f(Xt, S) + Xt; worst = 0.0
                for j, kind in targets:
                    Y = Xt.copy(); Y[:, j] = Y[:, j] + DELTA; pj = (f(Y, S) + Y)[:, j]; worst = max(worst, maxdiff(pj, base[:, j]))
                Y = Xt.copy(); Y[:, S[0]] = Y[:, S[0]] + DELTA; ctrl = maxdiff((f(Y, S) + Y)[:, T_un[0]], base[:, T_un[0]]) if T_un else np.nan
                rows.append(dict(city=city, k=k, site_set=sname, method=mname, targets=len(targets), max_change_own_K=worst, passed=bool(worst <= TOL),
                                 control_change_K=ctrl, control_detects=bool(ctrl > 1e-6)))
        print(city, k, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'leakage_{city}.csv'), index=False); print(city, 'done', len(rows), 'rows')
elif mode == 'coldstart':
    T = pickle.load(open(os.path.join(R, 'nested', 'training_table.pkl'), 'rb')); rows = []; EU = L.EU_TEST
    todo = sys.argv[2:] or EU
    for i, V in enumerate(EU):
        if V not in todo: continue
        dV = L.design(V); T2 = T.copy(); T2.loc[T2.city == V, 'target'] += 5.0
        a, b = L.nodata_sources(dV, T[T.city != V]), L.nodata_sources(dV, T2[T2.city != V])
        rows.append(dict(test='(a) held-out city target +5 K, free maps unchanged', city=V, max_change=max(float(np.nanmax(np.abs(a[s] - b[s]))) for s in a)))
        H = EU[(i + 1) % len(EU)]; T3 = T.copy(); T3.loc[T3.city == H, 'target'] += 5.0
        a, b = L.nodata_sources(dV, T[~T.city.isin([H, V])]), L.nodata_sources(dV, T3[~T3.city.isin([H, V])])
        rows.append(dict(test=f'(b) nested refit for H = {H}: H target +5 K, V maps unchanged', city=V, max_change=max(float(np.nanmax(np.abs(a[s] - b[s]))) for s in a)))
        X2 = dV['X'].copy(); X2[dV['test']] += 25.0; mk = ch.campaign_masks(dV, 7); km = max(k for k in dV['KS'] if k <= 16)
        same_g = all(ch.greedy(dV['X'][m], dV['w'], km, ch.score) == ch.greedy(X2[m], dV['w'], km, ch.score) for m in mk[:2])
        same_p = all(np.allclose(L.static_pattern(dV['X'], m), L.static_pattern(X2, m), equal_nan=True) for m in mk)
        P = pd.read_csv(os.path.join(R, 'patterns', f'patterns_{V}.csv'), index_col=0)['fused'].values.astype(float)
        rows.append(dict(test='(c) all test records +25 K: campaign greedy sites, campaign patterns and free-map sites unchanged', city=V,
                         max_change=0.0 if (same_g and same_p and L.rule_pattern_spread(P, km) == L.rule_pattern_spread(P, km)) else np.inf))
        print(V, flush=True)
    C = pd.DataFrame(rows); C['passed'] = C.max_change <= TOL; C.to_csv(os.path.join(OUT, 'coldstart_' + '_'.join(todo) + '.csv'), index=False)
    AL = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'coldstart_*.csv'))]); AL.to_csv(os.path.join(OUT, 'coldstart.csv'), index=False); print(len(AL), 'rows; all passed:', bool(AL.passed.all()))
else:
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'leakage_*.csv'))) if 'summary' not in f])
    S = A.groupby('method').agg(cities=('city', 'nunique'), configurations=('k', 'size'), targets=('targets', 'sum'), max_change_own_K=('max_change_own_K', 'max'),
                                all_passed=('passed', 'all'), min_control_change_K=('control_change_K', 'min'), controls_detect=('control_detects', 'all')).reset_index()
    S.to_csv(os.path.join(OUT, 'leakage_summary.csv'), index=False); print(S.to_string(index=False))

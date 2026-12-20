#!/usr/bin/env python3
"""61_leakage_extended.py - settings v13 addendum 9, L2: leakage tests with site-specific, time-varying perturbations
(delta_j(t) = u_j + v_j s(t) + e_j(t)), which cannot cancel in anomalies, and with deliberately leaky variants that the
tests must flag (injected-leak controls).
  python3 code/61_leakage_extended.py target <City>   -> results/v13/leakage2/target_<City>.csv
  python3 code/61_leakage_extended.py cold <City>     -> results/v13/leakage2/cold_<City>.csv   (European cities)
  python3 code/61_leakage_extended.py summary"""
import os, sys, glob, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L, v13b as B
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'leakage2'); os.makedirs(OUT, exist_ok=True)
TOL, KT = 1e-9, [2, 4, 8, 16]; CITIES = L.EU_TEST + ['Madison', 'TwinCities']
def delta(shape, seed):
    r = np.random.default_rng(seed); n, m = shape; s = np.cumsum(r.normal(size=n)); s = (s - s.mean()) / s.std()
    return r.uniform(-5, 5, m)[None, :] + r.uniform(-3, 3, m)[None, :] * s[:, None] + r.normal(size=(n, m))
def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any(): return np.inf
    return float(np.max(np.abs(a[~na] - b[~na]))) if (~na).any() else 0.0
def pattern_resid_leaky(X, nid, P, S):
    """deliberately leaky map-based reconstruction: a chosen target is predicted from ALL chosen sites, itself included"""
    Rl = L.pattern_resid(X, nid, P, S)                     # unchosen targets as usual
    nights, inv = np.unique(np.asarray(nid), return_inverse=True)
    Xs = X[:, S]; Ps = P[S]; M = ~np.isnan(Xs); cnt = M.sum(1); mh = np.where(cnt > 0, np.nansum(Xs, 1) / np.maximum(cnt, 1), np.nan)
    pm = np.where(cnt > 0, (M * Ps[None, :]).sum(1) / np.maximum(cnt, 1), np.nan)
    dT = np.where(M, Xs - mh[:, None], 0.0); dP = np.where(M, Ps[None, :] - pm[:, None], 0.0)
    num = np.bincount(inv, (dT * dP).sum(1), len(nights)); den = np.bincount(inv, (dP * dP).sum(1), len(nights))
    a = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0); a = np.where(a > 0, a, 0.0)[inv]
    for j in S: Rl[:, j] = mh + a * (P[j] - pm) - X[:, j]
    return Rl
mode = sys.argv[1]
if mode == 'target':
    city = sys.argv[2]; ci = CITIES.index(city); d = L.design(city); X, Xt, w, N, nid = d['X'], d['Xt'], d['w'], d['N'], d['nid_t']
    mk = ch.campaign_masks(d, 7)[0]; Xc = X[mk]; Pc = L.static_pattern(X, mk)
    Pf = pd.read_csv(os.path.join(R, 'patterns', f'patterns_{city}.csv'), index_col=0)['fused'].values.astype(float); mu, Psi, _ = B.modal_fit(Xc)
    KS = [k for k in KT if k <= N - 2]; gS = ch.greedy(Xc, w, max(KS), ch.score); wl = w.copy(); np.fill_diagonal(wl, 1e3)
    DL = delta(Xt.shape, 20261220 + ci); r2 = np.random.default_rng(20261219); rows = []
    for k in KS:
        S = gS[:k]; uns = [j for j in range(N) if j not in S]; T_un = [int(j) for j in r2.choice(uns, min(10, len(uns)), replace=False)]
        M = {'IDW': (lambda Y: ch.idw_resid(Y, w, S), False), 'IDW + offsets': (lambda Y: ch.idw_resid(Y, w, S) + ch.offsets(ch.idw_resid(Xc, w, S))[None, :], False),
             'map-based, combined free map': (lambda Y: L.pattern_resid(Y, nid, Pf, S), False), 'map-based, 7-night campaign pattern': (lambda Y: L.pattern_resid(Y, nid, Pc, S), False),
             'ridge (Appendix A)': (lambda Y: L.ridge_resid(Xc, Y, S), False), 'modal (r = min(k, 4), lambda = 0.04)': (lambda Y: B.modal_resid(Y, S, mu, Psi, min(k, 4), 0.04), False),
             'LEAKY control: IDW with self-weight': (lambda Y: ch.idw_resid(Y, wl, S), True), 'LEAKY control: map-based, target in its own amplitude': (lambda Y: pattern_resid_leaky(Y, nid, Pf, S), True)}
        for name, (f, leaky) in M.items():
            base = f(Xt) + Xt; worst_ch, worst_un = 0.0, 0.0
            for j in list(S) + T_un:
                Y = Xt.copy(); ok = ~np.isnan(Y[:, j]); Y[ok, j] = Y[ok, j] + DL[ok, j]
                dv = maxdiff((f(Y) + Y)[:, j], base[:, j])
                if j in S: worst_ch = max(worst_ch, dv)
                else: worst_un = max(worst_un, dv)
            Y = Xt.copy(); i = S[0]; ok = ~np.isnan(Y[:, i]); Y[ok, i] += DL[ok, i]; ctrl = maxdiff((f(Y) + Y)[:, T_un[0]], base[:, T_un[0]])
            worst = max(worst_ch, worst_un)
            rows.append(dict(city=city, k=k, method=name, leaky_control=leaky, max_change_chosen=worst_ch, max_change_unchosen=worst_un,
                             flagged=bool(worst > TOL), control_change=ctrl, control_detects=bool(ctrl > 1e-6)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'target_{city}.csv'), index=False); print(city, 'target done', len(rows), flush=True)
elif mode == 'cold':
    H = sys.argv[2]; hi = L.EU_TEST.index(H); T = pickle.load(open(os.path.join(R, 'nested', 'training_table.pkl'), 'rb'))
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'designs', 'designs_*.csv'))])
    SAT = ['landsat_day', 'modis_night', 'ecostress_night']; NOD = ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'urbclim', 'fused']
    dH = L.design(H); XpH = dH['X'] + delta(dH['X'].shape, 20261220 + 100 + hi)
    T2 = T.copy(); T2.loc[T2.city == H, 'target'] = L.static_pattern(XpH, dH['test'])
    rows = []
    # (a) H as held-out city: its maps must not change when its own records change; leaky control trains with H included
    a0, a1 = L.nodata_sources(dH, T[T.city != H]), L.nodata_sources(dH, T2[T2.city != H])
    Fh = dH['F'][ch.FEATS7]
    l0 = L.apply_regression(L.fit_regression(T, L.LC_COLS), Fh); l1 = L.apply_regression(L.fit_regression(T2, L.LC_COLS), Fh)
    rows.append(dict(test='(a) held-out city records perturbed: its free maps', city=H, max_change=max(maxdiff(a0[s], a1[s]) for s in a0), leaky_control_change=maxdiff(l0, l1)))
    # (b) nested selection for H from scratch with H's training rows rebuilt from perturbed records; leaky control adds H's own error
    def crit(Ttab, Xh=None):
        out = {}
        for V in [c for c in L.EU_TEST if c != H]:
            dV = DES[V]; S = L.nodata_sources(dV, Ttab[~Ttab.city.isin([H, V])])
            for s in ('lc_regression', 'free_regression', 'fused'):
                for k in KT:
                    if k in dV['KS']: out[(V, s, k)] = ch.score(L.pattern_resid(dV['Xt'], dV['nid_t'], S[s], L.rule_pattern_spread(S[s], k)))
        E = pd.Series(out); E.index.names = ['V', 'source', 'k']; E = E.reset_index(name='rmse')
        sat = D[D.city.isin([c for c in L.EU_TEST if c != H]) & (D.family == 'A3') & (D.siting == 'pattern_spread') & (D.recon == 'pattern') & D.source.isin(SAT) & D.k.isin(KT)].rename(columns={'city': 'V'})
        E = pd.concat([E, sat[['V', 'source', 'k', 'rmse']]])
        means = E.pivot_table(index=['k', 'V'], columns='source', values='rmse').groupby('k').mean()
        if Xh is not None:                                    # LEAKY: add H's own error (computed on H's records) to the criterion
            Sh = L.nodata_sources(dH, Ttab[Ttab.city != H]); Xt_h = Xh[dH['test']]
            for s in means.columns:
                if s in Sh:
                    for k in means.index: means.loc[k, s] = (means.loc[k, s] * 8 + ch.score(L.pattern_resid(Xt_h, dH['nid_t'], Sh[s], L.rule_pattern_spread(Sh[s], k)))) / 9
        own = D[(D.city == H) & (D.family == 'A3') & (D.siting == 'pattern_spread') & (D.recon == 'pattern')].set_index(['k', 'source']).rmse
        pick = {k: next(s for s in sorted([s for s in NOD if s in means.columns and np.isfinite(means.loc[k, s])], key=lambda s: (means.loc[k, s], NOD.index(s))) if np.isfinite(own.get((k, s), np.nan))) for k in KT}
        return means, pick
    DES = {V: L.design(V) for V in L.EU_TEST if V != H}
    m0, p0 = crit(T); m1, p1 = crit(T2); lm0, _ = crit(T, dH['X']); lm1, _ = crit(T2, XpH)
    rows.append(dict(test='(b) nested selection: criterion and choices with H\'s records perturbed', city=H, max_change=maxdiff(m0.values, m1.values) + (0.0 if p0 == p1 else np.inf),
                     leaky_control_change=maxdiff(lm0.values, lm1.values), choices=str(p0)))
    # (c) every test-period record perturbed: campaign greedy sites, campaign patterns and free-map spread sites unchanged; leaky control = campaign+test pattern
    Xp = dH['X'].copy(); te = dH['test']; Xp[te] = Xp[te] + delta((int(te.sum()), dH['N']), 20261220 + 200 + hi)
    masks = ch.campaign_masks(dH, 7); km = max(k for k in dH['KS'] if k <= 16)
    same_g = all(ch.greedy(dH['X'][m], dH['w'], km, ch.score) == ch.greedy(Xp[m], dH['w'], km, ch.score) for m in masks[:2])
    dp = max(maxdiff(L.static_pattern(dH['X'], m), L.static_pattern(Xp, m)) for m in masks)
    Pf = pd.read_csv(os.path.join(R, 'patterns', f'patterns_{H}.csv'), index_col=0)['fused'].values.astype(float)
    leak = max(maxdiff(L.static_pattern(dH['X'], m | te), L.static_pattern(Xp, m | te)) for m in masks)
    rows.append(dict(test='(c) all test records perturbed: campaign sites and patterns, free-map sites', city=H, max_change=(0.0 if same_g else np.inf) + dp, leaky_control_change=leak))
    C = pd.DataFrame(rows); C['passed'] = C.max_change <= TOL; C['control_detects'] = C.leaky_control_change > 1e-6
    C.to_csv(os.path.join(OUT, f'cold_{H}.csv'), index=False); print(C[['test', 'max_change', 'leaky_control_change', 'passed', 'control_detects']].to_string(index=False), flush=True)
else:
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'target_*.csv'))) if not f.endswith('target_summary.csv')])
    S = A.groupby(['method', 'leaky_control']).agg(cities=('city', 'nunique'), configurations=('k', 'size'), max_change=('max_change_chosen', 'max'),
                                                   max_change_unchosen=('max_change_unchosen', 'max'), flagged_share=('flagged', 'mean'), controls_detect=('control_detects', 'all')).reset_index()
    S.to_csv(os.path.join(OUT, 'target_summary.csv'), index=False); pd.set_option('display.width', 200); print(S.to_string(index=False))
    C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'cold_*.csv'))) if not f.endswith('cold_all.csv')]); C.to_csv(os.path.join(OUT, 'cold_all.csv'), index=False)
    print(C.groupby(C.test.str[:3]).agg(cities=('city', 'nunique'), all_passed=('passed', 'all'), controls_detect=('control_detects', 'all'), max_change=('max_change', 'max'), min_leak=('leaky_control_change', 'min')).to_string())

"""15_review_checks.py - checks and added experiments after an external review (definitions fixed before running
in config/settings_v9_review_2026-11-15.json). Design otherwise as settings v6.
  python3 15_review_checks.py <mode> <interim> <multicity_dir> <City>
Modes (each writes its own file in <multicity_dir>):
  need      sensors needed from k >= 2, per campaign and per random draw, at 10/20/30 % tolerance  -> review_need_<City>.json
  matched   campaigns of 1, 7, 30 nights ending on the same eight nights                            -> review_matched_<City>.csv
  partial   7-night campaigns with temporary sensors at a random subset of m candidates            -> review_partial_<City>.csv
  ridge     ridge reconstruction trained on a 7-night campaign, for sites chosen by every rule      -> review_ridge_<City>.csv
Rules without local data never see a temperature reading from the held-out city."""
import sys, os, json, time, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
mode, interim, out, city = sys.argv[1:5]; KALL = [2, 4, 8, 16, 32]; T0 = time.time()
d = ch.summer_design(interim, city)
if d is None or d['X'].shape[1] < 6: print(city, 'no usable summer'); sys.exit(0)
X = d['X']; w = ch.idw_weights(d['D']); Xt = X[d['test']]; N = X.shape[1]
KS = [k for k in KALL if k <= N - 2]; kmax = min(32, N - 1); area = ch.bbox_area_km2(d['inv'].lat, d['inv'].lon)
nights = pd.DatetimeIndex(sorted(set(d['nid'][d['camp']])))
def curve(order): 
    m = ch.IDW(Xt, w); c = []
    for s in order: m.add(int(s)); c.append(ch.score(m.resid()))
    return c
full = ch.score(ch.idw_resid(Xt, w, range(N)))
def need(c, tol): return next((k for k, v in enumerate(c, 1) if k >= 2 and v <= (1 + tol) * full), None)

if mode == 'need':
    res = dict(city=city, n=N, full=full, kmax=kmax)
    oc = ch.greedy(Xt, w, kmax, ch.score); cc = curve(oc); res['reference'] = {str(t): need(cc, t) for t in (0.1, 0.2, 0.3)}
    rng = np.random.default_rng(ch.SEED); rc = np.array([curve(rng.permutation(N)[:kmax]) for _ in range(200)])
    res['random_mean_curve'] = {str(t): need(rc.mean(0), t) for t in (0.1, 0.2, 0.3)}
    res['random_draws'] = {str(t): [need(r, t) for r in rc] for t in (0.1, 0.2, 0.3)}
    for days in [1, 7, 30]:
        cu = [curve(ch.greedy(X[mk], w, kmax, ch.score)) for mk in ch.campaign_masks(d, days)]
        res[f'campaign_{days}_mean_curve'] = {str(t): need(np.mean(cu, 0), t) for t in (0.1, 0.2, 0.3)}
        res[f'campaign_{days}_each'] = {str(t): [need(c, t) for c in cu] for t in (0.1, 0.2, 0.3)}
    json.dump(res, open(os.path.join(out, f'review_need_{city}.json'), 'w'), indent=1)

if mode == 'matched':
    ends = np.unique(np.linspace(29, len(nights) - 1, 8).round().astype(int)); rows = []
    oc = ch.greedy(Xt, w, kmax, ch.score); ref = {k: ch.score(ch.idw_resid(Xt, w, oc[:k])) for k in KS}
    for days in [1, 7, 30]:
        for rep, e in enumerate(ends):
            mk = d['camp'] & (d['nid'] > nights[e] - pd.Timedelta(days=days)) & (d['nid'] <= nights[e]); o = ch.greedy(X[mk], w, kmax, ch.score)
            for k in KS:
                r = ch.score(ch.idw_resid(Xt, w, o[:k])); rows.append(dict(city=city, rule=f'{days}-night matched', rep=rep, end_night=str(nights[e].date()), k=k, rmse=r, gap=r - ref[k]))
    pd.DataFrame(rows).to_csv(os.path.join(out, f'review_matched_{city}.csv'), index=False)

if mode == 'partial':
    rng = np.random.default_rng(ch.SEED); rows = []; camps = ch.campaign_masks(d, 7)
    oc = ch.greedy(Xt, w, kmax, ch.score); ref = {k: ch.score(ch.idw_resid(Xt, w, oc[:k])) for k in KS}
    for m in [10, 20, 40]:
        if m > N - 2: continue
        for rep, mk in enumerate(camps):
            for sub_i in range(10):
                sub = np.sort(rng.choice(N, m, replace=False)); Xc = X[mk][:, sub]; ws = w[np.ix_(sub, sub)]
                o = [int(sub[i]) for i in ch.greedy(Xc, ws, min(kmax, m - 1), ch.score)]
                for k in [k for k in KS if k <= m - 2]:
                    r = ch.score(ch.idw_resid(Xt, w, o[:k])); rows.append(dict(city=city, rule=f'7-night campaign at {m} sites', m=m, rep=rep, subset=sub_i, k=k, rmse=r, gap=r - ref[k]))
    pd.DataFrame(rows).to_csv(os.path.join(out, f'review_partial_{city}.csv'), index=False)

if mode == 'ridge':
    LAM = 1.0
    def design(Z):
        m = np.nanmean(Z, 1); return m, np.where(np.isnan(Z), 0.0, Z - m[:, None])
    def fit_predict(Xc, cols, targets):
        """ridge of (target - mean of chosen) on deviations of the chosen sites; returns predictions on the test period"""
        mc, Dc = design(Xc[:, cols]); mt, Dt = design(Xt[:, cols]); A = np.column_stack([np.ones(len(mc)), Dc]); At = np.column_stack([np.ones(len(mt)), Dt])
        pen = LAM * np.eye(A.shape[1]); pen[0, 0] = 0.0; ok = ~np.isnan(mc); P = np.full((Xt.shape[0], len(targets)), np.nan)
        Y = Xc[:, targets] - mc[:, None]; comp = ~np.isnan(Y[ok]).any(0) if ok.any() else np.zeros(len(targets), bool)
        if comp.any():
            Ao = A[ok]; B = np.linalg.solve(Ao.T @ Ao + pen, Ao.T @ Y[ok][:, comp]); P[:, comp] = mt[:, None] + At @ B
        for i in np.where(~comp)[0]:
            r = ok & ~np.isnan(Y[:, i])
            if r.sum() < 5: P[:, i] = mt; continue          # too little campaign data at this target: mean of the chosen sites
            b = np.linalg.solve(A[r].T @ A[r] + pen, A[r].T @ Y[r, i]); P[:, i] = mt + At @ b
        return P
    def ridge_resid(Xc, S):
        S = [int(s) for s in S]; R = np.full(Xt.shape, np.nan); others = [j for j in range(N) if j not in S]
        if others: R[:, others] = fit_predict(Xc, S, others) - Xt[:, others]
        for j in S:
            Sj = [c for c in S if c != j]
            if Sj: R[:, j] = fit_predict(Xc, Sj, [j])[:, 0] - Xt[:, j]
        return R
    camps7 = [X[m] for m in ch.campaign_masks(d, 7)]; rows = []
    def ev(S, camps):
        Ri = ch.idw_resid(Xt, w, S)
        return dict(rmse_idw=ch.score(Ri), rmse_offset=float(np.mean([ch.score(Ri + ch.offsets(ch.idw_resid(Xc, w, S))[None, :]) for Xc in camps])),
                    rmse_ridge=float(np.mean([ch.score(ridge_resid(Xc, S)) for Xc in camps])))
    add = lambda rule, rep, k, r: rows.append(dict(city=city, rule=rule, rep=rep, k=k, **r))
    oc = ch.greedy(Xt, w, kmax, ch.score)
    for k in KS: add('greedy on test period', 0, k, ev(oc[:k], camps7))
    rng = np.random.default_rng(ch.SEED); perms = [rng.permutation(N) for _ in range(200)][:50]
    for k in KS:
        e = [ev(p[:k], camps7) for p in perms]; add('random', 0, k, {m: float(np.mean([x[m] for x in e])) for m in e[0]})
    lat, lon = d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float); oms = ch.max_spread(d['D'], kmax, lat, lon)
    A = {'maximum spread': lambda k: oms[:k], 'land-cover strata': lambda k: ch.rule_strata(d['F'], k), 'edge rule': lambda k: ch.rule_edge(d['F'], d['D'], k, area),
         'map clusters': lambda k: ch.rule_clusters(d['F'], k), 'climate-zone strata': lambda k: ch.rule_lcz_strata(d['F'], d['D'], k)}
    for name, fn in A.items():
        for k in KS: add(name, 0, k, ev(fn(k), camps7))
    for rep, mk in enumerate(ch.campaign_masks(d, 7)):
        Xc = X[mk]; o = ch.greedy(Xc, w, kmax, ch.score)
        for k in KS: add('7-night campaign', rep, k, ev(o[:k], [Xc]))
    rows.append(dict(city=city, rule='full network', rep=0, k=N, **ev(range(N), camps7)))
    pd.DataFrame(rows).to_csv(os.path.join(out, f'review_ridge_{city}.csv'), index=False)
print(json.dumps(dict(city=city, mode=mode, n=N, seconds=round(time.time() - T0))))

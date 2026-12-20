#!/usr/bin/env python3
"""57_equal_budget.py - settings v13 addendum 8, E1: exactly matched logger-night budgets (140: 10 x 14 vs 20 x 7;
280: 20 x 14 vs 40 x 7), placement and calibration benefits, errors at measured and unmeasured candidates.
  CITYHEAT_CACHE=results/v13/_greedy_cache python3 code/57_equal_budget.py <City>  -> results/v13/equal_budget/eb_<City>.csv
  python3 code/57_equal_budget.py summary"""
import os, sys, glob, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'equal_budget'); os.makedirs(OUT, exist_ok=True)
BUDGETS = {140: [(10, 14), (20, 7)], 280: [(20, 14), (40, 7)]}; KB = {140: [2, 4, 8], 280: [2, 4, 8, 16]}; NDRAW = 20
if sys.argv[1] != 'summary':
    city = sys.argv[1]; t0 = time.time(); d = L.design(city); X, Xt, w, N = d['X'], d['Xt'], d['w'], d['N']
    subs = L.partial_subsets(N, len(ch.campaign_masks(d, 7))); rows = []
    def errs(Rr, meas):
        sr = ch.station_rmse(Rr); return float(np.nanmean(sr)), float(np.nanmean(sr[meas])), float(np.nanmean(sr[~meas])) if (~meas).any() else np.nan
    for B, arms in BUDGETS.items():
        if any(m > N - 2 for m, n in arms): continue
        for m, n in arms:
            masks = ch.campaign_masks(d, n)
            for (mm, rep, s), sub in subs.items():
                if mm != m: continue
                Xc = X[masks[rep]]; meas = np.isin(np.arange(N), sub); kmx = min(max(KB[B]), m - 2)
                G = [int(sub[i]) for i in ch.greedy(Xc[:, sub], w[np.ix_(sub, sub)], kmx, ch.score)]
                rng = np.random.default_rng([20261219, m, n, rep, s]); draws = [[int(c) for c in rng.permutation(sub)] for _ in range(NDRAW)]
                for k in [k for k in KB[B] if k <= m - 2]:
                    out = {}
                    for name, Ss in (('greedy', [G[:k]]), ('random', [dr[:k] for dr in draws])):
                        e_idw, e_off = [], []
                        for S in Ss:
                            Rt = ch.idw_resid(Xt, w, S); off = np.where(meas, ch.offsets(ch.idw_resid(Xc, w, S)), 0.0)
                            e_idw.append(errs(Rt, meas)); e_off.append(errs(Rt + off[None, :], meas))
                        for tag, e in (('idw', e_idw), ('offsets', e_off)):
                            a = np.nanmean(np.array(e), 0); out.update({f'{name}_{tag}_all': a[0], f'{name}_{tag}_measured': a[1], f'{name}_{tag}_unmeasured': a[2]})
                    rows.append(dict(city=city, budget=B, loggers=m, nights=n, campaign=rep, subset=s, k=k, **out))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'eb_{city}.csv'), index=False); print(city, len(rows), f'{time.time() - t0:.0f} s', flush=True)
else:
    from scipy.stats import binomtest
    A = pd.concat([pd.read_csv(f) for f in [f for f in glob.glob(os.path.join(OUT, 'eb_*.csv')) if os.path.basename(f) not in ('eb_city_means.csv', 'eb_summary.csv')]])
    val = [c for c in A.columns if c.startswith(('greedy_', 'random_'))]
    M = A.groupby(['city', 'budget', 'loggers', 'nights', 'k'])[val].mean().reset_index(); M.to_csv(os.path.join(OUT, 'eb_city_means.csv'), index=False)
    for where in ('all', 'measured', 'unmeasured'):
        M[f'placement_{where}'] = M[f'random_idw_{where}'] - M[f'greedy_idw_{where}']; M[f'calibration_{where}'] = M[f'greedy_idw_{where}'] - M[f'greedy_offsets_{where}']
    rows = []
    for grp, cs in (('Europe', L.EU_TEST), ('US', ['Madison', 'TwinCities'])):
        for B, arms in BUDGETS.items():
            (m1, n1), (m2, n2) = arms
            for k in KB[B]:
                a = M[(M.budget == B) & (M.loggers == m1) & (M.k == k) & M.city.isin(cs)].set_index('city'); b = M[(M.budget == B) & (M.loggers == m2) & (M.k == k) & M.city.isin(cs)].set_index('city')
                j = a.index.intersection(b.index)
                if not len(j): continue
                dd = (b.loc[j, 'greedy_offsets_all'] - a.loc[j, 'greedy_offsets_all']); bt = int((dd < 0).sum())
                rows.append(dict(group=grp, budget=B, k=k, cities=len(j), more_loggers=f'{m2}x{n2}', more_nights=f'{m1}x{n1}',
                                 err_more_loggers=float(b.loc[j, 'greedy_offsets_all'].mean()), err_more_nights=float(a.loc[j, 'greedy_offsets_all'].mean()),
                                 cities_more_loggers_better=bt, p_sign=binomtest(bt, int((dd != 0).sum())).pvalue if (dd != 0).any() else np.nan,
                                 placement_more_loggers=float(b.loc[j, 'placement_all'].mean()), placement_more_nights=float(a.loc[j, 'placement_all'].mean()),
                                 calibration_more_loggers=float(b.loc[j, 'calibration_all'].mean()), calibration_more_nights=float(a.loc[j, 'calibration_all'].mean()),
                                 unmeasured_more_loggers=float(b.loc[j, 'greedy_offsets_unmeasured'].mean()), unmeasured_more_nights=float(a.loc[j, 'greedy_offsets_unmeasured'].mean()),
                                 measured_more_loggers=float(b.loc[j, 'greedy_offsets_measured'].mean()), measured_more_nights=float(a.loc[j, 'greedy_offsets_measured'].mean()),
                                 random_idw_more_loggers=float(b.loc[j, 'random_idw_all'].mean()), random_idw_more_nights=float(a.loc[j, 'random_idw_all'].mean())))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'eb_summary.csv'), index=False); pd.set_option('display.width', 250); print(S.round(3).T.to_string())

#!/usr/bin/env python3
"""53_audit_analyses.py - settings v13 addendum 7: exploratory analyses H01, H02, H08 and the checks A05 (prediction
availability) and A06 (feasibility), per city; 'summary' writes the tables.
  python3 code/53_audit_analyses.py <City>      -> results/v13/audit/audit_<City>.json and h01_<City>.csv
  python3 code/53_audit_analyses.py summary     -> results/v13/audit/*.csv
"""
import os, sys, json, glob, itertools, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'audit'); KT = [2, 4, 8, 16]
FREE = ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused']
def amplitudes(X, nid, P, S):
    """nightly amplitude a_n of Eq. (5) fitted on the chosen sites S (as in v13lib.pattern_resid for unselected targets)"""
    nights, inv = np.unique(np.asarray(nid), return_inverse=True); Xs = X[:, S]; Ps = P[S]; M = ~np.isnan(Xs); cnt = M.sum(1)
    mh = np.where(cnt > 0, np.nansum(Xs, 1) / np.maximum(cnt, 1), np.nan); pm = np.where(cnt > 0, (M * Ps[None, :]).sum(1) / np.maximum(cnt, 1), np.nan)
    dT = np.where(M, Xs - mh[:, None], 0.0); dP = np.where(M, Ps[None, :] - pm[:, None], 0.0)
    num = np.bincount(inv, (dT * dP).sum(1), len(nights)); den = np.bincount(inv, (dP * dP).sum(1), len(nights)); two = np.bincount(inv, (cnt >= 2).astype(float), len(nights)) > 0
    a = np.where((den > 0) & two, num / np.where(den > 0, den, 1), 0.0); return np.where(a > 0, a, 0.0)
def avail(R_, Xt):
    obs = ~np.isnan(Xt); return float((~np.isnan(R_) & obs).sum() / obs.sum())
if sys.argv[1] != 'summary':
    city = sys.argv[1]; d = L.design(city); X, Xt, w, N, nid = d['X'], d['Xt'], d['w'], d['N'], d['nid_t']
    KS = [k for k in KT if k in d['KS']]; T = d['pattern_test']
    P0 = pd.read_csv(os.path.join(R, 'patterns', f'patterns_{city}.csv'), index_col=0)
    D = pd.read_csv(os.path.join(R, 'designs', f'designs_{city}.csv'))
    rand_idw = D[(D.family == 'comparator') & (D.siting == 'random') & (D.recon == 'idw')].set_index('k').rmse
    rows = []
    # ---- H01: map agreement vs design value, per free source and k (map-based, pattern_spread)
    for src in [s for s in FREE if s in P0]:
        P = P0[src].values.astype(float); rho = spearmanr(P, T, nan_policy='omit').correlation
        rP, rT = (rankdata(P) - 1) / (N - 1), (rankdata(T) - 1) / (N - 1)
        for k in KS:
            S = L.rule_pattern_spread(P, k); e = D[(D.family == 'A3') & (D.source == src) & (D.siting == 'pattern_spread') & (D.recon == 'pattern') & (D.k == k)].rmse
            rows.append(dict(city=city, source=src, k=k, spearman=rho, skill=100 * (1 - float(e.iloc[0]) / float(rand_idw[k])) if len(e) else np.nan,
                             contrast_recovered=float((T[S].max() - T[S].min()) / (np.nanmax(T) - np.nanmin(T))), rank_displacement=float(np.mean(np.abs(rP[S] - rT[S])))))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'h01_{city}.csv'), index=False)
    out = dict(city=city, N=int(N), KS=KS)
    # ---- H02: pattern information I(S) for fused and campaign_7 patterns, spread vs 200 random draws
    rng = np.random.default_rng(ch.SEED); perms = [rng.permutation(N) for _ in range(200)]
    masks7 = ch.campaign_masks(d, 7); Xc7 = [X[m] for m in masks7]; cpat = L.campaign_patterns(d, 7)
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v); I = lambda zz, S: float(np.sum((zz[S] - zz[S].mean()) ** 2))
    h02 = {}
    for name in ('fused', 'campaign_7'):
        for k in [2, 4]:
            if name == 'fused':
                P = P0['fused'].values.astype(float); zz = z(P); Ssp = L.rule_pattern_spread(P, k)
                sp = dict(I=I(zz, Ssp), rmse=ch.score(L.pattern_resid(Xt, nid, P, Ssp)), zero_amp=float(np.mean(amplitudes(Xt, nid, P, Ssp) == 0)))
                rr = [(I(zz, p[:k]), ch.score(L.pattern_resid(Xt, nid, P, p[:k])), float(np.mean(amplitudes(Xt, nid, P, p[:k]) == 0))) for p in perms]
            else:
                sps = []; rr = []
                for r, Pc in enumerate(cpat):
                    zz = z(Pc); Ssp = L.rule_pattern_spread(Pc, k); sps.append((I(zz, Ssp), ch.score(L.pattern_resid(Xt, nid, Pc, Ssp)), float(np.mean(amplitudes(Xt, nid, Pc, Ssp) == 0))))
                for i, p in enumerate(perms):
                    Pc = cpat[i % len(cpat)]; zz = z(Pc); rr.append((I(zz, p[:k]), ch.score(L.pattern_resid(Xt, nid, Pc, p[:k])), float(np.mean(amplitudes(Xt, nid, Pc, p[:k]) == 0))))
                sp = dict(I=float(np.mean([s[0] for s in sps])), rmse=float(np.mean([s[1] for s in sps])), zero_amp=float(np.mean([s[2] for s in sps])))
            rr = np.array(rr); fin = np.isfinite(rr[:, 1])
            h02[f'{name}_k{k}'] = dict(spread=sp, random_I_median=float(np.median(rr[:, 0])), random_rmse_mean=float(np.nanmean(rr[:, 1])), random_zero_amp=float(np.mean(rr[:, 2])),
                                       rho_I_rmse_random=float(spearmanr(rr[fin, 0], rr[fin, 1]).correlation))
    out['H02'] = h02
    # ---- H08: stability of greedy campaign sites across the eight 7-night campaigns
    camp_S = [ch.greedy(Xc, w, max(KS), ch.score) for Xc in Xc7]; r2 = np.random.default_rng(L.SEED_NEW); h08 = {}
    for k in KS:
        sets = [set(s[:k]) for s in camp_S]; jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
        rj = []
        for _ in range(10000):
            a = set(r2.choice(N, k, replace=False)); b = set(r2.choice(N, k, replace=False)); rj.append(len(a & b) / len(a | b))
        errs = [ch.score(ch.idw_resid(Xt, w, s[:k]) + ch.offsets(ch.idw_resid(Xc7[r], w, s[:k]))[None, :]) for r, s in enumerate(camp_S)]
        h08[str(k)] = dict(jaccard_mean=float(np.mean(jac)), jaccard_random=float(np.mean(rj)), n_distinct_sites=int(len(set().union(*sets))),
                           error_mean=float(np.mean(errs)), error_min=float(np.min(errs)), error_max=float(np.max(errs)), error_cv=float(np.std(errs) / np.mean(errs)))
    out['H08'] = h08
    # ---- A05: prediction availability (share of observed target hours with a prediction)
    ch_ = pd.read_csv(os.path.join(R, 'stats', 'P1_choices.csv')); USF = {2: 'landsat_day', 4: 'fused', 8: 'fused', 16: 'fused'}; a05 = {}
    for k in KS:
        src = ch_[(ch_.city == city) & (ch_.k == k)].chosen.iloc[0] if city in L.EU_TEST else USF[k]; P = P0[src].values.astype(float)
        a05[str(k)] = dict(free=avail(L.pattern_resid(Xt, nid, P, L.rule_pattern_spread(P, k)), Xt), random=float(np.mean([avail(ch.idw_resid(Xt, w, p[:k]), Xt) for p in perms[:50]])),
                           campaign=float(np.mean([avail(ch.idw_resid(Xt, w, s[:k]), Xt) for s in camp_S])))
    out['A05'] = a05
    json.dump(out, open(os.path.join(OUT, f'audit_{city}.json'), 'w'), indent=1); print(city, 'done', flush=True)
else:
    EU = L.EU_TEST; US = ['Madison', 'TwinCities']
    H1 = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'h01_*.csv'))]); H1.to_csv(os.path.join(OUT, 'H01_all.csv'), index=False)
    rows = []
    for k in KT:
        g = H1[(H1.k == k) & H1.city.isin(EU)].dropna()
        rows.append(dict(k=k, n=len(g), rho_spearman_vs_skill=spearmanr(g.spearman, g.skill).correlation, rho_contrast_vs_skill=spearmanr(g.contrast_recovered, g.skill).correlation,
                         rho_displacement_vs_skill=spearmanr(g.rank_displacement, g.skill).correlation, share_skill_pos_when_spearman_ge_0p6=float((g[g.spearman >= 0.6].skill > 0).mean()),
                         n_spearman_ge_0p6=int((g.spearman >= 0.6).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'H01_summary.csv'), index=False); print(pd.DataFrame(rows).round(2).to_string(index=False))
    J = {c: json.load(open(os.path.join(OUT, f'audit_{c}.json'))) for c in EU + US if os.path.exists(os.path.join(OUT, f'audit_{c}.json'))}
    h2 = pd.DataFrame([dict(city=c, case=key, I_spread=v['spread']['I'], I_random_median=v['random_I_median'], rmse_spread=v['spread']['rmse'], rmse_random=v['random_rmse_mean'],
                            zero_amp_spread=v['spread']['zero_amp'], zero_amp_random=v['random_zero_amp'], rho_I_rmse_random=v['rho_I_rmse_random']) for c, j in J.items() for key, v in j['H02'].items()])
    h2.to_csv(os.path.join(OUT, 'H02_all.csv'), index=False); print(h2.groupby('case')[['I_spread', 'I_random_median', 'rmse_spread', 'rmse_random', 'zero_amp_spread', 'zero_amp_random', 'rho_I_rmse_random']].median().round(3).to_string())
    h8 = pd.DataFrame([dict(city=c, k=int(k), **v) for c, j in J.items() for k, v in j['H08'].items()]); h8.to_csv(os.path.join(OUT, 'H08_all.csv'), index=False)
    print(h8.groupby('k')[['jaccard_mean', 'jaccard_random', 'error_cv']].median().round(3).to_string()); print(h8.pivot(index='city', columns='k', values='jaccard_mean').round(2).to_string())
    a5 = pd.DataFrame([dict(city=c, k=int(k), **v) for c, j in J.items() for k, v in j['A05'].items()]); a5.to_csv(os.path.join(OUT, 'A05_availability.csv'), index=False)
    print('A05 min availability:', a5[['free', 'random', 'campaign']].min().round(4).to_dict())
    # A06 feasibility
    LD = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'ldo', 'ldo_*.csv'))]); nb = LD[LD.design == 'campaign_greedy_idw'].groupby(['city', 'k']).block.nunique()
    rows = []
    for c in EU + US:
        n = J[c]['N'] if c in J else np.nan
        rows.append(dict(city=c, candidates=n, k_feasible=','.join(str(k) for k in KT if k <= n - 2), partial_campaigns=','.join(str(m) for m in (10, 20, 40) if m <= n - 2),
                         ldo_blocks_k16=int(nb.get((c, 16), 0)), ldo_blocks_k8=int(nb.get((c, 8), 0)), b5_max_k_with_10_loggers=8, threshold_search_max_k=int(min(32, n - 1))))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'A06_feasibility.csv'), index=False); print(pd.DataFrame(rows).to_string(index=False))

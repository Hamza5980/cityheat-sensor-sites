#!/usr/bin/env python3
"""55_qr_modal.py - settings v13 addendum 8, Q1: random, native POD-QR and campaign-greedy placement, each under plain IDW,
IDW with campaign offsets (reference) and the native modal reconstruction (rank and penalty by leave-one-night-out CV
inside each 7-night campaign).
  CITYHEAT_CACHE=results/v13/_greedy_cache python3 code/55_qr_modal.py <City> <k>  -> results/v13/qr_modal/qrm_<City>_k<k>.csv
  python3 code/55_qr_modal.py summary                                             -> results/v13/qr_modal/qrm_summary.csv"""
import os, sys, glob, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L, v13b as B
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'qr_modal'); os.makedirs(OUT, exist_ok=True)
if sys.argv[1] != 'summary':
    city, k = sys.argv[1], int(sys.argv[2]); t0 = time.time(); d = L.design(city); X, Xt, w, N = d['X'], d['Xt'], d['w'], d['N']
    if k > N - 2: sys.exit(0)
    masks = ch.campaign_masks(d, 7); C = []
    for mk in masks:
        Xc = X[mk]; nidc = np.asarray(d['nid'][mk]); mu, Psi, _ = B.modal_fit(Xc)
        C.append(dict(Xc=Xc, nid=nidc, folds=B.make_folds(Xc, nidc), mu=mu, Psi=Psi, greedy=ch.greedy(Xc, w, min(16, N - 2), ch.score)))
    rng = np.random.default_rng(ch.SEED); perms = [rng.permutation(N) for _ in range(200)][:50]
    sets = [('random', i % len(C), i, [int(c) for c in p[:k]]) for i, p in enumerate(perms)]
    sets += [('QR (native POD)', r, None, B.native_qr(c['Xc'], k)) for r, c in enumerate(C)]
    sets += [('campaign greedy', r, None, c['greedy'][:k]) for r, c in enumerate(C)]
    rows = []
    for pl, r, draw, S in sets:
        c = C[r]; Ri = ch.idw_resid(Xt, w, S); off = ch.offsets(ch.idw_resid(c['Xc'], w, S))
        cv = B.modal_cv(c['Xc'], c['nid'], S, k, folds=c['folds'])
        Rm = B.modal_resid(Xt, S, c['mu'], c['Psi'], cv[1], cv[2])
        rows.append(dict(city=city, k=k, placement=pl, campaign=r, draw=draw, idw=ch.score(Ri), idw_offsets=ch.score(Ri + off[None, :]),
                         modal=ch.score(Rm), modal_rank=cv[1], modal_lambda=cv[2], modal_cv_error=cv[0], modal_missing_share=float(np.isnan(Rm).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'qrm_{city}_k{k}.csv'), index=False); print(city, k, f'{time.time() - t0:.0f} s', flush=True)
else:
    from scipy.stats import binomtest
    A = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'qrm_*_k*.csv'))])
    M = A.groupby(['city', 'k', 'placement'])[['idw', 'idw_offsets', 'modal']].mean().reset_index(); M.to_csv(os.path.join(OUT, 'qrm_city_means.csv'), index=False)
    EU = L.EU_TEST; rows = []
    for grp, cs in (('Europe', EU), ('US', ['Madison', 'TwinCities'])):
        for k in [2, 4, 8, 16]:
            for rec in ('idw', 'idw_offsets', 'modal'):
                P = M[(M.k == k) & M.city.isin(cs)].pivot(index='city', columns='placement', values=rec)
                for pl in P.columns:
                    row = dict(group=grp, k=k, reconstruction=rec, placement=pl, cities=int(P[pl].notna().sum()), mean_error=float(P[pl].mean()))
                    if pl != 'random':
                        dd = (P[pl] - P['random']).dropna(); b = int((dd < 0).sum()); n = int((dd != 0).sum())
                        row.update(better_than_random=b, worse_than_random=int((dd > 0).sum()), p_sign=binomtest(b, n).pvalue if n else np.nan, median_ratio=float((P[pl] / P['random']).median()))
                    rows.append(row)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'qrm_summary.csv'), index=False)
    pd.set_option('display.width', 220); print(S.round(3).to_string(index=False))
    sel = A.groupby(['k', 'placement']).agg(rank_median=('modal_rank', 'median'), lambda_at_max_share=('modal_lambda', lambda v: float((v == max(B.LAMBDAS)).mean())), missing=('modal_missing_share', 'max'))
    print(sel.round(3).to_string()); sel.to_csv(os.path.join(OUT, 'qrm_hyperparameters.csv'))

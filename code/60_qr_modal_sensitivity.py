#!/usr/bin/env python3
"""60_qr_modal_sensitivity.py - settings v13 addendum 9, Q2: the addendum 8 QR/modal comparison (code 55) with a wider
penalty grid, and with the modal rank restricted to k - 1; everything else unchanged and chosen on campaign data only.
  CITYHEAT_CACHE=results/v13/_greedy_cache python3 code/60_qr_modal_sensitivity.py <City> <k> <wide|wide_rank_k_minus_1>
  python3 code/60_qr_modal_sensitivity.py summary"""
import os, sys, glob, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L, v13b as B
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'qr_modal2'); os.makedirs(OUT, exist_ok=True)
LAMW = [0.0, 0.01, 0.04, 0.25, 1.0, 4.0, 16.0, 64.0]
if sys.argv[1] != 'summary':
    city, k, var = sys.argv[1], int(sys.argv[2]), sys.argv[3]; assert var in ('wide', 'wide_rank_k_minus_1')
    t0 = time.time(); d = L.design(city); X, Xt, w, N = d['X'], d['Xt'], d['w'], d['N']
    if k > N - 2: sys.exit(0)
    rmax = k if var == 'wide' else max(1, k - 1)
    C = []
    for mk in ch.campaign_masks(d, 7):
        Xc = X[mk]; nidc = np.asarray(d['nid'][mk]); mu, Psi, _ = B.modal_fit(Xc)
        C.append(dict(Xc=Xc, nid=nidc, folds=B.make_folds(Xc, nidc), mu=mu, Psi=Psi, greedy=ch.greedy(Xc, w, min(16, N - 2), ch.score)))
    rng = np.random.default_rng(ch.SEED); perms = [rng.permutation(N) for _ in range(200)][:50]
    sets = [('random', i % len(C), [int(c) for c in p[:k]]) for i, p in enumerate(perms)]
    sets += [('QR (native POD)', r, B.native_qr(c['Xc'], k)) for r, c in enumerate(C)] + [('campaign greedy', r, c['greedy'][:k]) for r, c in enumerate(C)]
    rows = []
    for pl, r, S in sets:
        c = C[r]; cv = B.modal_cv(c['Xc'], c['nid'], S, rmax, lambdas=LAMW, folds=c['folds'])
        rows.append(dict(city=city, k=k, variant=var, placement=pl, campaign=r, modal=ch.score(B.modal_resid(Xt, S, c['mu'], c['Psi'], cv[1], cv[2])),
                         rank=cv[1], rank_max=rmax, lam=cv[2], cv_error=cv[0]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'q2_{city}_k{k}_{var}.csv'), index=False); print(city, k, var, f'{time.time() - t0:.0f} s', flush=True)
else:
    from scipy.stats import binomtest
    A = pd.concat([pd.read_csv(f) for f in [f for f in glob.glob(os.path.join(OUT, 'q2_*_k*.csv'))]])
    M = A.groupby(['variant', 'city', 'k', 'placement']).modal.mean().reset_index(); rows = []
    for var in ('wide', 'wide_rank_k_minus_1'):
        for grp, cs in (('Europe', L.EU_TEST), ('US', ['Madison', 'TwinCities'])):
            for k in [2, 4, 8, 16]:
                P = M[(M.variant == var) & (M.k == k) & M.city.isin(cs)].pivot(index='city', columns='placement', values='modal')
                for pl in P.columns:
                    row = dict(variant=var, group=grp, k=k, placement=pl, cities=int(P[pl].notna().sum()), mean_error=float(P[pl].mean()))
                    if pl != 'random':
                        dd = (P[pl] - P['random']).dropna(); b = int((dd < 0).sum()); n = int((dd != 0).sum())
                        row.update(better_than_random=b, worse_than_random=int((dd > 0).sum()), p_sign=binomtest(b, n).pvalue if n else np.nan, median_ratio=float((P[pl] / P['random']).median()))
                    rows.append(row)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'q2_summary.csv'), index=False); pd.set_option('display.width', 220); print(S.round(3).to_string(index=False))
    H = A.groupby(['variant', 'k', 'placement']).agg(lambda_max_share=('lam', lambda v: float((v == max(LAMW)).mean())), rank_max_share=('rank', lambda v: np.nan),
                                                      rank_median=('rank', 'median')).reset_index()
    H['rank_max_share'] = [float((A[(A.variant == r.variant) & (A.k == r.k) & (A.placement == r.placement)].pipe(lambda g: (g['rank'] == g.rank_max).mean()))) for _, r in H.iterrows()]
    H.to_csv(os.path.join(OUT, 'q2_hyperparameters.csv'), index=False); print(H.round(3).to_string(index=False))

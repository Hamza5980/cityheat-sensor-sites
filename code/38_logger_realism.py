#!/usr/bin/env python3
"""38_logger_realism.py - settings v13 logger_realism: B1 (bias and noise on campaign loggers, contrast P3, gate G4)
and B2 (noise floor from the co-located pairs merged by settings v6). Addendum 4 fixes the details.

B1  For each 7-night campaign (the eight of settings v6), each sd_b in 0, 0.1, 0.2, 0.3, 0.5 K and sd_e in 0, 0.1, 0.3 K,
    and 20 replicates (1 for sd_b = sd_e = 0): every candidate's campaign record gets a fixed bias b ~ N(0, sd_b^2)
    (one draw per replicate and station, the same logger in every campaign timing) plus an independent error
    e ~ N(0, sd_e^2) per campaign hour. Sites are re-chosen on the noisy campaign (greedy IDW, best-pair start, up to
    k = 16) and offsets recomputed from it; the test period keeps the real records.
    uncalibrated = plain IDW at the chosen sites; calibrated = plus offsets from the noisy campaign.
B2  night RMSD and mean difference of each pair of stations within 30 m (merged by settings v6) over the city's test window.
Output: results/v13/logger/logger_<City>.csv (one row per sd_b, sd_e, replicate, campaign, k), noise_floor.csv
Run from the 'City Heat' folder:  python3 code/38_logger_realism.py <City> [workers]     |   python3 code/38_logger_realism.py floor
"""
import os, sys, time, itertools, warnings
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

SDB, SDE, REPS, KMAX = [0.0, 0.1, 0.2, 0.3, 0.5], [0.0, 0.1, 0.3], 20, 16
OUT = os.path.join(L.ROOT, 'results', 'v13', 'logger')
G = {}

def init(city):
    d = L.design(city); G.update(d=d, masks=ch.campaign_masks(d, 7), KS=[k for k in d['KS'] if k <= KMAX], kmax=min(KMAX, d['N'] - 1),
                                 ci=(L.EU_TEST + ['Madison', 'TwinCities']).index(city))

def task(args):
    ib, ie, rep = args; d = G['d']; X, Xt, w, N = d['X'], d['Xt'], d['w'], d['N']
    rng = np.random.default_rng([L.SEED_NEW, G['ci'], ib, ie, rep]); b = rng.normal(0, SDB[ib], N) if SDB[ib] > 0 else np.zeros(N)
    out = []
    for r, mk in enumerate(G['masks']):
        Xc = X[mk]; e = rng.normal(0, SDE[ie], Xc.shape) if SDE[ie] > 0 else 0.0
        Xn = Xc + b[None, :] + e                                     # NaN stays NaN
        S = ch.greedy(Xn, w, G['kmax'], ch.score)
        for k in G['KS']:
            R = ch.idw_resid(Xt, w, S[:k]); Ro = R + ch.offsets(ch.idw_resid(Xn, w, S[:k]))[None, :]
            out.append(dict(sd_b=SDB[ib], sd_e=SDE[ie], rep=rep, campaign=r, k=k, uncalibrated=ch.score(R), calibrated=ch.score(Ro)))
    return out

def run_city(city, workers):
    T0 = time.time(); os.makedirs(OUT, exist_ok=True); init(city)
    jobs = [(ib, ie, rep) for ib, ie in itertools.product(range(len(SDB)), range(len(SDE))) for rep in range(1 if SDB[ib] == 0 and SDE[ie] == 0 else REPS)]
    rows = []
    with ProcessPoolExecutor(workers, initializer=init, initargs=(city,)) as ex:
        for i, res in enumerate(ex.map(task, jobs, chunksize=2), 1):
            rows += res
            if i % 25 == 0 or i == len(jobs): print(f'{city} {time.time() - T0:6.0f}s  {i}/{len(jobs)} noise draws', flush=True)
    pd.DataFrame(rows).assign(city=city).to_csv(os.path.join(OUT, f'logger_{city}.csv'), index=False)

def noise_floor():
    rows = []
    for city in L.EU_TEST:
        W, inv = ch.load_city(L.INTERIM, city, min_sep_m=None); d = ch.summer_design(L.INTERIM, city)
        test_idx = d['W'].index[d['test']]; Wt = W.loc[W.index.isin(test_idx)]
        D = ch.dist_km(inv.lat, inv.lon) * 1000; np.fill_diagonal(D, np.inf)
        for i, j in zip(*np.where(np.triu(D < 30.0))):
            a, b = Wt.iloc[:, i], Wt.iloc[:, j]; ok = a.notna() & b.notna()
            if ok.sum() < 24: continue
            dif = (a[ok] - b[ok]).values
            rows.append(dict(city=city, pair=f'{W.columns[i]}|{W.columns[j]}', metres=round(float(D[i, j]), 1), hours=int(ok.sum()),
                             rmsd_K=float(np.sqrt(np.mean(dif ** 2))), mean_diff_K=float(np.mean(dif)), sd_diff_K=float(np.std(dif))))
    R = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True)
    R[R.city != 'Amsterdam'].to_csv(os.path.join(OUT, 'noise_floor.csv'), index=False)
    A = R[R.city == 'Amsterdam']
    pd.DataFrame([dict(city='Amsterdam', pairs=len(A), rmsd_K_median=float(A.rmsd_K.median()) if len(A) else np.nan)]).to_csv(os.path.join(OUT, 'noise_floor_amsterdam_aggregate.csv'), index=False)
    print(R.groupby('city').agg(pairs=('pair', 'size'), rmsd_median=('rmsd_K', 'median'), absmean_median=('mean_diff_K', lambda s: s.abs().median())).round(3))

if __name__ == '__main__':
    if sys.argv[1] == 'floor': noise_floor()
    else: run_city(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else max(1, (os.cpu_count() or 2) - 1))

#!/usr/bin/env python3
"""45_bootstrap_primary.py - day-block bootstrap intervals (settings v2: test nights resampled with replacement within
a city, 1000 resamples, seed 20261112, 2.5 and 97.5 percentiles) for the primary contrasts P1-P4 of settings v13, per city
and k. A design with several instances (random draws, campaigns, noise replicates) is scored as the mean over its
instances in every resample. Difference = design minus comparator (negative = design better).
  P1  free design (map-based, pattern_spread; Europe: leave-one-city-out source of P1_choices.csv; US: addendum 5) - random/IDW (200 draws)
  P2  free design - 7-night campaign design (greedy IDW sites plus own offsets; eight campaigns)
  P3  calibrated - uncalibrated at sd_b 0.2 K, sd_e 0.1 K (20 replicates x 8 campaigns, streams as 38_logger_realism.py)
  P4  free design - campaign_greedy_idw at the held-out blocks (5 blocks; block stations only; nights resampled jointly)
Output: results/v13/stats/bootstrap_<City>.csv
Run from the 'City Heat' folder:  python3 code/45_bootstrap_primary.py <City> [nested]
  nested (addendum 7): Europe uses results/v13/nested/P1_choices_nested.csv, P3 is skipped (unaffected), output to results/v13/nested/
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

city = sys.argv[1]; T0 = time.time(); OUT = os.path.join(L.ROOT, 'results', 'v13', 'stats'); B = 1000
NESTED = len(sys.argv) > 2 and sys.argv[2] == 'nested'; OUTB = os.path.join(L.ROOT, 'results', 'v13', 'nested') if NESTED else OUT
d = L.design(city); X, Xt, w, N, nid_t = d['X'], d['Xt'], d['w'], d['N'], d['nid_t']; KT = [k for k in [2, 4, 8, 16] if k in d['KS']]
nights, g = np.unique(nid_t, return_inverse=True); nn = len(nights)
rng = np.random.default_rng(ch.SEED); IDX = [rng.integers(0, nn, nn) for _ in range(B)]
def agg(R, cols=None):
    R = R if cols is None else R[:, cols]; M = ~np.isnan(R)
    S = np.zeros((nn, R.shape[1])); C = np.zeros((nn, R.shape[1])); np.add.at(S, g, np.where(M, R ** 2, 0)); np.add.at(C, g, M.astype(float)); return S, C
def boot_scores(parts):
    """parts: list of (S, C) for the instances of one design; returns the score per resample (mean over instances)"""
    out = np.zeros(B)
    for S, C in parts:
        for b, i in enumerate(IDX):
            s, c = S[i].sum(0), C[i].sum(0); out[b] += np.nanmean(np.sqrt(np.where(c > 0, s / np.maximum(c, 1), np.nan)))
    return out / len(parts)
def point(parts): return float(np.mean([np.nanmean(np.sqrt(np.where(C.sum(0) > 0, S.sum(0) / np.maximum(C.sum(0), 1), np.nan))) for S, C in parts]))
P0 = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'patterns', f'patterns_{city}.csv'), index_col=0)
if city in L.US_CITIES: choice = {2: 'landsat_day', 4: 'fused', 8: 'fused', 16: 'fused'}
else:
    Cc = pd.read_csv(os.path.join(OUTB, 'P1_choices_nested.csv') if NESTED else os.path.join(OUT, 'P1_choices.csv')); choice = {int(r.k): r.chosen for _, r in Cc[Cc.city == city].iterrows()}
masks7 = ch.campaign_masks(d, 7); Xc7 = [X[m] for m in masks7]; camp_S = [ch.greedy(Xc, w, max(KT), ch.score) for Xc in Xc7]
perms = [np.random.default_rng(ch.SEED).permutation(N) for _ in range(1)]; r0 = np.random.default_rng(ch.SEED); perms = [r0.permutation(N) for _ in range(200)]
rows = []
def add(contrast, k, a_parts, b_parts):
    da, db = boot_scores(a_parts), boot_scores(b_parts); diff = da - db; lo, hi = np.percentile(diff, [2.5, 97.5])
    rows.append(dict(city=city, contrast=contrast, k=k, design=point(a_parts), comparator=point(b_parts), diff=point(a_parts) - point(b_parts), lo=lo, hi=hi,
                     excludes_zero=bool(lo > 0 or hi < 0)))
for k in KT:
    P = P0[choice[k]].values.astype(float); S = L.rule_pattern_spread(P, k); free = [agg(L.pattern_resid(Xt, nid_t, P, S))]
    rnd = [agg(ch.idw_resid(Xt, w, p[:k])) for p in perms]
    cmp_ = [agg(ch.idw_resid(Xt, w, o[:k]) + ch.offsets(ch.idw_resid(Xc7[r], w, o[:k]))[None, :]) for r, o in enumerate(camp_S)]
    add('P1', k, free, rnd); add('P2', k, free, cmp_)
print(f'{city} {time.time() - T0:6.0f}s  P1/P2', flush=True)
# P3
if not NESTED:
    ci = (L.EU_TEST + ['Madison', 'TwinCities']).index(city); ib, ie = 2, 1; cal = {k: [] for k in KT}; unc = {k: [] for k in KT}
    for rep in range(20):
        r_ = np.random.default_rng([L.SEED_NEW, ci, ib, ie, rep]); b = r_.normal(0, 0.2, N)
        for r, mk in enumerate(masks7):
            Xn = Xc7[r] + b[None, :] + r_.normal(0, 0.1, Xc7[r].shape); S = ch.greedy(Xn, w, min(16, N - 1), ch.score)
            for k in KT:
                R = ch.idw_resid(Xt, w, S[:k]); unc[k].append(agg(R)); cal[k].append(agg(R + ch.offsets(ch.idw_resid(Xn, w, S[:k]))[None, :]))
    for k in KT: add('P3', k, cal[k], unc[k])
    print(f'{city} {time.time() - T0:6.0f}s  P3', flush=True)
# P4
lat, lon = d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float)
xy = np.column_stack([(lon - lon.mean()) * 111.32 * np.cos(np.radians(lat.mean())), (lat - lat.mean()) * 111.32])
blocks = KMeans(n_clusters=5, n_init=10, random_state=ch.SEED).fit_predict(xy)
def idw_at(S, blk):
    W_ = w[np.ix_(S, blk)]; Xs = Xt[:, S]; M = ~np.isnan(Xs); num = np.where(M, Xs, 0) @ W_; den = M.astype(float) @ W_
    return num / np.where(den > 0, den, np.nan) - Xt[:, blk]
fa, ca = {k: [] for k in KT}, {k: [] for k in KT}
for bk in range(5):
    blk = np.where(blocks == bk)[0]; rest = np.where(blocks != bk)[0]; KS_b = [k for k in KT if k <= len(rest) - 2]
    cs = [[int(rest[i]) for i in ch.greedy(X[mk][:, rest], w[np.ix_(rest, rest)], max(KS_b), ch.score)] for mk in masks7]
    for k in KS_b:
        P = P0[choice[k]].values.astype(float); Pr = np.full(N, np.nan); Pr[rest] = P[rest]; S = L.rule_pattern_spread(Pr, k)
        Pf = np.full(N, np.nan); Pf[S] = P[S]; Pf[blk] = P[blk]; fa[k].append(agg(L.pattern_resid(Xt, nid_t, Pf, S)[:, blk]))
        ca[k].append([agg(idw_at(s[:k], blk)) for s in cs])
for k in KT:
    if len(fa[k]) < 5: continue
    # city score = mean over blocks; campaign design = mean over campaigns within each block
    a_b = np.mean([boot_scores([p]) for p in fa[k]], 0); c_b = np.mean([boot_scores(c) for c in ca[k]], 0); diff = a_b - c_b
    pa = float(np.mean([point([p]) for p in fa[k]])); pc = float(np.mean([point(c) for c in ca[k]])); lo, hi = np.percentile(diff, [2.5, 97.5])
    rows.append(dict(city=city, contrast='P4', k=k, design=pa, comparator=pc, diff=pa - pc, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
pd.DataFrame(rows).to_csv(os.path.join(OUTB, f'bootstrap_{city}.csv'), index=False)
print(f'{city} {time.time() - T0:6.0f}s  done', flush=True)

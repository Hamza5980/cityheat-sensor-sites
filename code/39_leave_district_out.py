#!/usr/bin/env python3
"""39_leave_district_out.py - settings v13 leave_district_out (B4; family F3; contrast P4). Addendum 4 fixes details.
Candidates are split into 5 spatial blocks (k-means on coordinates in km, seed 20261112, n_init 10). For each block:
its candidates are removed from the campaign and from the candidate set; k sites (k = 2, 4, 8, 16, at most the number
of remaining candidates minus 2) are chosen from the rest; error is scored at the block's stations only, each predicted
from all k chosen sites (night RMSE per station, mean over the block's stations); results are means over the 5 blocks.
Compared designs:
  random                       the 200 permutations of settings v6 restricted to the remaining candidates (first 50)
  campaign_greedy_idw          greedy IDW on each 7-night campaign without the block (no offset exists inside the block), mean over 8
  map-based, free sources      pattern_spread on the remaining candidates by the source, pattern-scaled reconstruction at the block
  map-based, partial_campaign  settings v9 subsets with the block's sites removed from the measured set; ridge extension on features
                               fitted on the remaining measured sites; pattern_spread siting; mean over the campaign-subset pairs
  map-based, campaign_7        the campaign pattern exists only outside the block, so it is extended to the block by the same
                               within-city ridge on features (fitted on all remaining candidates); pattern_spread siting
P4 uses the leave-one-city-out best free source of P1 (results/v13/stats/P1_choices.csv) for each k.
Output: results/v13/ldo/ldo_<City>.csv
Run from the 'City Heat' folder:  python3 code/39_leave_district_out.py <City>
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

city = sys.argv[1]; T0 = time.time(); OUT = os.path.join(L.ROOT, 'results', 'v13', 'ldo'); os.makedirs(OUT, exist_ok=True)
d = L.design(city); X, Xt, w, N, nid_t = d['X'], d['Xt'], d['w'], d['N'], d['nid_t']
P0 = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'patterns', f'patterns_{city}.csv'), index_col=0)
assert list(P0.index) == list(d['W'].columns)
FREE = [c for c in ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'urbclim', 'fused'] if c in P0.columns]
lat, lon = d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float)
xy = np.column_stack([(lon - lon.mean()) * 111.32 * np.cos(np.radians(lat.mean())), (lat - lat.mean()) * 111.32])
blocks = KMeans(n_clusters=5, n_init=10, random_state=ch.SEED).fit_predict(xy)
masks7 = ch.campaign_masks(d, 7); subs = L.partial_subsets(N, len(masks7))
rng = np.random.default_rng(ch.SEED); perms = [rng.permutation(N) for _ in range(200)][:50]
Fz = d['F'][ch.FEATS7]; Z = ((Fz - Fz.mean()) / Fz.std(ddof=0).replace(0, 1)).values
def block_score(R, blk): return float(np.nanmean(ch.station_rmse(R[:, blk])))
def idw_at(S, blk):
    W = w[np.ix_(S, blk)]; Xs = Xt[:, S]; M = ~np.isnan(Xs); num = np.where(M, Xs, 0) @ W; den = M.astype(float) @ W
    return num / np.where(den > 0, den, np.nan) - Xt[:, blk]
def pattern_at(P, S, blk):
    Pfull = np.full(N, np.nan); Pfull[S] = P[S]; Pfull[blk] = P[blk]
    R = L.pattern_resid(Xt, nid_t, Pfull, S); return R[:, blk]
def extend(p_known, known):
    """within-city ridge on the ten features fitted at `known` sites, applied to all candidates; known sites keep their value"""
    ok = known[np.isfinite(p_known[known])]; P = np.full(N, np.nan)
    if len(ok) >= 3: P = L.ridge_predict(L.ridge_fit(Z[ok], p_known[ok]), Z)
    P[ok] = p_known[ok]; return P
rows = []
def add(design, source, k, b, v, n=1): rows.append(dict(city=city, design=design, source=source, k=k, block=int(b), block_size=None, rmse=v, n_instances=n))
for b in range(5):
    blk = np.where(blocks == b)[0]; rest = np.where(blocks != b)[0]
    KS = [k for k in [2, 4, 8, 16] if k <= len(rest) - 2]
    for k in KS:
        add('random', 'none', k, b, float(np.mean([block_score(idw_at([int(i) for i in p if blocks[i] != b][:k], blk), slice(None)) for p in perms])), len(perms))
    camp_S = []
    for mk in masks7:
        Xc = X[mk][:, rest]; S = ch.greedy(Xc, w[np.ix_(rest, rest)], max(KS), ch.score); camp_S.append([int(rest[i]) for i in S])
    for k in KS:
        add('campaign_greedy_idw', 'campaign_7', k, b, float(np.mean([block_score(idw_at(S[:k], blk), slice(None)) for S in camp_S])), len(camp_S))
    for src in FREE:
        P = P0[src].values.astype(float); Pr = np.full(N, np.nan); Pr[rest] = P[rest]
        for k in KS:
            S = L.rule_pattern_spread(Pr, k); add('map_based', src, k, b, block_score(pattern_at(P, S, blk), slice(None)))
    for m in (10, 20, 40):
        keys = [key for key in subs if key[0] == m]
        if not keys: continue
        for k in KS:
            v = []
            for (mm, rep, s) in keys:
                sub = np.array([i for i in subs[(mm, rep, s)] if blocks[i] != b])
                if len(sub) < 3: continue
                p_sub = np.full(N, np.nan); p_sub[sub] = L.static_pattern(X[masks7[rep]][:, sub], np.ones(masks7[rep].sum(), bool))
                P = extend(p_sub, sub); Pr = np.full(N, np.nan); Pr[rest] = P[rest]
                if np.isfinite(Pr).sum() < k: continue
                S = L.rule_pattern_spread(Pr, k); v.append(block_score(pattern_at(P, S, blk), slice(None)))
            if v: add('map_based', f'partial_campaign_{m}', k, b, float(np.mean(v)), len(v))
    for k in KS:
        v = []
        for mk in masks7:
            p = np.full(N, np.nan); p[rest] = L.static_pattern(X[mk][:, rest], np.ones(mk.sum(), bool)); P = extend(p, rest)
            Pr = np.full(N, np.nan); Pr[rest] = P[rest]; S = L.rule_pattern_spread(Pr, k); v.append(block_score(pattern_at(P, S, blk), slice(None)))
        add('map_based', 'campaign_7_extended', k, b, float(np.mean(v)), len(v))
    print(f'{city} {time.time() - T0:6.0f}s  block {b + 1}/5 ({len(blk)} stations)', flush=True)
R = pd.DataFrame(rows); R['block_size'] = R.block.map(pd.Series(blocks).value_counts())
R.to_csv(os.path.join(OUT, f'ldo_{city}.csv'), index=False); print(f'{city} done, {len(R)} rows')

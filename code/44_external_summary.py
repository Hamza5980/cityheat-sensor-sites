#!/usr/bin/env python3
"""44_external_summary.py - settings v13 external test (addendum 5): replication of the European headlines H1-H4 in
Madison and the Twin Cities (direction at >= 3 of k = 2, 4, 8, 16), plus descriptive P1/P4 directions, C1, C2, C3, B3.
Output: results/v13/external/replication.csv, external_descriptive.json
Run from the 'City Heat' folder:  python3 code/44_external_summary.py
"""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13lib as L
R13 = os.path.join(L.ROOT, 'results', 'v13'); KT = [2, 4, 8, 16]; FREE = {2: 'landsat_day', 4: 'fused', 8: 'fused', 16: 'fused', 32: 'fused'}
rows, desc = [], {}
for city in ['Madison', 'TwinCities']:
    D = pd.read_csv(os.path.join(R13, 'designs', f'designs_{city}.csv'))
    q = lambda f, s, si, r: D[(D.family == f) & (D.source == s) & (D.siting == si) & (D.recon == r)].set_index('k').rmse
    camp = q('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own'); rnd = q('comparator', 'none', 'random', 'idw')
    free = pd.Series({k: q('A3', FREE[k], 'pattern_spread', 'pattern').get(k, np.nan) for k in KT})
    Lg = pd.read_csv(os.path.join(R13, 'logger', f'logger_{city}.csv')); ref = Lg[(Lg.sd_b == 0.2) & (Lg.sd_e == 0.1)].groupby('k')[['uncalibrated', 'calibrated']].mean()
    SZ = pd.read_csv(os.path.join(R13, 'campaign_size', f'size_{city}.csv')); SZ['loggers'] = SZ.loggers.astype(str)
    all7 = SZ[(SZ.loggers == 'all') & (SZ.nights == 7)].groupby('k').calibrated.mean(); s20 = SZ[(SZ.loggers == '20') & (SZ.nights == 30)].groupby('k').calibrated.mean()
    H = {'H1 campaign beats free design': {k: (camp[k], free[k], camp[k] < free[k]) for k in KT},
         'H2 calibration pays at realistic logger error': {k: (ref.calibrated[k], ref.uncalibrated[k], ref.calibrated[k] < ref.uncalibrated[k]) for k in KT},
         'H3 pattern_spread beats random siting (map-based, fused)': {k: (q('A3', 'fused', 'pattern_spread', 'pattern')[k], q('A3', 'fused', 'random', 'pattern')[k],
                                                                          q('A3', 'fused', 'pattern_spread', 'pattern')[k] < q('A3', 'fused', 'random', 'pattern')[k]) for k in KT},
         'H4 all sites x 7 nights beats 20 loggers x 30 nights': {k: (all7[k], s20[k], all7[k] < s20[k]) for k in KT}}
    for h, v in H.items():
        n = sum(x[2] for x in v.values())
        rows.append(dict(city=city, headline=h, holds_at_k=[k for k in KT if v[k][2]], n_k_holding=n, replicates=n >= 3,
                         **{f'k{k}': f'{v[k][0]:.3f} vs {v[k][1]:.3f}' for k in KT}))
    LD = pd.read_csv(os.path.join(R13, 'ldo', f'ldo_{city}.csv')).groupby(['design', 'source', 'k']).rmse.mean()
    p4 = {k: (LD[('map_based', FREE[k], k)], LD[('campaign_greedy_idw', 'campaign_7', k)]) for k in KT}
    P = pd.read_csv(os.path.join(R13, 'patterns', f'patterns_{city}.csv'), index_col=0); y = P.pop('pattern_test_EVAL_ONLY')
    c2 = {s: dict(spearman=float(spearmanr(P[s], y, nan_policy='omit')[0])) for s in P.columns}
    st = pd.read_csv(os.path.join(R13, 'explanation', f'c1_stability_{city}.csv')).groupby('source').spearman.mean().round(3).to_dict()
    var = json.load(open(os.path.join(R13, 'explanation', f'c1_variance_{city}.json'))); w3 = json.load(open(os.path.join(R13, 'explanation', f'c3_weather_{city}.json')))
    cov = pd.read_csv(os.path.join(R13, 'coverage', f'coverage_{city}.csv')).set_index('variable').cand_mean_minus_domain_mean_sd.round(2).to_dict()
    desc[city] = dict(P1_free_vs_random_idw={k: [round(free[k], 3), round(rnd[k], 3)] for k in KT}, P4_block_free_vs_campaign={k: [round(a, 3), round(b, 3)] for k, (a, b) in p4.items()},
                      C2_spearman={k: round(v['spearman'], 2) for k, v in c2.items()}, C1_pattern_stability=st, C1_static_share=round(var['static_pattern_share'], 2),
                      C3=dict(rho_wind=round(w3['spearman_wind'], 2), rho_cloud=round(w3['spearman_cloud'], 2), calm_beats_even=w3['calm_beats_even_count']),
                      B3_candidates_minus_domain_sd=cov, campaign_design={k: round(camp[k], 3) for k in KT}, random_idw={k: round(rnd[k], 3) for k in KT})
R = pd.DataFrame(rows); R.to_csv(os.path.join(R13, 'external', 'replication.csv'), index=False)
json.dump(desc, open(os.path.join(R13, 'external', 'external_descriptive.json'), 'w'), indent=1)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(R[['city', 'headline', 'n_k_holding', 'replicates', 'k2', 'k4', 'k8', 'k16']].to_string(index=False)); print(json.dumps(desc, indent=1))

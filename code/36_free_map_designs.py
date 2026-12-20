#!/usr/bin/env python3
"""36_free_map_designs.py - settings v13 A1/A2 (free-map siting rules, family F1), A3 (map-based mapping, family F2,
contrasts P1/P2 inputs), B6 (QR-pivot baseline) and B7 (warm-night measures), one city per run. Addenda 1-3 apply.

A1  for each pattern source without local data (lc_regression, free_regression, landsat_day, modis_night, ecostress_night
    in G1 cities, fused): pattern_strata, pattern_spread, pattern_greedy_idw; scored with plain IDW, IDW plus 7-night
    campaign offsets (mean over the eight campaigns) and ridge trained on each 7-night campaign (mean over the eight).
A3  pattern-scaled reconstruction for every pattern source (the six above, campaign_1/7/30, partial_campaign_10/20/40)
    with siting random, pattern_spread, pattern_extremes, pattern_strata (sited by the same pattern), core_rural_pair
    (k = 2), campaign_greedy_idw (settings v11 sites of each 7-night campaign) and campaign_matched_pattern (campaign_7 only).
    Campaign patterns: one per campaign (8); partial patterns: the 80 campaign-subset pairs of settings v9; results are
    means over these. Random siting with a campaign or partial pattern: draw i uses pattern instance i mod (number of
    instances); campaign_greedy_idw with a campaign or partial pattern uses the sites of that instance's own campaign.
Comparators: random with plain IDW (200 draws), the 7-night campaign design (greedy IDW sites plus offsets from the same
campaign, mean over the eight), and B6 QR pivot on each 7-night campaign (IDW, own offsets, pattern-scaled with its campaign pattern).
No reading of the held-out city enters a no-data source or rule (patterns from 34_patterns.py, trained leave-one-city-out).
Output: results/v13/designs/designs_<City>.csv, sites_<City>.json

Run from the 'City Heat' folder:  python3 code/36_free_map_designs.py <City>
"""
import os, sys, json, time, itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

city = sys.argv[1]; T0 = time.time()
OUT = os.path.join(L.ROOT, 'results', 'v13', 'designs'); os.makedirs(OUT, exist_ok=True)
d = L.design(city); X, Xt, w, N, KS, kmax = d['X'], d['Xt'], d['w'], d['N'], d['KS'], d['kmax']; nid_t = d['nid_t']
kgreedy = max(KS)
P0 = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'patterns', f'patterns_{city}.csv'), index_col=0)
assert list(P0.index) == list(d['W'].columns), 'pattern table not aligned with candidates'
NODATA = [c for c in ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'urbclim', 'fused'] if c in P0.columns]
masks7 = ch.campaign_masks(d, 7); Xc7 = [X[m] for m in masks7]; nid7 = [np.asarray(d['nid'][m]) for m in masks7]
inst = {s: [(None, P0[s].values.astype(float))] for s in NODATA}
for n in (1, 7, 30): inst[f'campaign_{n}'] = [(r, p) for r, p in enumerate(L.campaign_patterns(d, n))]
subs = L.partial_subsets(N, len(masks7))
for m in (10, 20, 40):
    if any(k[0] == m for k in subs): inst[f'partial_campaign_{m}'] = [((rep, s), L.partial_pattern(d, masks7[rep], subs[(m, rep, s)])) for (mm, rep, s) in subs if mm == m]
camp_sites = [ch.greedy(Xc, w, kmax, ch.score) for Xc in Xc7]           # settings v11 campaign sites (best-pair start)
rows, SITES = [], {}
def metrics(R): return dict(rmse=ch.score(R), mae=float(np.nanmean(np.nanmean(np.abs(R), 0))), **L.warm_measures(d, R))
def mean_metrics(ms):
    ms = [m for m in ms if m is not None]
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]} if ms else {}
def add(family, source, siting, recon, k, m, n_inst=1): rows.append(dict(city=city, family=family, source=source, siting=siting, recon=recon, k=k, n_instances=n_inst, **m))
def idw_family(S, own_camp=None):
    R = ch.idw_resid(Xt, w, S); out = {'idw': metrics(R)}
    camps = range(len(Xc7)) if own_camp is None else [own_camp]
    out['idw_offset7'] = mean_metrics([metrics(R + ch.offsets(ch.idw_resid(Xc7[r], w, S))[None, :]) for r in camps])
    out['ridge7'] = mean_metrics([metrics(L.ridge_resid(Xc7[r], Xt, S)) for r in camps])
    return out
def eligible(P, k): return np.isfinite(P).sum() >= k
def site(rule, P, k):
    if not eligible(P, k): return None
    if rule == 'pattern_strata': return L.rule_pattern_strata(P, k)
    if rule == 'pattern_spread': return L.rule_pattern_spread(P, k)
    if rule == 'pattern_extremes': return L.rule_pattern_extremes(P, d['D'], k, d['area'])
    if rule == 'pattern_greedy_idw': return L.rule_pattern_greedy_idw(P, w, k)
def tick(msg): print(f'{city} {time.time() - T0:7.0f}s  {msg}', flush=True)

# ---------------------------------------------------------------- comparators
rng = np.random.default_rng(ch.SEED); perms = [rng.permutation(N) for _ in range(200)]
for k in KS:
    add('comparator', 'none', 'random', 'idw', k, mean_metrics([dict(rmse=ch.score(ch.idw_resid(Xt, w, p[:k]))) for p in perms]), 200)
    add('comparator', 'none', 'random', 'idw_warm50', k, mean_metrics([metrics(ch.idw_resid(Xt, w, p[:k])) for p in perms[:50]]), 50)
    add('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own', k,
        mean_metrics([metrics(ch.idw_resid(Xt, w, o[:k]) + ch.offsets(ch.idw_resid(Xc7[r], w, o[:k]))[None, :]) for r, o in enumerate(camp_sites)]), len(camp_sites))
    add('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw', k, mean_metrics([metrics(ch.idw_resid(Xt, w, o[:k])) for o in camp_sites]), len(camp_sites))
    for r_, rec in (('idw_offset7', None), ('ridge7', None)):
        pass
    rr = [idw_family(p[:k]) for p in perms[:50]]
    for rec in ('idw_offset7', 'ridge7'): add('comparator', 'none', 'random', rec, k, mean_metrics([x[rec] for x in rr]), 50)
tick('comparators')

# ---------------------------------------------------------------- A1: free-map siting rules
for src in NODATA:
    P = inst[src][0][1]
    for rule in ('pattern_strata', 'pattern_spread', 'pattern_greedy_idw'):
        for k in KS:
            S = site(rule, P, k)
            if S is None: continue
            SITES[f'A1|{src}|{rule}|{k}'] = [d['W'].columns[i] for i in S]
            for rec, m in idw_family(S).items(): add('A1', src, rule, rec, k, m)
tick('A1')

# ---------------------------------------------------------------- A3: map-based mapping
def presid(P, S): return L.pattern_resid(Xt, nid_t, P, S)
for src, I in inst.items():
    nI = len(I)
    for rule in ('pattern_spread', 'pattern_extremes', 'pattern_strata'):
        for k in KS:
            ms = []
            for key, P in I:
                S = site(rule, P, k)
                if S is not None: ms.append(metrics(presid(P, S)))
                if src in NODATA and S is not None: SITES[f'A3|{src}|{rule}|{k}'] = [d['W'].columns[i] for i in S]
            if ms: add('A3', src, rule, 'pattern', k, mean_metrics(ms), len(ms))
    if 2 in KS:
        S = L.rule_core_rural(d['F']); add('A3', src, 'core_rural_pair', 'pattern', 2, mean_metrics([metrics(presid(P, S)) for _, P in I]), nI)
    for k in KS:
        add('A3', src, 'random', 'pattern', k, mean_metrics([metrics(presid(I[i % nI][1], perms[i][:k])) for i in range(50)]), 50)
        ms = []
        for key, P in I:
            reps = range(len(camp_sites)) if key is None else [key if isinstance(key, int) else key[0]]
            ms += [metrics(presid(P, camp_sites[r][:k])) for r in reps]
        add('A3', src, 'campaign_greedy_idw', 'pattern', k, mean_metrics(ms), len(ms))
    tick(f'A3 {src}')

# campaign_matched_pattern: greedy (best-pair start) on each 7-night campaign, pattern-scaled error with that campaign's pattern
def greedy_obj(obj, alive, kmx):
    best = min(((obj([a, b]), (a, b)) for a, b in itertools.combinations(alive, 2)), key=lambda t: (t[0] if np.isfinite(t[0]) else np.inf))
    S = list(best[1])
    while len(S) < kmx:
        vals = [(obj(S + [c]), c) for c in alive if c not in S]; vals = [v for v in vals if np.isfinite(v[0])]
        if not vals: break
        S.append(min(vals)[1])
    return S
matched = []
for r, (Xc, nc) in enumerate(zip(Xc7, nid7)):
    Pc = inst['campaign_7'][r][1]; alive = [c for c in range(N) if np.isfinite(Pc[c]) and (~np.isnan(Xc[:, c])).any()]
    S = greedy_obj(lambda S: ch.score(L.pattern_resid(Xc, nc, Pc, S)), alive, min(kgreedy, len(alive) - 1)); matched.append(S)
    SITES[f'A3|campaign_7|campaign_matched_pattern|camp{r}'] = [d['W'].columns[i] for i in S]
for k in KS:
    ms = [metrics(presid(inst['campaign_7'][r][1], S[:k])) for r, S in enumerate(matched) if len(S) >= k]
    if ms: add('A3', 'campaign_7', 'campaign_matched_pattern', 'pattern', k, mean_metrics(ms), len(ms))
tick('A3 campaign_matched_pattern')

# ---------------------------------------------------------------- B6: QR pivot on each 7-night campaign
for k in KS:
    q = [L.rule_qr_pivot(Xc, k) for Xc in Xc7]
    add('B6', 'campaign_7', 'qr_pivot', 'idw', k, mean_metrics([metrics(ch.idw_resid(Xt, w, S)) for S in q]), len(q))
    add('B6', 'campaign_7', 'qr_pivot', 'idw_offset_own', k, mean_metrics([metrics(ch.idw_resid(Xt, w, S) + ch.offsets(ch.idw_resid(Xc7[r], w, S))[None, :]) for r, S in enumerate(q)]), len(q))
    add('B6', 'campaign_7', 'qr_pivot', 'pattern', k, mean_metrics([metrics(presid(inst['campaign_7'][r][1], S)) for r, S in enumerate(q)]), len(q))
tick('B6')

full = metrics(ch.idw_resid(Xt, w, range(N))); add('reference', 'none', 'full network', 'idw', N, full)
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'designs_{city}.csv'), index=False)
json.dump(dict(city=city, settings='v13 A1/A2/A3/B6/B7 with addenda 1-3', n_candidates=N, KS=KS, seconds=round(time.time() - T0),
               sources=list(inst), n_instances={s: len(v) for s, v in inst.items()}, sites=SITES), open(os.path.join(OUT, f'sites_{city}.json'), 'w'), indent=1)
tick(f'done, {len(rows)} rows')

"""06_basel_map_rules.py - Basel pilot, scenario A with map-based rules (night-time, test = June-August 2022).

Rules that use no Basel temperature reading (definitions fixed here before looking at results):
  random ................ 200 draws
  maximum spread ........ farthest-point sampling on coordinates
  land-cover strata ..... sort candidates by built-up share within 500 m, cut into k equal-count groups, take the middle site of each
  edge rule ............. sites nearest the built-up / open-land edge (smallest |signed distance|), with a minimum spacing of
                          0.5 * sqrt(bounding-box area / k) so they do not clump (spacing halved until k sites fit)
  map clusters .......... k-means (seed fixed, 10 starts) on standardised map features; the site nearest each centre
References: ceiling = greedy on the test period itself (leaks by design); 7- and 30-night campaigns from 04_basel_pilot.
The learned-value rule (needs training on other cities) is NOT in this run.
Reconstructions: IDW, and IDW + station offsets learned from a 7-night campaign (8 replicate campaigns, averaged).
Usage: python3 06_basel_map_rules.py <interim_dir> <results_dir>
"""
import sys, os, json, numpy as np, pandas as pd
from sklearn.cluster import KMeans
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
interim, res = sys.argv[1:3]; CITY = 'Basel'; KS = [2, 4, 8, 16, 32]
FEATS = ['built_share_100m', 'tree_share_100m', 'built_share_500m', 'tree_share_500m', 'water_share_500m',
         'dist_water_m', 'dist_urban_edge_m', 'elevation_rel_city_m', 'elevation_rel_500m_m']
W, inv = ch.load_city(interim, CITY); nm = ch.night_mask(W, CITY); nid = ch.night_id(W, CITY)
test = nm & (nid >= '2022-06-01') & (nid <= '2022-08-31'); camp = nm & (nid >= '2022-04-01') & (nid <= '2022-05-31'); early = nm & (nid < '2022-04-01')
v = lambda m: W[m].notna().mean(); keep = (v(test) >= 0.8) & (v(camp) >= 0.8) & (v(early) >= 0.5)
W = W.loc[:, keep]; inv = inv.loc[W.columns]; X = W.values.astype(float); N = X.shape[1]
F = pd.read_csv(os.path.join(interim, 'map_features.csv')); F = F[F.city == CITY].set_index('station_id').loc[W.columns]
D = ch.dist_km(inv.lat, inv.lon); w = ch.idw_weights(D); Xt = X[test]; gt = np.asarray(nid[test])
lat, lon = inv.lat.values.astype(float), inv.lon.values.astype(float)
area = (np.ptp(lat) * 111.32) * (np.ptp(lon) * 111.32 * np.cos(np.radians(lat.mean())))

def strata(k):
    o = np.argsort(F.built_share_500m.values, kind='stable'); return [int(g[len(g) // 2]) for g in np.array_split(o, k)]
def edge(k):
    o = np.argsort(np.abs(F.dist_urban_edge_m.values), kind='stable'); s = 0.5 * np.sqrt(area / k)
    while True:
        S = []
        for c in o:
            if all(D[c, j] >= s for j in S): S.append(int(c))
            if len(S) == k: return S
        s /= 2
def clusters(k):
    Z = (F[FEATS] - F[FEATS].mean()) / F[FEATS].std(ddof=0).replace(0, 1)
    km = KMeans(n_clusters=k, n_init=10, random_state=ch.SEED).fit(Z.values); S = []
    for c in range(k):
        d = ((Z.values - km.cluster_centers_[c]) ** 2).sum(1); d[S] = np.inf; S.append(int(np.argmin(d)))
    return S
oms = ch.max_spread(D, max(KS), lat, lon); oc = ch.greedy(Xt, w, max(KS), ch.score)
RULES = {'maximum spread': lambda k: oms[:k], 'land-cover strata': strata, 'edge rule': edge, 'map clusters': clusters}
nights = pd.DatetimeIndex(sorted(set(nid[camp]))); ends = nights[np.linspace(29, len(nights) - 1, 8).round().astype(int)]
camps7 = [X[nm & (nid > e - pd.Timedelta(days=7)) & (nid <= e)] for e in ends]
def with_offsets(S):
    return [ch.idw_resid(Xt, w, S) + ch.offsets(ch.idw_resid(Xc, w, S))[None, :] for Xc in camps7]
rows, picks = [], {}
for k in KS:
    Rc = ch.idw_resid(Xt, w, oc[:k]); ceil = ch.score(Rc)
    rng = np.random.default_rng(ch.SEED + k); rnd = [ch.score(ch.idw_resid(Xt, w, rng.choice(N, k, replace=False))) for _ in range(200)]
    rows.append(dict(rule='random (200 draws)', k=k, rmse_idw=np.mean(rnd), gap_vs_ceiling=np.mean(rnd) - ceil, p05=np.percentile(rnd, 5), p95=np.percentile(rnd, 95)))
    for name, fn in RULES.items():
        S = fn(k); R = ch.idw_resid(Xt, w, S); lo, hi = ch.boot_diff(R, Rc, gt)
        rows.append(dict(rule=name, k=k, rmse_idw=ch.score(R), gap_vs_ceiling=ch.score(R) - ceil, gap_lo=lo, gap_hi=hi,
                         share_of_random_draws_beaten=float(np.mean(np.array(rnd) > ch.score(R))),
                         rmse_offset_7n=float(np.mean([ch.score(r) for r in with_offsets(S)]))))
        picks[f'{name} k={k}'] = [W.columns[i] for i in S]
    rows.append(dict(rule='ceiling (chosen on test period)', k=k, rmse_idw=ceil, gap_vs_ceiling=0.0))
df = pd.DataFrame(rows); df.to_csv(os.path.join(res, 'basel_map_rules.csv'), index=False)
json.dump(picks, open(os.path.join(res, 'basel_map_rules_sites.json'), 'w'), indent=1)
pd.set_option('display.width', 220)
for col in ['rmse_idw', 'gap_vs_ceiling', 'share_of_random_draws_beaten', 'rmse_offset_7n']:
    print(col); print(df.pivot_table(index='rule', columns='k', values=col).round(3).to_string())
g = df[df.gap_lo.notna()]; print(g.assign(ci=lambda d: d.gap_lo.round(3).astype(str) + ' to ' + d.gap_hi.round(3).astype(str)).pivot(index='rule', columns='k', values='ci').to_string())
print('candidates', N)

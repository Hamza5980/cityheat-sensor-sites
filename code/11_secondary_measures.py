"""11_secondary_measures.py - secondary measures of the proposal for every rule (design of settings v6;
definitions in config/settings_v7_secondary_2026-11-15.json, fixed before running).
  python3 11_secondary_measures.py <interim> <multicity_dir> <City>
MAE, warm-site overlap and tail error on warm nights, for plain inverse-distance weighting and with station offsets
from 7-night campaigns. Warm nights = test nights above the 90th percentile of city-mean night temperature (evaluation
subset only; never used for site choice). Scenario A rules never see a temperature reading from the held-out city."""
import sys, os, json, time, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
interim, out, city = sys.argv[1:4]; KALL = [2, 4, 8, 16, 32]; T0 = time.time()
d = ch.summer_design(interim, city)
if d is None or d['X'].shape[1] < 6: print(city, 'no usable summer'); sys.exit(0)
X = d['X']; w = ch.idw_weights(d['D']); Xt = X[d['test']]; gt = np.asarray(d['nid'][d['test']]); N = X.shape[1]
KS = [k for k in KALL if k <= N - 2]; kmax = min(32, N - 1); area = ch.bbox_area_km2(d['inv'].lat, d['inv'].lon)
camps7 = [X[m] for m in ch.campaign_masks(d, 7)]
# warm nights
nights = np.unique(gt); cm = []
for n in nights:
    o = Xt[gt == n]; c = (~np.isnan(o)).sum(0); cm.append(np.nanmean(np.where(c >= 4, np.nansum(o, 0) / np.maximum(c, 1), np.nan)))
cm = np.array(cm); warm = nights[cm > np.percentile(cm, 90)]; wr = np.isin(gt, warm); gw = gt[wr]; Xw = Xt[wr]
def measures(R):
    Rw = R[wr]; Pw = Rw + Xw; ov = []
    for n in warm:
        r = gw == n; o, p = Xw[r], Pw[r]; ok = ~np.isnan(o) & ~np.isnan(p); c = ok.sum(0); use = c >= 4
        if use.sum() < 8: continue
        om = np.where(ok, o, 0).sum(0)[use] / c[use]; pm = np.where(ok, p, 0).sum(0)[use] / c[use]; q = int(np.ceil(use.sum() / 4))
        ov.append(len(set(np.argsort(-om, kind='stable')[:q]) & set(np.argsort(-pm, kind='stable')[:q])) / q)
    return dict(rmse=ch.score(R), mae=float(np.nanmean(np.nanmean(np.abs(R), 0))), overlap=float(np.mean(ov)) if ov else np.nan,
                tail95=float(np.nanpercentile(np.abs(Rw), 95)))
def both(S, camps):
    R = ch.idw_resid(Xt, w, S); r = measures(R)
    mo = [measures(R + ch.offsets(ch.idw_resid(Xc, w, S))[None, :]) for Xc in camps]
    r.update({k + '_off': float(np.mean([m[k] for m in mo])) for k in mo[0]}); return r
rows = []; add = lambda sc, rule, rep, k, r: rows.append(dict(city=city, scenario=sc, rule=rule, rep=rep, k=k, **r))
oc = ch.greedy(Xt, w, kmax, ch.score)
for k in KS: add('ceiling', 'greedy on test period', 0, k, both(oc[:k], camps7))
add('full', 'full network', 0, N, both(range(N), camps7))
rng = np.random.default_rng(ch.SEED); acc = {k: [] for k in KS}
for i in range(200):
    p = rng.permutation(N)
    for k in KS: acc[k].append(both([int(c) for c in p[:k]], camps7))
for k in KS: add('A', 'random', 0, k, {m: float(np.mean([a[m] for a in acc[k]])) for m in acc[k][0]})
lat, lon = d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float); oms = ch.max_spread(d['D'], kmax, lat, lon)
A = {'maximum spread': lambda k: oms[:k], 'land-cover strata': lambda k: ch.rule_strata(d['F'], k), 'edge rule': lambda k: ch.rule_edge(d['F'], d['D'], k, area),
     'map clusters': lambda k: ch.rule_clusters(d['F'], k), 'climate-zone strata': lambda k: ch.rule_lcz_strata(d['F'], d['D'], k)}
for name, fn in A.items():
    for k in KS: add('A', name, 0, k, both(fn(k), camps7))
# learned value, leave-one-city-out, exactly as in 07_multicity.py
if N >= 20:
    from sklearn.ensemble import HistGradientBoostingRegressor
    U = pd.concat([pd.read_csv(f).rename(columns={'Unnamed: 0': 'station_id'}) for f in sorted(glob.glob(os.path.join(out, 'usefulness_*.csv')))], ignore_index=True)
    U = U[U.groupby('city').valid_500m.transform('any')].copy()
    Z = U.groupby('city')[ch.FEATS7].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) or 1)); Z.columns = [c + '_z' for c in ch.FEATS7]
    U = pd.concat([U, Z], axis=1); U['target'] = U.groupby('city').usefulness.rank(pct=True); cols = ch.FEATS7 + list(Z.columns)
    if city in set(U.city):
        tr = U[U.city != city]; te = U[U.city == city].set_index('station_id').loc[d['W'].columns]
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=ch.SEED).fit(tr[cols], tr.target)
        order = np.argsort(-m.predict(te[cols]), kind='stable')
        for k in KS: add('A', 'learned value', 0, k, both(ch.spaced_top(order, d['D'], k, area), camps7))
for days in [1, 7, 30]:
    for rep, mk in enumerate(ch.campaign_masks(d, days)):
        Xc = X[mk]; o = ch.greedy(Xc, w, kmax, ch.score)
        for k in KS: add('B', f'{days}-night campaign', rep, k, both(o[:k], [Xc] if days == 7 else camps7))
Xp = X[d['prior']]; has = (~np.isnan(Xp)).mean(0) >= 0.5 if len(Xp) else np.zeros(N, bool)
if has.mean() >= 0.8:
    o = ch.greedy(Xp, w, kmax, ch.score)
    for k in KS: add('C', 'same-season history', 0, k, both(o[:k], camps7))
pd.DataFrame(rows).to_csv(os.path.join(out, f'secondary_{city}.csv'), index=False)
print(json.dumps(dict(city=city, n=N, warm_nights=int(len(warm)), warm_dates=[str(pd.Timestamp(x).date()) for x in warm], seconds=round(time.time() - T0))))

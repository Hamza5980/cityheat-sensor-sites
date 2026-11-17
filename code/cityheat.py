"""cityheat.py - shared functions for the site-selection experiments (FAIRUrbTemp).
Conventions: hourly UTC data, night = 22:00-05:00 local, error scored at ALL candidate stations,
each predicted from the retained stations other than itself (settings v2)."""
import os, io, zipfile, numpy as np, pandas as pd
SEED = 20261112
NIGHT = [22, 23, 0, 1, 2, 3, 4]
WINDOW = os.environ.get('CITYHEAT_WINDOW', 'night')      # sensitivity check: CITYHEAT_WINDOW=day scores 10:00-17:00 local instead
if WINDOW == 'day': NIGHT = [10, 11, 12, 13, 14, 15, 16]
SENSOR = os.environ.get('CITYHEAT_SENSOR', '')           # sensitivity check: keep one sensor type only (Zurich has per-station types)
TZ = dict(Zurich='Europe/Zurich', Basel='Europe/Zurich', Bern='Europe/Zurich', Biel='Europe/Zurich', Turku='Europe/Helsinki',
          Freiburg='Europe/Berlin', Berlin='Europe/Berlin', NoviSad='Europe/Belgrade', Amsterdam='Europe/Amsterdam',
          Birmingham='Europe/London', Rennes='Europe/Paris', Ghent='Europe/Brussels')

def load_city(interim, city, min_sep_m=30.0):
    """hourly QC-filtered temperatures (time_utc x station) plus station table.
    Coordinates come from the dataset's station metadata (full precision), not the SEF headers (rounded to 3 decimals).
    Stations closer than min_sep_m to another one are treated as one site: the one with fewer valid hours is dropped."""
    W = pd.read_parquet(os.path.join(interim, f'hourly_qc_{city}.parquet'))
    inv = pd.read_csv(os.path.join(interim, f'stations_{city}.csv'), dtype={'file_key': str}).set_index('station_id').loc[W.columns]
    M = pd.read_csv(os.path.join(interim, 'station_metadata_all.csv'), dtype=str)
    M = M[M.city_folder == city].drop_duplicates('station_id').set_index('station_id')
    inv['lat_sef'], inv['lon_sef'] = inv.lat, inv.lon
    inv['lat'] = pd.to_numeric(inv.file_key.map(M.latitude), errors='coerce').fillna(inv.lat_sef).values
    inv['lon'] = pd.to_numeric(inv.file_key.map(M.longitude), errors='coerce').fillna(inv.lon_sef).values
    inv['coord_decimals'] = inv.file_key.map(lambda k: min(len(str(M.latitude.get(k, '')).partition('.')[2]), len(str(M.longitude.get(k, '')).partition('.')[2])))
    ov = os.path.join(os.path.dirname(os.path.abspath(interim)), 'private', 'coords_override.csv')   # exact coordinates supplied privately by network operators; never publish
    if os.path.exists(ov):
        O = pd.read_csv(ov, dtype={'file_key': str}); O = O[O.city == city].set_index('file_key'); hit = inv.file_key.isin(O.index).values
        if hit.any():
            inv.loc[hit, 'lat'] = inv.file_key[hit].map(O.latitude).values; inv.loc[hit, 'lon'] = inv.file_key[hit].map(O.longitude).values; inv.loc[hit, 'coord_decimals'] = 5
    if min_sep_m:
        D = dist_km(inv.lat, inv.lon) * 1000; np.fill_diagonal(D, np.inf); nvalid = W.notna().sum().values; drop = set()
        for i, j in zip(*np.where(np.triu(D < min_sep_m))):
            if i in drop or j in drop: continue
            drop.add(i if nvalid[i] < nvalid[j] else j)
        keep = [c for n, c in enumerate(W.columns) if n not in drop]; W, inv = W[keep], inv.loc[keep]
        inv.attrs['dropped_colocated'] = [W.columns[0]][:0] + [c for c in inv.index[:0]]; inv.attrs['n_dropped_colocated'] = len(drop)
    return W, inv
def local_index(W, city): return W.index.tz_localize('UTC').tz_convert(TZ[city])
def night_mask(W, city): return np.isin(local_index(W, city).hour, NIGHT)
def night_id(W, city):
    """label each hour with the date of the evening its night starts on (for day-block bootstrap and campaigns)"""
    return (local_index(W, city) - pd.Timedelta(hours=12 if WINDOW == 'night' else 0)).tz_localize(None).normalize()
def dist_km(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.hypot((lo[:, None] - lo[None, :]) * np.cos(la.mean()), la[:, None] - la[None, :]) * 6371.0
def idw_weights(D, power=2):
    w = 1.0 / np.maximum(D, 1e-3) ** power; np.fill_diagonal(w, 0.0); return w   # zero diagonal: a station never predicts itself

class IDW:
    """incremental inverse-distance reconstruction at every station from a growing set S"""
    def __init__(self, X, w):
        self.X, self.w = X, w; self.M = ~np.isnan(X); self.X0 = np.where(self.M, X, 0.0)
        self.num = np.zeros_like(self.X0); self.den = np.zeros_like(self.X0); self.S = []
    def parts(self, c): return self.X0[:, [c]] * self.w[c][None, :], self.M[:, [c]] * self.w[c][None, :]
    def resid(self, c=None):
        num, den = self.num, self.den
        if c is not None: a, b = self.parts(c); num, den = num + a, den + b
        return num / np.where(den > 0, den, np.nan) - self.X
    def add(self, c): a, b = self.parts(c); self.num += a; self.den += b; self.S.append(c)
def idw_resid(X, w, S):
    m = IDW(X, w)
    for c in S: m.add(c)
    return m.resid()
def station_rmse(R):
    n = (~np.isnan(R)).sum(0); return np.sqrt(np.where(n > 0, np.nansum(R ** 2, 0) / np.maximum(n, 1), np.nan))
def score(R): return float(np.nanmean(station_rmse(R)))
def score_centered(R, min_n=3):
    """mean station SD of the residual = in-sample error after removing each station's own mean offset"""
    n = (~np.isnan(R)).sum(0); mu = np.nansum(R, 0) / np.maximum(n, 1)
    v = np.nansum((R - mu) ** 2, 0) / np.maximum(n, 1); return float(np.nanmean(np.sqrt(np.where(n >= min_n, v, np.nan))))
def offsets(R):
    """station offset = minus the mean residual on the calibration data (0 where no data)"""
    n = (~np.isnan(R)).sum(0); return np.where(n > 0, -np.nansum(R, 0) / np.maximum(n, 1), 0.0)
START = os.environ.get('CITYHEAT_START', 'pair')         # settings v11: greedy selection starts from the best pair; 'single' reproduces settings v2-v10
CACHE = os.environ.get('CITYHEAT_CACHE', '')             # optional folder for finished greedy selections (deterministic; the cache only saves time)
def best_pair(X, w, alive, block=24):
    """the pair of stations with the lowest score when every station is predicted from the pair (each member from the other)"""
    M = ~np.isnan(X); X0 = np.where(M, X, 0.0); Mf = M.astype(float); al = [int(c) for c in alive]; best = (np.inf, None)
    for i, a in enumerate(al[:-1]):
        na = X0[:, [a]] * w[a][None, :]; da = Mf[:, [a]] * w[a][None, :]; rest = al[i + 1:]
        for j in range(0, len(rest), block):
            bs = rest[j:j + block]
            num = na[None] + X0[:, bs].T[:, :, None] * w[bs][:, None, :]; den = da[None] + Mf[:, bs].T[:, :, None] * w[bs][:, None, :]
            R = num / np.where(den > 0, den, np.nan) - X[None]
            n = (~np.isnan(R)).sum(1); sr = np.sqrt(np.where(n > 0, np.nansum(R ** 2, 1) / np.maximum(n, 1), np.nan))
            cnt = (~np.isnan(sr)).sum(1); sc = np.where(cnt > 0, np.nansum(sr, 1) / np.maximum(cnt, 1), np.inf); sc = np.where(np.isfinite(sc), sc, np.inf)
            q = int(np.argmin(sc))
            if sc[q] < best[0]: best = (float(sc[q]), (a, bs[q]))
    return best[1]
def greedy(X, w, kmax, objective=score):
    """greedy forward selection on local data X: start from the best pair (settings v11), then add the station that most reduces the objective"""
    key = None
    if CACHE:
        import hashlib, json
        h = hashlib.sha1(); h.update(np.ascontiguousarray(X).tobytes()); h.update(np.ascontiguousarray(w).tobytes()); h.update(f'{X.shape}|{kmax}|{objective.__name__}|{START}'.encode())
        key = os.path.join(CACHE, h.hexdigest() + '.json')
        if os.path.exists(key): return json.load(open(key))
    m = IDW(X, w); N = X.shape[1]
    alive = [c for c in range(N) if m.M[:, c].any()]           # a station with no local data cannot be chosen
    if START == 'pair' and kmax >= 2 and len(alive) >= 2:
        if objective is score: pair = best_pair(X, w, alive)
        else:
            import itertools
            v = [(objective(idw_resid(X, w, [a, b])), (a, b)) for a, b in itertools.combinations(alive, 2)]; v = [t for t in v if np.isfinite(t[0])]
            pair = min(v, key=lambda t: t[0])[1] if v else None
        if pair is not None: m.add(pair[0]); m.add(pair[1])
    while len(m.S) < kmax:
        vals = [(objective(m.resid(c)), c) for c in alive if c not in m.S]
        vals = [v for v in vals if np.isfinite(v[0])]
        m.add(min(vals)[1] if vals else next(c for c in range(N) if c not in m.S))
    out = [int(c) for c in m.S]
    if key:
        os.makedirs(CACHE, exist_ok=True); json.dump(out, open(key + '.tmp', 'w')); os.replace(key + '.tmp', key)
    return out
def max_spread(D, kmax, lat, lon):
    """farthest-point sampling from coordinates only: start nearest the centroid, then maximise the minimum distance"""
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    S = [int(np.argmin(np.hypot((lo - lo.mean()) * np.cos(np.radians(la.mean())), la - la.mean())))]
    while len(S) < kmax: S.append(int(np.argmax(np.where(np.isin(np.arange(len(la)), S), -1, D[:, S].min(1)))))
    return S
def boot_diff(Ra, Rb, groups, B=1000, seed=SEED):
    """day-block bootstrap of score(Ra) - score(Rb); returns 2.5 and 97.5 percentiles"""
    g = pd.factorize(groups)[0]
    def agg(R): d = pd.DataFrame(R ** 2).groupby(g); return d.sum(min_count=1).fillna(0).values, d.count().values
    sa, ca = agg(Ra); sb, cb = agg(Rb); nd = sa.shape[0]; r = np.random.default_rng(seed)
    m = lambda s, c: np.nanmean(np.sqrt(np.where(c > 0, s / np.maximum(c, 1), np.nan)))
    out = []
    for _ in range(B):
        i = r.integers(0, nd, nd); out.append(m(sa[i].sum(0), ca[i].sum(0)) - m(sb[i].sum(0), cb[i].sum(0)))
    return np.percentile(out, [2.5, 97.5])

# ---------------------------------------------------------------- multi-city design (settings v4)
FEATS7 = ['built_share_500m', 'tree_share_500m', 'water_share_500m', 'dist_water_m', 'dist_urban_edge_m',
          'elevation_rel_city_m', 'elevation_rel_500m_m', 'bld_height_500m', 'lcz_built_share_500m', 'lcz_compact_share_500m']   # settings v6: ten features (name kept)
def summer_design(interim, city):
    """test = 1 Jul-31 Aug, campaign window = 15 May-30 Jun of the year with most candidates (availability only, no temperatures)"""
    W, inv = load_city(interim, city)
    if SENSOR:
        mm = pd.read_csv(os.path.join(interim, 'measurement_metadata_all.csv'), dtype=str); mm = mm[mm.city_folder == city].drop_duplicates('station_id').set_index('station_id').sensor_type.str.strip()
        keep_s = inv.file_key.map(mm).values == SENSOR; W, inv = W.loc[:, keep_s], inv.loc[keep_s]
    nm = night_mask(W, city); nid = night_id(W, city); best = None
    for y in sorted(set(nid.year)):
        test = nm & (nid >= f'{y}-07-01') & (nid <= f'{y}-08-31'); camp = nm & (nid >= f'{y}-05-15') & (nid <= f'{y}-06-30')
        if len(set(nid[test])) < 62 or len(set(nid[camp])) < 47: continue
        keep = (W[test].notna().mean() >= 0.8) & (W[camp].notna().mean() >= 0.8)
        if best is None or int(keep.sum()) >= best['n']: best = dict(n=int(keep.sum()), year=int(y), test=test, camp=camp, keep=keep.values)
    if best is None: return None
    W2 = W.loc[:, best['keep']]; inv2 = inv.loc[W2.columns]
    F = pd.read_csv(os.path.join(interim, 'map_features.csv')); F = F[F.city == city].set_index('station_id').loc[W2.columns]
    prior = nm & (nid.month.isin([7, 8])) & (nid.year < best['year'])
    return dict(city=city, year=best['year'], W=W2, inv=inv2, F=F, X=W2.values.astype(float), test=best['test'], camp=best['camp'], prior=prior, nid=nid,
                D=dist_km(inv2.lat, inv2.lon), n_dropped_colocated=inv.attrs.get('n_dropped_colocated', 0), n_total=W.shape[1])
def bbox_area_km2(lat, lon):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return max((np.ptp(lat) * 111.32) * (np.ptp(lon) * 111.32 * np.cos(np.radians(lat.mean()))), 1e-6)
def spaced_top(order, D, k, area):
    """take sites in the given priority order, enforcing a minimum spacing that is halved until k sites fit"""
    s = 0.5 * np.sqrt(area / k)
    while True:
        S = []
        for c in order:
            if all(D[c, j] >= s for j in S): S.append(int(c))
            if len(S) == k: return S
        s /= 2
def rule_strata(F, k):
    o = np.argsort(F.built_share_500m.values, kind='stable'); return [int(g[len(g) // 2]) for g in np.array_split(o, k)]
def rule_edge(F, D, k, area): return spaced_top(np.argsort(np.abs(F.dist_urban_edge_m.values), kind='stable'), D, k, area)
def rule_clusters(F, k):
    from sklearn.cluster import KMeans
    Z = ((F[FEATS7] - F[FEATS7].mean()) / F[FEATS7].std(ddof=0).replace(0, 1)).values
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z); S = []
    for c in range(k):
        d = ((Z - km.cluster_centers_[c]) ** 2).sum(1); d[S] = np.inf; S.append(int(np.argmin(d)))
    return S
def usefulness(X, w, m=8, reps=30, seed=SEED):
    """mean rise in IDW error when a site is removed from random networks of size m containing it"""
    N = X.shape[1]; m = int(min(m, max(2, N // 2))); r = np.random.default_rng(seed); tot = np.zeros(N); cnt = np.zeros(N)
    for _ in range(int(np.ceil(reps * N / m))):
        S = list(r.choice(N, m, replace=False)); base = score(idw_resid(X, w, S))
        for s in S: tot[s] += score(idw_resid(X, w, [j for j in S if j != s])) - base; cnt[s] += 1
    return tot / np.maximum(cnt, 1), cnt
def campaign_masks(d, days, n_rep=8):
    """boolean masks for n_rep campaigns of `days` nights ending at evenly spaced nights inside the campaign window"""
    nights = pd.DatetimeIndex(sorted(set(d['nid'][d['camp']]))); idx = np.unique(np.linspace(days - 1, len(nights) - 1, n_rep).round().astype(int))
    return [d['camp'] & (d['nid'] > nights[i] - pd.Timedelta(days=days)) & (d['nid'] <= nights[i]) for i in idx]

def rule_lcz_strata(F, D, k):
    """sites shared out across local climate zones in proportion to how many candidates each zone holds
    (largest-remainder rounding); inside a zone, the most central site first, then the site farthest from those already chosen"""
    cls = F.lcz_class.values; u, cnt = np.unique(cls, return_counts=True); quota = cnt / cnt.sum() * k; base = np.floor(quota).astype(int)
    base[np.argsort(-(quota - base), kind='stable')[:k - base.sum()]] += 1; S = []
    for c, n in sorted(zip(u, base), key=lambda t: (-t[1], t[0])):
        for _ in range(int(n)):
            cand = [int(i) for i in np.where(cls == c)[0] if i not in S]
            S.append(cand[int(np.argmin(D[np.ix_(cand, cand)].mean(1)))] if not S else cand[int(np.argmax(D[np.ix_(cand, S)].min(1)))])
    return S

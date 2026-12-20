#!/usr/bin/env python3
"""41_explanation.py - settings v13 explanation C1 (pattern stability, variance split) and C3 (weather), per city.
Addendum 4 fixes details. Descriptive only.
C1  Spearman, R-squared (squared Pearson) and RMSE (K) between the test-night static pattern and the static pattern of
    each campaign (1, 7, 30 nights; the eight of settings v6) and of earlier summers (July-August nights of each earlier
    year with at least 31 nights, and all earlier years pooled; history cities only).
    Variance split on test-period night hours with at least 90% of candidates: missing anomalies set to the station's
    mean anomaly; share of the sum of squared anomalies carried by the static pattern (1 - SS(A - pattern)/SS(A)) and
    by the first 1, 2, 3 singular vectors of the anomaly matrix (uncentred).
C3  nightly spatial SD of the station night-mean anomaly (stations with >= 4 of 7 hours) against ERA5 night means
    (22:00-05:00 local) of 10 m wind and total cloud from data/weather/era5_<City>_<year>.csv (Open-Meteo at the mean of
    the public station coordinates, not the candidates' centroid: a stated deviation); Spearman over the nights of the
    campaign window and test window. Added comparison: the 7-night block of the campaign window (consecutive nights) with
    the lowest mean of z(wind) + z(cloud), z over the campaign window's nights; greedy IDW sites plus offsets from that
    block, against the eight evenly spaced 7-night campaigns.
Output: results/v13/explanation/c1_stability_<City>.csv, c1_variance_<City>.json, c3_weather_<City>.json
Run from the 'City Heat' folder:  python3 code/41_explanation.py <City>
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

city = sys.argv[1]; OUT = os.path.join(L.ROOT, 'results', 'v13', 'explanation'); os.makedirs(OUT, exist_ok=True)
d = L.design(city); X, Xt, w, N = d['X'], d['Xt'], d['w'], d['N']; pt = d['pattern_test']; nid = d['nid']
def comp(p):
    ok = np.isfinite(p) & np.isfinite(pt)
    return dict(n=int(ok.sum()), spearman=float(spearmanr(p[ok], pt[ok])[0]), r2=float(pearsonr(p[ok], pt[ok])[0] ** 2), rmse_K=float(np.sqrt(np.mean((p[ok] - pt[ok]) ** 2))))
rows = []
for n in (1, 7, 30):
    for r, p in enumerate(L.campaign_patterns(d, n)): rows.append(dict(city=city, source=f'campaign_{n}', instance=r, **comp(p)))
years = pd.DatetimeIndex(nid).year; jj = np.isin(pd.DatetimeIndex(nid).month, [7, 8]) & ch.night_mask(d['W'], city)
for y in sorted(set(years[d['prior']])):
    mk = jj & (years == y)
    if len(set(np.asarray(nid[mk]))) >= 31: rows.append(dict(city=city, source='earlier_summer', instance=int(y), **comp(L.static_pattern(X, mk))))
if d['prior'].any(): rows.append(dict(city=city, source='earlier_summers_pooled', instance=-1, **comp(L.static_pattern(X, d['prior']))))
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'c1_stability_{city}.csv'), index=False)
# variance split
A = L.anomaly(Xt); keep = (~np.isnan(A)).mean(1) >= 0.9; A = A[keep]; mu = np.nanmean(A, 0); A = np.where(np.isnan(A), mu[None, :], A)
ss = float((A ** 2).sum()); s = np.linalg.svd(A, compute_uv=False)
var = dict(city=city, hours_used=int(keep.sum()), hours_test=int(len(Xt)), static_pattern_share=float(1 - ((A - mu[None, :]) ** 2).sum() / ss),
           modes_share={str(r): float((s[:r] ** 2).sum() / (s ** 2).sum()) for r in (1, 2, 3)})
json.dump(var, open(os.path.join(OUT, f'c1_variance_{city}.json'), 'w'), indent=1)
# C3 weather
E = pd.read_csv(os.path.join(L.ROOT, 'data', 'weather', f'era5_{city}_{d["year"]}.csv'), parse_dates=['time_utc']).set_index('time_utc')
E.index = E.index.tz_localize('UTC').tz_convert(ch.TZ[city]); E = E[np.isin(E.index.hour, ch.NIGHT)]
E['nid'] = (E.index - pd.Timedelta(hours=12)).tz_localize(None).normalize(); wx = E.groupby('nid')[['wind_speed_10m_ms', 'cloud_cover_pct']].mean()
Af = L.anomaly(X); sel = d['camp'] | d['test']; g = np.asarray(nid)
sd = {}
for n0 in np.unique(g[sel]):
    rr = sel & (g == n0); a = Af[rr]; c = (~np.isnan(a)).sum(0); m = np.where(c >= 4, np.nansum(a, 0) / np.maximum(c, 1), np.nan)
    if np.isfinite(m).sum() >= 8: sd[pd.Timestamp(n0)] = float(np.nanstd(m))
S = pd.Series(sd, name='spatial_sd').to_frame().join(wx, how='inner')
res = dict(city=city, nights=len(S), spearman_wind=float(spearmanr(S.spatial_sd, S.wind_speed_10m_ms)[0]), spearman_cloud=float(spearmanr(S.spatial_sd, S.cloud_cover_pct)[0]))
cw = wx.loc[wx.index.isin(pd.DatetimeIndex(sorted(set(g[d['camp']]))))]; z = ((cw - cw.mean()) / cw.std(ddof=0)).sum(1)
nights = pd.DatetimeIndex(sorted(set(g[d['camp']]))); blocks = [(nights[i], nights[i + 6]) for i in range(len(nights) - 6) if (nights[i + 6] - nights[i]).days == 6]
calm = min(blocks, key=lambda b: z.loc[b[0]:b[1]].mean()); mk = d['camp'] & (pd.DatetimeIndex(nid) >= calm[0]) & (pd.DatetimeIndex(nid) <= calm[1])
KS = [k for k in d['KS'] if k <= 16]
def design_err(mk):
    Xc = X[mk]; S_ = ch.greedy(Xc, w, max(KS), ch.score)
    return {k: ch.score(ch.idw_resid(Xt, w, S_[:k]) + ch.offsets(ch.idw_resid(Xc, w, S_[:k]))[None, :]) for k in KS}
calm_err = design_err(mk); even = [design_err(m) for m in ch.campaign_masks(d, 7)]
res.update(calm_block=[str(calm[0].date()), str(calm[1].date())], calm_block_z=float(z.loc[calm[0]:calm[1]].mean()),
           calm_campaign_error={str(k): v for k, v in calm_err.items()}, even_campaigns_mean_error={str(k): float(np.mean([e[k] for e in even])) for k in KS},
           calm_beats_even_count={str(k): int(sum(calm_err[k] < e[k] for e in even)) for k in KS})
json.dump(res, open(os.path.join(OUT, f'c3_weather_{city}.json'), 'w'), indent=1)
print(city, 'C1 rows', len(rows), '| static share', round(var['static_pattern_share'], 2), '| C3 nights', len(S), 'rho wind', round(res['spearman_wind'], 2), 'cloud', round(res['spearman_cloud'], 2), flush=True)

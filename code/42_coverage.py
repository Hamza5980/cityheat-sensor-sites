#!/usr/bin/env python3
"""42_coverage.py - settings v13 coverage_check (B3), per city. Addendum 4 fixes details. Descriptive only.
Domain: convex hull of the city's candidates buffered by 1 km, sampled on a 100 m grid (local equirectangular km grid).
Variables at every grid point and at every candidate, computed by the same code:
  landsat_day      mean of valid 30 m pixels within 250 m (Turku 500 m), at least half valid
  modis_night      value of the 1 km pixel containing the point
  ecostress_night  mean of valid 70 m pixels within 250 m, at least half valid (G1 cities)
  built_share_500m, tree_share_500m   ESA WorldCover 2021 class 50 / class 10 share within 500 m
  elevation_rel_city_m                Copernicus DEM at the point minus the median over the candidates
Measures per variable (standardised by the domain SD): Wasserstein distance between candidates and domain; share of
the domain's 5th-95th percentile range spanned by the candidates. Null: 500 random sets of the same size from the
domain grid (seed 20261218); reported as the share of random sets with a distance at most the candidates' (lower =
candidates more representative than that share of random sets) and the same for the span.
Output: results/v13/coverage/coverage_<City>.csv
Run from the 'City Heat' folder:  python3 code/42_coverage.py <City>
"""
import os, sys, glob, warnings
import numpy as np, pandas as pd, rasterio
from rasterio.merge import merge
from rasterio.warp import transform as warp_transform
from scipy.spatial import ConvexHull, Delaunay
from scipy.signal import fftconvolve
from scipy.stats import wasserstein_distance
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

city = sys.argv[1]; OUT = os.path.join(L.ROOT, 'results', 'v13', 'coverage'); os.makedirs(OUT, exist_ok=True); M = os.path.join(L.ROOT, 'data', 'maps')
d = L.design(city); lat, lon = d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float)
lat0, lon0 = lat.mean(), lon.mean(); kx = 111.32 * np.cos(np.radians(lat0)); ky = 111.32
cx, cy = (lon - lon0) * kx, (lat - lat0) * ky
hull = ConvexHull(np.column_stack([cx, cy])); poly = np.column_stack([cx, cy])[hull.vertices]
gx, gy = np.meshgrid(np.arange(cx.min() - 1.1, cx.max() + 1.1, 0.1), np.arange(cy.min() - 1.1, cy.max() + 1.1, 0.1)); gx, gy = gx.ravel(), gy.ravel()
inside = Delaunay(poly).find_simplex(np.column_stack([gx, gy])) >= 0
def seg_dist(px, py, a, b):
    ab = b - a; t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / max((ab ** 2).sum(), 1e-12), 0, 1)
    return np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1]))
dist = np.min([seg_dist(gx, gy, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))], axis=0)
dom = inside | (dist <= 1.0); gx, gy = gx[dom], gy[dom]; glat, glon = lat0 + gy / ky, lon0 + gx / kx
PLAT, PLON = np.concatenate([lat, glat]), np.concatenate([lon, glon]); nc = len(lat)
radius_m = 250.0 if (d['F'].coord_decimals >= 4).all() else 500.0
def disk(ry, rx):
    ny, nx = int(np.ceil(ry[0] / ry[1])), int(np.ceil(rx[0] / rx[1])); yy, xx = np.mgrid[-ny:ny + 1, -nx:nx + 1]
    return (np.hypot(yy * ry[1], xx * rx[1]) <= ry[0]).astype(float)
def sample_mean(a, T, crs, R):
    """nan-aware disk mean of raster a (radius R metres), sampled at all points; needs >= half valid"""
    if crs.is_geographic: x, y = PLON, PLAT; dy, dx = abs(T.e) * 111320.0, T.a * 111320.0 * np.cos(np.radians(lat0))
    else: x, y = map(np.asarray, warp_transform('EPSG:4326', crs, list(PLON), list(PLAT))); dy, dx = abs(T.e), T.a
    K = disk((R, dy), (R, dx)); v = np.isfinite(a); s = fftconvolve(np.where(v, a, 0.0), K, mode='same'); c = fftconvolve(v.astype(float), K, mode='same')
    r = np.floor((y - T.f) / T.e).astype(int); cc = np.floor((x - T.c) / T.a).astype(int); h, w_ = a.shape
    ok = (r >= 0) & (r < h) & (cc >= 0) & (cc < w_); out = np.full(len(x), np.nan)
    frac = np.where(ok, c[np.clip(r, 0, h - 1), np.clip(cc, 0, w_ - 1)] / K.sum(), 0)
    val = np.where(ok, s[np.clip(r, 0, h - 1), np.clip(cc, 0, w_ - 1)] / np.maximum(c[np.clip(r, 0, h - 1), np.clip(cc, 0, w_ - 1)], 1e-9), np.nan)
    return np.where(ok & (frac >= 0.5 - 1e-9), val, np.nan)
def read(path):
    with rasterio.open(path) as s:
        a = s.read(1).astype('float64'); T = s.transform; crs = s.crs
        if s.nodata is not None and not np.isnan(s.nodata): a[a == s.nodata] = np.nan
    return a, T, crs
V = {}
a, T, crs = read(os.path.join(M, 'lst_landsat', f'landsat_day_{city}_main.tif')); V['landsat_day'] = sample_mean(a, T, crs, radius_m)
a, T, crs = read(os.path.join(M, 'modis_night', f'modis_night_{city}_main.tif'))
r = np.floor((PLAT - T.f) / T.e).astype(int); c = np.floor((PLON - T.c) / T.a).astype(int); ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
V['modis_night'] = np.where(ok, a[np.clip(r, 0, a.shape[0] - 1), np.clip(c, 0, a.shape[1] - 1)], np.nan)
p = os.path.join(M, 'ecostress_night', f'ecostress_night_{city}.tif')
if os.path.exists(p): a, T, crs = read(p); V['ecostress_night'] = sample_mean(a, T, crs, radius_m)
pad = 0.02; bnd = (PLON.min() - pad * 2, PLAT.min() - pad, PLON.max() + pad * 2, PLAT.max() + pad)
def mosaic(pattern):
    ds = [rasterio.open(f) for f in sorted(glob.glob(pattern))]; ds2 = [s for s in ds if s.bounds.left < bnd[2] and s.bounds.right > bnd[0] and s.bounds.bottom < bnd[3] and s.bounds.top > bnd[1]]
    arr, T = merge(ds2, bounds=bnd); crs = ds2[0].crs; [s.close() for s in ds]; return arr[0], T, crs
lc, T, crs = mosaic(os.path.join(M, 'worldcover', '*.tif'))
for nm, cls in (('built_share_500m', 50), ('tree_share_500m', 10)):
    V[nm] = sample_mean(np.where(lc == 0, np.nan, (lc == cls).astype(float)), T, crs, 500.0)
dem, T, crs = mosaic(os.path.join(M, 'dem', '*.tif')); dem = dem.astype(float)
r = np.floor((PLAT - T.f) / T.e).astype(int); c = np.floor((PLON - T.c) / T.a).astype(int); el = dem[r, c]; V['elevation_rel_city_m'] = el - np.median(el[:nc])
rng = np.random.default_rng(L.SEED_NEW); rows = []
for nm, v in V.items():
    cv, dv = v[:nc], v[nc:]; cv, dv = cv[np.isfinite(cv)], dv[np.isfinite(dv)]
    if len(cv) < 5 or len(dv) < 50: continue
    sd = dv.std() or 1.0; zc, zd = cv / sd, dv / sd; q05, q95 = np.percentile(zd, [5, 95])
    span = lambda z: float(np.clip((min(z.max(), q95) - max(z.min(), q05)) / max(q95 - q05, 1e-12), 0, 1))
    W0, S0 = wasserstein_distance(zc, zd), span(zc); Wn, Sn = [], []
    for _ in range(500):
        z = zd[rng.choice(len(zd), len(zc), replace=False)]; Wn.append(wasserstein_distance(z, zd)); Sn.append(span(z))
    rows.append(dict(city=city, variable=nm, n_candidates=len(cv), n_domain=len(dv), wasserstein_sd=W0, span_5_95=S0,
                     share_random_with_wasserstein_le=float(np.mean(np.array(Wn) <= W0)), random_wasserstein_median=float(np.median(Wn)),
                     share_random_with_span_le=float(np.mean(np.array(Sn) <= S0)), random_span_median=float(np.median(Sn)),
                     cand_mean_minus_domain_mean_sd=float(zc.mean() - zd.mean())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'coverage_{city}.csv'), index=False)
print(pd.DataFrame(rows)[['variable', 'n_domain', 'wasserstein_sd', 'share_random_with_wasserstein_le', 'span_5_95', 'cand_mean_minus_domain_mean_sd']].round(2).to_string(index=False))

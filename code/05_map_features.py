"""05_map_features.py - map features for every station from local map tiles (no network needed).
Layers: ESA WorldCover 2021 v200 (10 m land cover) and Copernicus DEM GLO-30 (30 m elevation), downloaded by download_maps.sh.
Features (r = 100 m and 500 m): built-up share (proxy for sealed surface), tree share, green share, water share (500 m),
distance to water, signed distance to the urban edge (+ inside built-up area), elevation, elevation relative to the
city's stations, elevation relative to the 500 m neighbourhood. Building height: GHSL GHS-BUILT-H 100 m (mean within 500 m). Local climate zone: Demuzere et al. v3 (class at the station; built and compact shares within 500 m).
Usage: python3 05_map_features.py <interim_dir> <maps_dir> <out_csv> [city ...]
"""
import sys, os, glob, numpy as np, pandas as pd, rasterio
from rasterio.merge import merge
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
interim, maps, out = sys.argv[1:4]; only = sys.argv[4:]; BUF_M, CAP = 2500.0, 2000.0
def mosaic(pattern, bounds):
    fs = sorted(glob.glob(pattern)); ds = []
    for f in fs:
        d = rasterio.open(f); b = d.bounds
        if b.left < bounds[2] and b.right > bounds[0] and b.bottom < bounds[3] and b.top > bounds[1]: ds.append(d)
        else: d.close()
    if not ds: return None, None
    a, tr = merge(ds, bounds=bounds); [d.close() for d in ds]; return a[0], tr
def disk(r_m, dy, dx):
    ny, nx = int(np.ceil(r_m / dy)), int(np.ceil(r_m / dx)); yy, xx = np.mgrid[-ny:ny + 1, -nx:nx + 1]
    return (np.hypot(yy * dy, xx * dx) <= r_m)
def share(mask, r, c, k):
    hy, hx = k.shape[0] // 2, k.shape[1] // 2; w = mask[r - hy:r + hy + 1, c - hx:c + hx + 1]
    return float(w[k].mean()) if w.shape == k.shape else np.nan
rows = []
for city in sorted(ch.TZ):
    if only and city not in only: continue
    W, inv = ch.load_city(interim, city, min_sep_m=None); la, lo = inv.lat.values.astype(float), inv.lon.values.astype(float)
    dlat = BUF_M / 111320.0; dlon = dlat / np.cos(np.radians(la.mean())); bounds = (lo.min() - dlon, la.min() - dlat, lo.max() + dlon, la.max() + dlat)
    F = pd.DataFrame(dict(city=city, station_id=inv.index, lat=la, lon=lo, coord_decimals=inv.coord_decimals.values))
    lc, tr = mosaic(os.path.join(maps, 'worldcover', '*.tif'), bounds)
    if lc is None: print(city, 'no land-cover tile found'); 
    else:
        dy = abs(tr.e) * 111320.0; dx = tr.a * 111320.0 * np.cos(np.radians(la.mean()))
        r_ = np.floor((la - tr.f) / tr.e).astype(int); c_ = np.floor((lo - tr.c) / tr.a).astype(int)
        built, tree, water = lc == 50, lc == 10, lc == 80; green = np.isin(lc, [10, 20, 30, 40, 90, 95, 100])
        F['landcover_class'] = lc[r_, c_]; F['landcover_missing_share'] = float((lc == 0).mean())
        for R in (100, 500):
            k = disk(R, dy, dx)
            for nm, m in [('built', built), ('tree', tree), ('green', green)] + ([('water', water)] if R == 500 else []):
                F[f'{nm}_share_{R}m'] = [share(m, r, c, k) for r, c in zip(r_, c_)]
        F['dist_water_m'] = np.minimum(ndi.distance_transform_edt(~water, sampling=(dy, dx))[r_, c_], CAP) if water.any() else CAP
        n = max(1, int(round(250 / dy))); urban = ndi.uniform_filter(built.astype('float32'), size=(2 * n + 1, 2 * max(1, int(round(250 / dx))) + 1)) >= 0.5
        din = ndi.distance_transform_edt(urban, sampling=(dy, dx)); dout = ndi.distance_transform_edt(~urban, sampling=(dy, dx))
        F['dist_urban_edge_m'] = np.clip(np.where(urban[r_, c_], din[r_, c_], -dout[r_, c_]), -CAP, CAP)
    dem, tr = mosaic(os.path.join(maps, 'dem', '*.tif'), bounds)
    if dem is None: print(city, 'no elevation tile found')
    else:
        dem = dem.astype('float32'); dy = abs(tr.e) * 111320.0; dx = tr.a * 111320.0 * np.cos(np.radians(la.mean()))
        r_ = np.floor((la - tr.f) / tr.e).astype(int); c_ = np.floor((lo - tr.c) / tr.a).astype(int)
        F['elevation_m'] = dem[r_, c_]; F['elevation_rel_city_m'] = F.elevation_m - F.elevation_m.median()
        k = disk(500, dy, dx).astype('float32'); F['elevation_rel_500m_m'] = F.elevation_m - (ndi.convolve(dem, k / k.sum(), mode='nearest'))[r_, c_]
    # building height: GHSL GHS-BUILT-H R2023A, average net building height 2018, 100 m, Mollweide
    hf = sorted(glob.glob(os.path.join(maps, 'ghsl_height', '*.tif')))
    if hf:
        from rasterio.warp import transform as _tr
        crs = rasterio.open(hf[0]).crs; x, y = map(np.asarray, _tr('EPSG:4326', crs, list(lo), list(la)))
        bh, tr = mosaic(os.path.join(maps, 'ghsl_height', '*.tif'), (x.min() - 1500, y.min() - 1500, x.max() + 1500, y.max() + 1500))
        if bh is None: print(city, 'no building-height tile found')
        else:
            bh = bh.astype('float32'); bh[(bh < 0) | (bh > 500)] = np.nan
            r_ = np.floor((y - tr.f) / tr.e).astype(int); c_ = np.floor((x - tr.c) / tr.a).astype(int)
            F['bld_height_100m_px'] = np.nan_to_num(bh[r_, c_]); k = disk(500, abs(tr.e), tr.a)
            F['bld_height_500m'] = [float(np.nanmean(np.nan_to_num(bh[r - k.shape[0] // 2:r + k.shape[0] // 2 + 1, c - k.shape[1] // 2:c + k.shape[1] // 2 + 1])[k])) for r, c in zip(r_, c_)]
    # local climate zone: Demuzere et al. global map v3 (Zenodo 8419340), about 100 m, classes 1-10 built, 11-17 natural
    lz, tr = mosaic(os.path.join(maps, 'lcz', '*.tif'), bounds)
    if lz is None: print(city, 'no climate-zone map found')
    else:
        dy = abs(tr.e) * 111320.0; dx = tr.a * 111320.0 * np.cos(np.radians(la.mean()))
        r_ = np.floor((la - tr.f) / tr.e).astype(int); c_ = np.floor((lo - tr.c) / tr.a).astype(int); k = disk(500, dy, dx)
        F['lcz_class'] = lz[r_, c_]; built = (lz >= 1) & (lz <= 10); compact = (lz >= 1) & (lz <= 3)
        F['lcz_built_share_500m'] = [share(built, r, c, k) for r, c in zip(r_, c_)]
        F['lcz_compact_share_500m'] = [share(compact, r, c, k) for r, c in zip(r_, c_)]
    rows.append(F); print(city, len(F), 'stations done', flush=True)
A = pd.concat(rows, ignore_index=True)
A['valid_100m'] = A.coord_decimals >= 4; A['valid_500m'] = A.coord_decimals >= 3
A.to_csv(out, index=False); print('wrote', out, A.shape)

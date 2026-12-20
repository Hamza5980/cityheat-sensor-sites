#!/usr/bin/env python3
"""30_map_features_external.py - settings v13 external_test.map_features: the same map features as 05_map_features.py
for the external test cities (Madison, Twin Cities), from the same global layers (ESA WorldCover 2021 v200, Copernicus DEM
GLO-30, GHSL GHS-BUILT-H R2023A 100 m, Demuzere et al. LCZ map v3) downloaded by download_maps*.sh.

city_features() is the per-city block of 05_map_features.py unchanged (copied, not rewritten). 'check' runs it on a
FAIRUrbTemp city and compares with data/interim/map_features.csv to show that the copy gives identical numbers.
Stations: every station with hourly data (co-located stations are merged later, as in Europe).
Coordinate precision: Madison as given (5 to 8 decimals); Twin Cities degrees and decimal minutes to 0.001' (equivalent 4).
Output: data/external/map_features_external.csv (stays in the project folder: holds Twin Cities coordinates, licence ND).

Run from the 'City Heat' folder:  python3 code/30_map_features_external.py [Madison] [TwinCities]   (or: ... check Bern)
"""
import sys, os, glob, numpy as np, pandas as pd, rasterio
from rasterio.merge import merge
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPS = os.path.join(ROOT, 'data', 'maps'); BUF_M, CAP = 2500.0, 2000.0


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


def city_features(city, ids, la, lo, coord_decimals, maps=MAPS):
    dlat = BUF_M / 111320.0; dlon = dlat / np.cos(np.radians(la.mean())); bounds = (lo.min() - dlon, la.min() - dlat, lo.max() + dlon, la.max() + dlat)
    F = pd.DataFrame(dict(city=city, station_id=ids, lat=la, lon=lo, coord_decimals=coord_decimals))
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
    F['valid_100m'] = F.coord_decimals >= 4; F['valid_500m'] = F.coord_decimals >= 3
    return F


def stations(city):
    if city == 'Madison':
        S = pd.read_csv(os.path.join(ROOT, 'data/external/madison/raw/knb-lter-ntl/WSC_Station_locations.csv'), dtype=str, encoding='utf-8-sig')
        cols = pd.read_parquet(os.path.join(ROOT, 'data/external/madison/interim/hourly_qc_Madison.parquet')).columns
        S = S[S.SID.isin(cols)]
        dec = [min(len(a.partition('.')[2]), len(b.partition('.')[2])) for a, b in zip(S.LATITUDE, S.LONGITUDE)]
        return S.SID.values, S.LATITUDE.astype(float).values, S.LONGITUDE.astype(float).values, np.array(dec)
    if city == 'TwinCities':
        S = pd.read_csv(os.path.join(ROOT, 'data/external/twincities/interim/stations_TwinCities.csv'))
        return S.station_id.values, S.lat.values.astype(float), S.lon.values.astype(float), S.coord_decimals_equiv.values
    raise SystemExit(f'unknown city {city}')


def check(city):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cityheat as ch
    W, inv = ch.load_city(os.path.join(ROOT, 'data', 'interim'), city, min_sep_m=None)
    F = city_features(city, inv.index, inv.lat.values.astype(float), inv.lon.values.astype(float), inv.coord_decimals.values)
    R = pd.read_csv(os.path.join(ROOT, 'data', 'interim', 'map_features.csv')); R = R[R.city == city].set_index('station_id').loc[F.station_id]
    num = [c for c in F.columns if c not in ('city', 'station_id')]
    diff = {c: float(np.nanmax(np.abs(F[c].astype(float).values - R[c].astype(float).values))) for c in num}
    print(city, len(F), 'stations; largest absolute difference per column:', diff)
    print('IDENTICAL up to CSV rounding (1e-4)' if max(diff.values()) < 1e-4 else 'DIFFERENT')


if __name__ == '__main__':
    if sys.argv[1:2] == ['check']: check(sys.argv[2]); sys.exit()
    # one file per city, then combined (the Twin Cities area needs several GB of memory at 10 m)
    for city in (sys.argv[1:] or ['Madison', 'TwinCities']):
        ids, la, lo, dec = stations(city); F = city_features(city, ids, la, lo, dec)
        F.to_csv(os.path.join(ROOT, 'data', 'external', f'map_features_{city}.csv'), index=False); print(city, len(F), 'stations done', flush=True)
    parts = [os.path.join(ROOT, 'data', 'external', f'map_features_{c}.csv') for c in ('Madison', 'TwinCities')]
    if all(os.path.exists(q) for q in parts):
        A = pd.concat([pd.read_csv(q) for q in parts], ignore_index=True); p = os.path.join(ROOT, 'data', 'external', 'map_features_external.csv')
        A.to_csv(p, index=False); print('wrote', p, A.shape)

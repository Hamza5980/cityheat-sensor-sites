#!/usr/bin/env python3
"""56a_ecostress_prior.py - settings v13 addendum 8, M1: ECOSTRESS night composite from scenes BEFORE the test year
(addendum 1 composite rule, code 32, restricted by year), for the cities where the G1 rule holds with those scenes
(Basel, Biel, Freiburg), and station values by the settings v13 rule (code 33).
Output: data/maps/ecostress_night/ecostress_night_<City>_prior.tif, data/interim/free_map_values_hist_v13.csv
Run from the 'City Heat' folder:  python3 code/56a_ecostress_prior.py"""
import os, sys, json, importlib.util, warnings
import numpy as np, pandas as pd, rasterio
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'code'))
def mod(name, f):
    s = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'code', f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
g1, c32, c33 = mod('g1', '31_ecostress_g1.py'), mod('c32', '32_free_map_composites.py'), mod('c33', '33_free_map_station_values.py')
rows, log = [], {}
for city in ['Basel', 'Biel', 'Freiburg']:
    G = json.load(open(os.path.join(ROOT, 'results', 'v13', 'g1', f'g1_{city}.json'))); ty = G['test_year']
    usable_prior = sum(v for k, v in G['usable_by_year'].items() if int(k) < ty)
    assert usable_prior >= 10, f'{city}: G1 not met before the test year'
    D = pd.read_csv(os.path.join(ROOT, 'results', 'v13', 'g1', f'g1_{city}_scenes.csv')); D = D[D.night & D.has_lst & (D.year < ty)]
    S = g1.scenes(city); grids = {}
    for s, z in zip(D.stamp_utc, D.zone):
        key = (pd.Timestamp(s).strftime('%Y%j%H%M%S'), z); Lr = S[key]
        with rasterio.open(Lr['LST']) as d: lst = d.read(1).astype('float64'); T = d.transform
        with rasterio.open(Lr['QC']) as d: qc = d.read(1)
        with rasterio.open(Lr['cloud']) as d: cl = d.read(1)
        ok = np.isfinite(lst) & (lst > 0) & (qc != -99999) & ((qc & 3) == 0) & (((qc >> 2) & 3) == 0) & (cl == 0)
        grids.setdefault((tuple(T)[:6], lst.shape), []).append(np.where(ok, lst - 273.15, np.nan).astype('float32'))
    (Tk, shape), arrs = max(grids.items(), key=lambda kv: len(kv[1]))
    from rasterio.warp import reproject, Resampling
    for (tk, sh), Aa in grids.items():
        if (tk, sh) == (Tk, shape): continue
        for a in Aa:
            dst = np.full(shape, np.nan, dtype='float32')
            reproject(a, dst, src_transform=rasterio.Affine(*tk), src_crs='EPSG:4326', dst_transform=rasterio.Affine(*Tk), dst_crs='EPSG:4326', resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
            arrs.append(dst)
    comp = c32.median_stack(np.stack(arrs)); path = os.path.join(ROOT, 'data', 'maps', 'ecostress_night', f'ecostress_night_{city}_prior.tif')
    c32.write(path, comp, rasterio.Affine(*Tk), 'float32', np.nan)
    ids, lat, lon, dec = c33.stations(city); radius = np.where(np.asarray(dec) >= 4, 250.0, 500.0)
    v, share = c33.values(path, lat, lon, radius, single_pixel=False); filled = ~np.isfinite(v); med = float(np.nanmedian(v))
    rows.append(pd.DataFrame(dict(city=city, station_id=ids, ecostress_night_prior=np.where(filled, med, v), ecostress_night_prior_filled=filled)))
    log[city] = dict(test_year=ty, night_scenes_used=len(arrs), years=sorted(set(int(y) for y in D.year)), usable_scenes_before_test_year=usable_prior, stations_filled=int(filled.sum()), stations=int(len(v)))
    print(city, log[city], flush=True)
pd.concat(rows).to_csv(os.path.join(ROOT, 'data', 'interim', 'free_map_values_hist_v13.csv'), index=False)
os.makedirs(os.path.join(ROOT, 'results', 'v13', 'historical'), exist_ok=True)
json.dump(log, open(os.path.join(ROOT, 'results', 'v13', 'historical', 'ecostress_prior_log.json'), 'w'), indent=1)

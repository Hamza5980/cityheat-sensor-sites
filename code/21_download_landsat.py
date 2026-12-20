#!/usr/bin/env python3
"""21_download_landsat.py - settings v13, free map 'landsat_day'.

Landsat 8 and 9 Collection 2 Level-2 surface temperature (30 m), June to August, median of clear-sky
observations per city, read from Microsoft Planetary Computer (no account needed).

Outputs in data/maps/lst_landsat/:
  landsat_day_<City>_main.tif    median over 2013-2024 (deg C)
  landsat_day_<City>_prior.tif   median over 2013 to the year before the city's test year (deg C)
  landsat_day_<City>_count.tif   number of clear observations behind the main median
  landsat_day_<City>_log.json    scenes used, grid, settings
Areas come from config/download_areas_v13.json (public station coordinates only).

Run from the 'City Heat' folder:
  python3 code/21_download_landsat.py              # every city not done yet
  python3 code/21_download_landsat.py Basel Bern   # only these
A finished city is skipped on a re-run; delete its _main.tif to redo it.
"""
import os
os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
os.environ.setdefault('CPL_VSIL_CURL_ALLOWED_EXTENSIONS', '.tif,.TIF')
os.environ.setdefault('GDAL_HTTP_MAX_RETRY', '5')
os.environ.setdefault('GDAL_HTTP_RETRY_DELAY', '3')
os.environ.setdefault('VSI_CACHE', 'TRUE')
import sys, json, math, time, warnings, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
import pystac_client
import planetary_computer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'maps', 'lst_landsat')
AREAS = json.load(open(os.path.join(ROOT, 'config', 'download_areas_v13.json')))['areas']
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
YEARS = list(range(2013, 2025))
RES = 30.0
SCALE, OFFSET = 0.00341802, 149.0          # Collection 2 Level-2 surface temperature, kelvin
MAX_SCENE_CLOUD = 80                       # scene-level filter, only to save downloads; pixels are masked with QA_PIXEL
THREADS = 4


def test_year(city):
    p = os.path.join(ROOT, 'results', 'multicity_v11', f'meta_{city}.json')
    if os.path.exists(p): return json.load(open(p))['meta']['year']
    q = os.path.join(ROOT, 'results', 'v13', 'external', f'audit_{city}.json')       # external test cities (gate G3 audit)
    return json.load(open(q))['test_year'] if os.path.exists(q) else None


def utm_grid(a):
    zone = int((a['centre_lon'] + 180) // 6) + 1
    crs = CRS.from_epsg(32600 + zone if a['centre_lat'] >= 0 else 32700 + zone)
    x0, y0, x1, y1 = transform_bounds('EPSG:4326', crs, a['west'], a['south'], a['east'], a['north'], densify_pts=21)
    x0 = math.floor(x0 / RES) * RES; y1 = math.ceil(y1 / RES) * RES
    w = int(math.ceil((x1 - x0) / RES)); h = int(math.ceil((y1 - y0) / RES))
    return crs, from_origin(x0, y1, RES, RES), w, h


def clear_mask(qa):
    """QA_PIXEL bits 0-5 all zero: not fill, not dilated cloud, cirrus, cloud, cloud shadow or snow (water allowed)"""
    return (qa & 0b111111) == 0


def read_item(item, crs, T, w, h):
    for attempt in range(4):
        try:
            hst = planetary_computer.sign(item.assets['lwir11'].href)
            hqa = planetary_computer.sign(item.assets['qa_pixel'].href)
            with rasterio.open(hst) as s, WarpedVRT(s, crs=crs, transform=T, width=w, height=h, resampling=Resampling.nearest, nodata=0) as v:
                st = v.read(1)
            with rasterio.open(hqa) as s, WarpedVRT(s, crs=crs, transform=T, width=w, height=h, resampling=Resampling.nearest, nodata=1) as v:
                qa = v.read(1)
            st = np.where((st > 0) & clear_mask(qa), st, 0).astype(np.uint16)
            return st
        except Exception as e:  # network hiccups: retry, then give up on this scene
            if attempt == 3:
                print(f'    skipped {item.id}: {e}', flush=True); return None
            time.sleep(5 * (attempt + 1))


def nan_median(stack, rows=64, idx=None):
    """median over axis 0 of a uint16 stack where 0 = no data, in kelvin-scaled deg C; row blocks keep memory low.
    idx selects scenes (layers) without copying the whole stack (the stack may be a disk-backed memmap)."""
    n, h, w = stack.shape; med = np.full((h, w), np.nan, np.float32)
    idx = np.arange(n) if idx is None else np.asarray(idx)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for r in range(0, h, rows):
            f = stack[idx, r:r + rows].astype(np.float32); f[f == 0] = np.nan
            med[r:r + rows] = np.nanmedian(f, axis=0)
    return med * SCALE + OFFSET - 273.15


def clear_count(stack, rows=64):
    n, h, w = stack.shape; c = np.zeros((h, w), np.uint16)
    for r in range(0, h, rows): c[r:r + rows] = (stack[:, r:r + rows] > 0).sum(0)
    return c


def write(path, arr, crs, T, dtype, nodata):
    with rasterio.open(path, 'w', driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1, dtype=dtype, crs=crs,
                       transform=T, nodata=nodata, compress='deflate', tiled=True) as d:
        d.write(arr.astype(dtype), 1)


def do_city(cat, city):
    a = AREAS[city]; crs, T, w, h = utm_grid(a); ty = test_year(city)
    print(f'{city}: grid {w} x {h} at 30 m ({crs}), test year {ty}', flush=True)
    items = []
    for y in YEARS:
        s = cat.search(collections=['landsat-c2-l2'], bbox=[a['west'], a['south'], a['east'], a['north']],
                       datetime=f'{y}-06-01/{y}-08-31',
                       query={'platform': {'in': ['landsat-8', 'landsat-9']}, 'eo:cloud_cover': {'lt': MAX_SCENE_CLOUD},
                              'landsat:collection_category': {'eq': 'T1'}})
        items += list(s.items())
    items = sorted({it.id: it for it in items}.values(), key=lambda it: it.id)
    print(f'  {len(items)} scenes found; reading', flush=True)
    # large areas (the external test cities): scenes go to a temporary file on disk instead of memory
    tmp = os.path.join(OUT, f'_stack_{city}.u16') if len(items) * h * w * 2 > 1e9 else None
    buf = np.memmap(tmp, dtype=np.uint16, mode='w+', shape=(max(len(items), 1), h, w)) if tmp else np.zeros((max(len(items), 1), h, w), np.uint16)
    used = []
    with ThreadPoolExecutor(THREADS) as ex:
        for i, (it, st) in enumerate(zip(items, ex.map(lambda it: read_item(it, crs, T, w, h), items))):
            if st is not None and (st > 0).any():
                buf[len(used)] = st; used.append(dict(id=it.id, date=it.datetime.date().isoformat(), year=it.datetime.year, clear_share=float((st > 0).mean())))
            if (i + 1) % 20 == 0: print(f'  {i + 1}/{len(items)} read, {len(used)} with clear pixels', flush=True)
    if not used:
        print(f'  {city}: no clear scenes, nothing written', flush=True)
        if tmp: del buf; os.remove(tmp)
        return
    stack = buf[:len(used)]; years = np.array([u['year'] for u in used])
    main = nan_median(stack); count = clear_count(stack)
    write(os.path.join(OUT, f'landsat_day_{city}_main.tif'), main, crs, T, 'float32', np.nan)
    write(os.path.join(OUT, f'landsat_day_{city}_count.tif'), count, crs, T, 'uint16', 0)
    prior_years = []
    if ty is not None:
        sel = years < ty; prior_years = sorted(set(years[sel].tolist()))
        if len(prior_years) >= 2:
            write(os.path.join(OUT, f'landsat_day_{city}_prior.tif'), nan_median(stack, idx=np.where(sel)[0]), crs, T, 'float32', np.nan)
    log = dict(city=city, settings='v13 free_maps.landsat_day', made=dt.datetime.now().isoformat(timespec='seconds'),
               area=a, crs=str(crs), transform=list(T)[:6], width=w, height=h, test_year=ty, scenes_found=len(items),
               scenes_used=len(used), prior_years=prior_years, prior_written=len(prior_years) >= 2,
               clear_obs_per_pixel=dict(min=int(count.min()), median=float(np.median(count)), max=int(count.max())),
               filters=dict(months=[6, 7, 8], years=[YEARS[0], YEARS[-1]], platforms=['landsat-8', 'landsat-9'], tier='T1',
                            max_scene_cloud=MAX_SCENE_CLOUD, qa='QA_PIXEL bits 0-5 zero'), scenes=used)
    json.dump(log, open(os.path.join(OUT, f'landsat_day_{city}_log.json'), 'w'), indent=1)
    print(f'  {city}: done, {len(used)} scenes, median {np.median(count):.0f} clear observations per pixel', flush=True)
    if tmp:
        del stack, buf; os.remove(tmp)


def main():
    os.makedirs(OUT, exist_ok=True)
    cities = sys.argv[1:] or list(AREAS)
    cat = pystac_client.Client.open(STAC)
    for c in cities:
        if c not in AREAS: print(f'unknown city {c}'); continue
        if os.path.exists(os.path.join(OUT, f'landsat_day_{c}_main.tif')): print(f'{c}: already done, skipped'); continue
        try: do_city(cat, c)
        except Exception as e: print(f'{c}: FAILED ({e}); re-run the script to try again', flush=True)
    print('Landsat downloads finished.')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""32_free_map_composites.py - settings v13 free_maps: night composites from the AppEEARS downloads.

  modis      MYD11A1.061 night LST; valid = LST produced (QC bits 0-1 = 00 or 01) with average LST error <= 2 K (QC bits 6-7
             <= 01), settings v13 addendum 2 (config/settings_v13_addendum_MODIS_QA_2026-12-19.json); per-pixel median of
             June-August nights, main 2013-2024; prior = years 2003 to (test year - 1) (composite_sensitivity).
             Sensitivities: 'strict' (QC bits 0-1 = 00 only, the original v13 rule) and 'produced' (QC bits 0-1 = 00 or 01).
             -> data/maps/modis_night/modis_night_<City>_main.tif, _prior.tif, _count.tif, _main_strict.tif, _main_produced.tif
  ecostress  ECO_L2T_LSTE.002 night composite, definitions of config/settings_v13_addendum_G1_2026-12-19.json: per-pixel
             median of valid pixels over all night scenes (21:00-06:00 local), cities that pass G1 only.
             -> data/maps/ecostress_night/ecostress_night_<City>.tif, _count.tif (deg C; EPSG:4326, AppEEARS 70 m grid)
Run from the 'City Heat' folder:  python3 code/32_free_map_composites.py modis [City ...]   |   ... ecostress City ...
"""
import os, sys, glob, json, re, datetime as dt, warnings
import numpy as np, pandas as pd, rasterio, netCDF4
from rasterio.transform import from_origin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, 'data', 'maps', 'appeears')
CITIES = ['Amsterdam', 'Basel', 'Berlin', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'Ghent', 'NoviSad', 'Rennes', 'Turku', 'Zurich', 'Madison', 'TwinCities']


def test_year(city):
    p = os.path.join(ROOT, 'results', 'multicity_v11', f'meta_{city}.json')
    if os.path.exists(p): return json.load(open(p))['meta']['year']
    return json.load(open(os.path.join(ROOT, 'results', 'v13', 'external', f'audit_{city}.json')))['test_year']


def write(path, arr, T, dtype, nodata):
    with rasterio.open(path, 'w', driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1, dtype=dtype, crs='EPSG:4326',
                       transform=T, nodata=nodata, compress='deflate') as d:
        d.write(arr.astype(dtype), 1)


def median_stack(stack):
    out = np.full(stack.shape[1:], np.nan, dtype='float32')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for r in range(0, stack.shape[1], 64): out[r:r + 64] = np.nanmedian(stack[:, r:r + 64], axis=0)   # row blocks keep memory low
    return out


def modis(city):
    f = glob.glob(os.path.join(APP, 'modis', city, 'MYD11A1.061_1km_aid*.nc')); assert len(f) == 1, f
    d = netCDF4.Dataset(f[0]); t = d['time']; dates = netCDF4.num2date(t[:], t.units, t.calendar)
    years = np.array([x.year for x in dates]); months = np.array([x.month for x in dates])
    lst = np.ma.filled(d['LST_Night_1km'][:].astype('float64'), np.nan)          # kelvin (scale applied by netCDF4)
    qc = np.ma.filled(d['QC_Night'][:], -1).astype(int)
    lat, lon = np.asarray(d['lat'][:]), np.asarray(d['lon'][:]); d.close()
    base = np.isfinite(lst) & (qc >= 0) & np.isin(months, [6, 7, 8])[:, None, None]
    good = base & ((qc & 3) <= 1) & (((qc >> 6) & 3) <= 1)                       # addendum 2
    strict = base & ((qc & 3) == 0); produced = base & ((qc & 3) <= 1)
    lst_c = lst - 273.15; lst = np.where(good, lst_c, np.nan)
    dy, dx = abs(lat[1] - lat[0]), abs(lon[1] - lon[0]); T = from_origin(lon[0] - dx / 2, lat[0] + dy / 2, dx, dy)
    ty = test_year(city); out = os.path.join(ROOT, 'data', 'maps', 'modis_night')
    main_sel = (years >= 2013) & (years <= 2024); prior_sel = (years >= 2003) & (years < ty)
    main = median_stack(lst[main_sel]); cnt = np.isfinite(lst[main_sel]).sum(0)
    write(os.path.join(out, f'modis_night_{city}_main.tif'), main, T, 'float32', np.nan)
    write(os.path.join(out, f'modis_night_{city}_count.tif'), cnt, T, 'uint16', 0)
    sens = {}
    for lab, m in (('strict', strict), ('produced', produced)):
        a = median_stack(np.where(m, lst_c, np.nan)[main_sel]); write(os.path.join(out, f'modis_night_{city}_main_{lab}.tif'), a, T, 'float32', np.nan)
        sens[lab] = int(np.isnan(a).sum())
    prior_years = sorted(set(years[prior_sel].tolist()))
    if prior_years: write(os.path.join(out, f'modis_night_{city}_prior.tif'), median_stack(lst[prior_sel]), T, 'float32', np.nan)
    log = dict(city=city, settings='v13 free_maps.modis_night with addendum 2', pixels_without_value_sensitivities=sens, made=dt.datetime.now().isoformat(timespec='seconds'), source=os.path.basename(f[0]),
               nights_in_file=int(len(dates)), first=str(dates[0])[:10], last=str(dates[-1])[:10], grid=list(main.shape), test_year=ty,
               main_years=[2013, 2024], good_obs_per_pixel_main=dict(min=int(cnt.min()), median=float(np.median(cnt)), max=int(cnt.max())),
               pixels_without_value_main=int(np.isnan(main).sum()), prior_years=prior_years,
               main_degC=dict(p5=float(np.nanpercentile(main, 5)), p50=float(np.nanpercentile(main, 50)), p95=float(np.nanpercentile(main, 95))))
    json.dump(log, open(os.path.join(out, f'modis_night_{city}_log.json'), 'w'), indent=1)
    print(f"{city:<11} test {ty}  good nights/pixel median {log['good_obs_per_pixel_main']['median']:.0f}  main p5/p50/p95 "
          f"{log['main_degC']['p5']:.1f}/{log['main_degC']['p50']:.1f}/{log['main_degC']['p95']:.1f} C  prior {prior_years[0] if prior_years else '-'}-{prior_years[-1] if prior_years else '-'}", flush=True)


def ecostress(city):
    sys.path.insert(0, os.path.join(ROOT, 'code'))
    import importlib.util
    spec = importlib.util.spec_from_file_location('g1', os.path.join(ROOT, 'code', '31_ecostress_g1.py')); g1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g1)
    G = json.load(open(os.path.join(ROOT, 'results', 'v13', 'g1', f'g1_{city}.json')))
    if not G['passes_G1']: print(f'{city}: does not pass G1; no composite'); return
    D = pd.read_csv(os.path.join(ROOT, 'results', 'v13', 'g1', f'g1_{city}_scenes.csv')); D = D[D.night & D.has_lst]
    S = g1.scenes(city); grids = {}
    for s, z in zip(D.stamp_utc, D.zone):
        key = (pd.Timestamp(s).strftime('%Y%j%H%M%S'), z); L = S[key]
        with rasterio.open(L['LST']) as d: lst = d.read(1).astype('float64'); T = d.transform
        with rasterio.open(L['QC']) as d: qc = d.read(1)
        with rasterio.open(L['cloud']) as d: cl = d.read(1)
        ok = np.isfinite(lst) & (lst > 0) & (qc != -99999) & ((qc & 3) == 0) & (((qc >> 2) & 3) == 0) & (cl == 0)
        grids.setdefault((tuple(T)[:6], lst.shape), []).append(np.where(ok, lst - 273.15, np.nan).astype('float32'))
    (Tk, shape), arrs = max(grids.items(), key=lambda kv: len(kv[1]))      # the grid most scenes share
    from rasterio.warp import reproject, Resampling
    moved = 0
    for (tk, sh), A in grids.items():                                          # a few scenes come on a shifted grid: nearest-neighbour onto the main one
        if (tk, sh) == (Tk, shape): continue
        for a in A:
            dst = np.full(shape, np.nan, dtype='float32')
            reproject(a, dst, src_transform=rasterio.Affine(*tk), src_crs='EPSG:4326', dst_transform=rasterio.Affine(*Tk), dst_crs='EPSG:4326',
                      resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
            arrs.append(dst); moved += 1
    stack = np.stack(arrs); comp = median_stack(stack); cnt = np.isfinite(stack).sum(0)
    out = os.path.join(ROOT, 'data', 'maps', 'ecostress_night'); T = rasterio.Affine(*Tk)
    write(os.path.join(out, f'ecostress_night_{city}.tif'), comp, T, 'float32', np.nan)
    write(os.path.join(out, f'ecostress_night_{city}_count.tif'), cnt, T, 'uint16', 0)
    log = dict(city=city, settings='v13 free_maps.ecostress_night with addendum 1', made=dt.datetime.now().isoformat(timespec='seconds'),
               night_scenes_used=len(arrs), scenes_moved_from_other_grids=moved, grid=list(shape),
               valid_obs_per_pixel=dict(min=int(cnt.min()), median=float(np.median(cnt)), max=int(cnt.max())), pixels_without_value=int(np.isnan(comp).sum()),
               degC=dict(p5=float(np.nanpercentile(comp, 5)), p50=float(np.nanpercentile(comp, 50)), p95=float(np.nanpercentile(comp, 95))))
    json.dump(log, open(os.path.join(out, f'ecostress_night_{city}_log.json'), 'w'), indent=1)
    print(f"{city:<11} {len(arrs)} night scenes ({moved} moved from a shifted grid)  valid obs/pixel median {log['valid_obs_per_pixel']['median']:.0f} "
          f"(min {log['valid_obs_per_pixel']['min']})  p5/p50/p95 {log['degC']['p5']:.1f}/{log['degC']['p50']:.1f}/{log['degC']['p95']:.1f} C", flush=True)


if __name__ == '__main__':
    what, cities = sys.argv[1], sys.argv[2:]
    fn = {'modis': modis, 'ecostress': ecostress}[what]
    for c in (cities or CITIES): fn(c)

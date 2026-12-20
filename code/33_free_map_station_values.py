#!/usr/bin/env python3
"""33_free_map_station_values.py - settings v13 common.station_value_from_raster for every free map and station.

Value = mean of valid pixels whose centres lie within 250 m of the station (Turku: 500 m, coordinates with 3 decimals);
MODIS 1 km: the pixel containing the station. A station with fewer than half of its pixels valid takes the city median
of that map, read as the median of the valid station values of that city and map (all stations of the city, so the
filler does not depend on the download box); the stations so filled are counted per city and map.
Stations: every station with data and coordinates (FAIRUrbTemp: cityheat.load_city without merging, as 05_map_features;
Madison and Twin Cities: data/external/map_features_<City>.csv). Co-located stations are merged later, as before.
Maps: landsat_day (main, prior), modis_night (main, prior, strict, produced), ecostress_night (G1 cities).
Output: data/interim/free_map_values_v13.csv (Amsterdam values come from its private coordinates: keep private),
data/external/free_map_values_external.csv (Twin Cities licence ND: keep private), results/v13/maps/station_values_summary.json.

Run from the 'City Heat' folder:  python3 code/33_free_map_station_values.py
"""
import os, sys, json, glob, datetime as dt
import numpy as np, pandas as pd, rasterio
from rasterio.warp import transform as warp_transform

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code')); import cityheat as ch
M = os.path.join(ROOT, 'data', 'maps')
EUROPE = ['Amsterdam', 'Basel', 'Berlin', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'Ghent', 'NoviSad', 'Rennes', 'Turku', 'Zurich']
US = ['Madison', 'TwinCities']


def maps_for(city):
    out = {'landsat_day': f'lst_landsat/landsat_day_{city}_main.tif', 'landsat_day_prior': f'lst_landsat/landsat_day_{city}_prior.tif',
           'modis_night': f'modis_night/modis_night_{city}_main.tif', 'modis_night_prior': f'modis_night/modis_night_{city}_prior.tif',
           'modis_night_strict': f'modis_night/modis_night_{city}_main_strict.tif', 'modis_night_produced': f'modis_night/modis_night_{city}_main_produced.tif',
           'ecostress_night': f'ecostress_night/ecostress_night_{city}.tif'}
    return {k: os.path.join(M, v) for k, v in out.items() if os.path.exists(os.path.join(M, v))}


def stations(city):
    if city in US:
        F = pd.read_csv(os.path.join(ROOT, 'data', 'external', f'map_features_{city}.csv'))
        return F.station_id.values, F.lat.values.astype(float), F.lon.values.astype(float), F.coord_decimals.values
    W, inv = ch.load_city(os.path.join(ROOT, 'data', 'interim'), city, min_sep_m=None)
    return inv.index.values, inv.lat.values.astype(float), inv.lon.values.astype(float), inv.coord_decimals.values


def values(path, lat, lon, radius, single_pixel):
    with rasterio.open(path) as d:
        a = d.read(1).astype('float64'); T = d.transform; crs = d.crs
        if d.nodata is not None and not np.isnan(d.nodata): a[a == d.nodata] = np.nan
    if crs.is_geographic: x, y = np.asarray(lon), np.asarray(lat)
    else: x, y = map(np.asarray, warp_transform('EPSG:4326', crs, list(lon), list(lat)))
    h, w = a.shape; v = np.full(len(x), np.nan); share = np.zeros(len(x))
    for i, (xx, yy, la, R) in enumerate(zip(x, y, lat, radius)):
        c0, r0 = (xx - T.c) / T.a - 0.5, (yy - T.f) / T.e - 0.5               # fractional pixel-centre coordinates
        if single_pixel:
            r, c = int(np.floor(r0 + 0.5)), int(np.floor(c0 + 0.5))
            if 0 <= r < h and 0 <= c < w and np.isfinite(a[r, c]): v[i], share[i] = a[r, c], 1.0
            continue
        if crs.is_geographic: dy, dx = abs(T.e) * 111320.0, T.a * 111320.0 * np.cos(np.radians(la))
        else: dy, dx = abs(T.e), T.a
        nr, nc = int(np.ceil(R / dy)) + 1, int(np.ceil(R / dx)) + 1
        rr, cc = np.mgrid[int(np.floor(r0)) - nr:int(np.floor(r0)) + nr + 2, int(np.floor(c0)) - nc:int(np.floor(c0)) + nc + 2]
        k = (np.hypot((rr - r0) * dy, (cc - c0) * dx) <= R) & (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        if not k.any(): continue
        px = a[rr[k], cc[k]]; ok = np.isfinite(px); share[i] = ok.mean()
        if share[i] >= 0.5: v[i] = px[ok].mean()
    return v, share


def main():
    rows_eu, rows_us, summary = [], [], {}
    for city in EUROPE + US:
        ids, lat, lon, dec = stations(city)
        radius = np.where(np.asarray(dec) >= 4, 250.0, 500.0)
        D = pd.DataFrame(dict(city=city, station_id=ids, radius_m=radius)); summary[city] = {}
        for name, path in maps_for(city).items():
            v, share = values(path, lat, lon, radius, single_pixel=name.startswith('modis'))
            filled = ~np.isfinite(v); med = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
            D[name] = np.where(filled, med, v); D[name + '_filled'] = filled
            summary[city][name] = dict(stations=int(len(v)), filled_with_city_median=int(filled.sum()), city_median=med,
                                       valid_pixel_share_median=float(np.median(share)))
        (rows_us if city in US else rows_eu).append(D)
        print(city, len(D), {k: f"{s['filled_with_city_median']}/{s['stations']}" for k, s in summary[city].items()}, flush=True)
    pd.concat(rows_eu, ignore_index=True).to_csv(os.path.join(ROOT, 'data', 'interim', 'free_map_values_v13.csv'), index=False)
    pd.concat(rows_us, ignore_index=True).to_csv(os.path.join(ROOT, 'data', 'external', 'free_map_values_external.csv'), index=False)
    os.makedirs(os.path.join(ROOT, 'results', 'v13', 'maps'), exist_ok=True)
    json.dump(dict(settings='v13 common.station_value_from_raster (addenda 1 and 2)', made=dt.datetime.now().isoformat(timespec='seconds'),
                   filler='median of the valid station values of the city and map', cities=summary),
              open(os.path.join(ROOT, 'results', 'v13', 'maps', 'station_values_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

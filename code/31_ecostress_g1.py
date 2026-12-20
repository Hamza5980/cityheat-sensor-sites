#!/usr/bin/env python3
"""31_ecostress_g1.py - settings v13 gate G1, with the definitions of config/settings_v13_addendum_G1_2026-12-19.json
(written before any scene was counted).

For each city: every ECOSTRESS overpass in data/maps/appeears/ecostress/<City>/ is classed night (21:00-06:00 local)
or not; for a night scene, each test-year candidate is valid if at least half of the pixels within 250 m are valid
(LST finite, QC mandatory bits 00, QC data-quality bits 00, cloud clear); the scene is usable if at least 70% of the
candidates are valid. G1 passes with at least 10 usable night scenes. The same count with QC mandatory bits 00 or 01
is reported as a sensitivity only.
Output: results/v13/g1/g1_<City>.json and g1_<City>_scenes.csv (counts only; no coordinates).

Run from the 'City Heat' folder:  python3 code/31_ecostress_g1.py Basel Bern ...
"""
import os, re, sys, glob, json, datetime as dt
import numpy as np, pandas as pd, rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'code'))
ECO = os.path.join(ROOT, 'data', 'maps', 'appeears', 'ecostress')
OUT = os.path.join(ROOT, 'results', 'v13', 'g1')
TZ_US = {'Madison': 'America/Chicago', 'TwinCities': 'America/Chicago'}
R_M, MIN_PIX_SHARE, MIN_CAND_SHARE, MIN_SCENES = 250.0, 0.5, 0.7, 10
STAMP = re.compile(r'ECO_L2T_LSTE\.002_(LST|QC|cloud)_doy(\d{7})(\d{6})_aid\d+_(\d+[NS])\.tif$')


def candidates(city):
    """test-year candidates and coordinates (European: settings v6 summer design; US: G3 audit)"""
    if city in TZ_US:
        A = json.load(open(os.path.join(ROOT, 'results', 'v13', 'external', f'audit_{city}.json')))
        if city == 'Madison':
            S = pd.read_csv(os.path.join(ROOT, 'data/external/madison/raw/knb-lter-ntl/WSC_Station_locations.csv'), encoding='utf-8-sig').set_index('SID')
            S = S.rename(columns={'LATITUDE': 'lat', 'LONGITUDE': 'lon'})
        else:
            S = pd.read_csv(os.path.join(ROOT, 'data/external/twincities/interim/stations_TwinCities.csv')).set_index('station_id')
        S = S.loc[A['candidate_ids']]
        return S.lat.values.astype(float), S.lon.values.astype(float), TZ_US[city], A['test_year']
    import cityheat as ch
    d = ch.summer_design(os.path.join(ROOT, 'data', 'interim'), city)
    return d['inv'].lat.values.astype(float), d['inv'].lon.values.astype(float), ch.TZ[city], d['year']


def scenes(city):
    S = {}
    for f in glob.glob(os.path.join(ECO, city, '*.tif')):
        b = os.path.basename(f)
        if '__' in b: continue                                   # repeated bundle entries (identical copies)
        m = STAMP.match(b)
        if not m: continue
        layer, doy, hms, zone = m.groups()
        S.setdefault((doy + hms, zone), {})[layer] = f
    return S


def pixel_sets(T, shape, lat, lon):
    """indices of the pixels whose centres lie within R_M of each candidate (geographic grid)"""
    h, w = shape; out = []
    for la, lo in zip(lat, lon):
        dy = abs(T.e) * 111320.0; dx = T.a * 111320.0 * np.cos(np.radians(la))
        r0, c0 = (la - T.f) / T.e - 0.5, (lo - T.c) / T.a - 0.5       # fractional pixel-centre coordinates
        nr, nc = int(np.ceil(R_M / dy)) + 1, int(np.ceil(R_M / dx)) + 1
        rr, cc = np.mgrid[int(np.floor(r0)) - nr:int(np.floor(r0)) + nr + 2, int(np.floor(c0)) - nc:int(np.floor(c0)) + nc + 2]
        keep = (np.hypot((rr - r0) * dy, (cc - c0) * dx) <= R_M) & (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        out.append((rr[keep], cc[keep]))
    return out


def run(city):
    lat, lon, tz, year = candidates(city); S = scenes(city); cache = {}; rows = []
    for (stamp, zone), L in sorted(S.items()):
        t_utc = dt.datetime.strptime(stamp, '%Y%j%H%M%S'); t_loc = pd.Timestamp(t_utc).tz_localize('UTC').tz_convert(tz)
        night = (t_loc.hour >= 21) or (t_loc.hour < 6)
        row = dict(stamp_utc=t_utc.isoformat(), local=t_loc.isoformat(), year=t_utc.year, local_hour=int(t_loc.hour), zone=zone,
                   night=bool(night), has_lst='LST' in L, cand_valid_share=0.0, cand_valid_share_00or01=0.0, pixels_valid_share=0.0)
        if night and all(k in L for k in ('LST', 'QC', 'cloud')):
            with rasterio.open(L['LST']) as d: lst = d.read(1); T = d.transform
            with rasterio.open(L['QC']) as d: qc = d.read(1)
            with rasterio.open(L['cloud']) as d: cl = d.read(1)
            if qc.shape == lst.shape == cl.shape:
                base = np.isfinite(lst) & (lst > 0) & (qc != -99999) & (((qc >> 2) & 3) == 0) & (cl == 0)
                strict = base & ((qc & 3) == 0); loose = base & ((qc & 3) <= 1)
                key = (tuple(T)[:6], lst.shape)
                if key not in cache: cache[key] = pixel_sets(T, lst.shape, lat, lon)
                P = cache[key]
                def share(v): return float(np.mean([(v[r, c].mean() >= MIN_PIX_SHARE) if len(r) else False for r, c in P]))
                row.update(cand_valid_share=share(strict), cand_valid_share_00or01=share(loose), pixels_valid_share=float(strict.mean()))
        row['usable'] = row['night'] and row['cand_valid_share'] >= MIN_CAND_SHARE
        row['usable_00or01'] = row['night'] and row['cand_valid_share_00or01'] >= MIN_CAND_SHARE
        rows.append(row)
    D = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); D.to_csv(os.path.join(OUT, f'g1_{city}_scenes.csv'), index=False)
    n = D[D.night]
    out = dict(city=city, settings='v13 gate G1 with addendum 1 (config/settings_v13_addendum_G1_2026-12-19.json)', made=dt.datetime.now().isoformat(timespec='seconds'),
               test_year=year, n_candidates=int(len(lat)), scenes_all=int(len(D)), scenes_with_lst=int(D.has_lst.sum()), night_scenes=int(len(n)),
               usable_night_scenes=int(n.usable.sum()), usable_night_scenes_00or01=int(n.usable_00or01.sum()),
               usable_by_year={int(k): int(v) for k, v in n.groupby('year').usable.sum().items()},
               night_by_local_hour={int(k): int(v) for k, v in n.groupby('local_hour').size().items()},
               median_candidate_valid_share_night=float(n.cand_valid_share.median()) if len(n) else None,
               passes_G1=bool(n.usable.sum() >= MIN_SCENES))
    json.dump(out, open(os.path.join(OUT, f'g1_{city}.json'), 'w'), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    for c in sys.argv[1:]: run(c)

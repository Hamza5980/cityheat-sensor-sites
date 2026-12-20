#!/usr/bin/env python3
"""27_audit_external.py - settings v13, gate G3, for a city outside FAIRUrbTemp.

Availability only (no temperatures are analysed): applies the settings v6 co-location rule and summer design
(test 1 Jul-31 Aug, campaign window 15 May-30 Jun, night 22:00-05:00 local, candidates need at least 80% valid
night hours in both windows, test year = the year with most candidates, ties latest) and the G3 checks
(at least 20 candidates, coordinates of 3 or more decimals, licence allowing analysis and publication).
Output: results/v13/external/audit_<City>.json

Run from the 'City Heat' folder:  python3 code/27_audit_external.py Madison   (or TwinCities)
"""
import os, sys, json, datetime as dt
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CITIES = {
    'Madison': dict(hourly='data/external/madison/interim/hourly_qc_Madison.parquet',
                    stations='data/external/madison/raw/knb-lter-ntl/WSC_Station_locations.csv', id='SID', lat='LATITUDE', lon='LONGITUDE',
                    tz='America/Chicago', licence='CC BY 4.0 (EML intellectualRights of knb-lter-ntl.324.26)', licence_ok=True,
                    package='EDI knb-lter-ntl.324.26, doi:10.6073/pasta/c081cf30530984ef2a96c3202655ab9f'),
    'TwinCities': dict(hourly='data/external/twincities/interim/hourly_qc_TwinCities.parquet',
                       stations='data/external/twincities/interim/stations_TwinCities.csv', id='station_id', lat='lat', lon='lon',
                       dec_col='coord_decimals_equiv',   # provider gives degrees and decimal minutes to 0.001' (about 2 m): equivalent to 4 decimal degrees
                       tz='America/Chicago',
                       licence='CC BY-NC-ND 3.0 US (DRUM README): analysis and publication of derived results with citation; no altered data redistributed',
                       licence_ok=True,
                       package='DRUM doi:10.13020/r4pc-4x10 (Smoliak et al. 2024), Instrument.zip, HOBO Level2'),
}
NIGHT = [22, 23, 0, 1, 2, 3, 4]


def dist_m(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.hypot((lo[:, None] - lo[None, :]) * np.cos(la.mean()), la[:, None] - la[None, :]) * 6371000.0


def decimals(s):
    s = str(s).strip(); return len(s.partition('.')[2])


def main(city):
    c = CITIES[city]
    W = pd.read_parquet(os.path.join(ROOT, c['hourly']))
    S = pd.read_csv(os.path.join(ROOT, c['stations']), dtype=str, encoding='utf-8-sig').set_index(c['id'])
    missing_coords = sorted(set(W.columns) - set(S.index)); no_data = sorted(set(S.index) - set(W.columns))
    W = W[[s for s in W.columns if s in S.index]]; S = S.loc[W.columns]
    dec = S[c['dec_col']].astype(int) if c.get('dec_col') else S[[c['lat'], c['lon']]].apply(lambda col: col.map(decimals)).min(axis=1)
    lat, lon = S[c['lat']].astype(float).values, S[c['lon']].astype(float).values
    D = dist_m(lat, lon); np.fill_diagonal(D, np.inf); nvalid = W.notna().sum().values; drop = set(); pairs = []
    for i, j in zip(*np.where(np.triu(D < 30.0))):
        pairs.append(dict(a=W.columns[i], b=W.columns[j], metres=round(float(D[i, j]), 1)))
        if i in drop or j in drop: continue
        drop.add(i if nvalid[i] < nvalid[j] else j)
    keep = [s for n, s in enumerate(W.columns) if n not in drop]; W = W[keep]
    loc = W.index.tz_localize('UTC').tz_convert(c['tz'])
    nm = np.isin(loc.hour, NIGHT); nid = (loc - pd.Timedelta(hours=12)).tz_localize(None).normalize()
    years = {}
    for y in sorted(set(nid.year)):
        test = nm & (nid >= f'{y}-07-01') & (nid <= f'{y}-08-31'); camp = nm & (nid >= f'{y}-05-15') & (nid <= f'{y}-06-30')
        nt, nc = len(set(nid[test])), len(set(nid[camp]))
        if nt < 62 or nc < 47: years[int(y)] = dict(test_nights=nt, campaign_nights=nc, candidates=None); continue
        ok = (W[test].notna().mean() >= 0.8) & (W[camp].notna().mean() >= 0.8)
        years[int(y)] = dict(test_nights=nt, campaign_nights=nc, candidates=int(ok.sum()))
    valid = {y: v['candidates'] for y, v in years.items() if v['candidates'] is not None}
    best = max(valid, key=lambda y: (valid[y], y)) if valid else None
    cand = []
    if best is not None:
        test = nm & (nid >= f'{best}-07-01') & (nid <= f'{best}-08-31'); camp = nm & (nid >= f'{best}-05-15') & (nid <= f'{best}-06-30')
        cand = list(W.columns[((W[test].notna().mean() >= 0.8) & (W[camp].notna().mean() >= 0.8)).values])
        prior_years = sorted(y for y in valid if y < best)
    n_best = valid.get(best, 0)
    min_dec = int(dec.loc[cand].min()) if cand else None
    g3 = dict(at_least_20_candidates=bool(n_best >= 20), coordinates_3_decimals=bool(min_dec is not None and min_dec >= 3), licence=bool(c['licence_ok']))
    out = dict(city=city, settings='v13 gate G3 and settings v6 summer design (availability only, no temperatures analysed)',
               made=dt.datetime.now().isoformat(timespec='seconds'), package=c['package'], licence=c['licence'],
               stations_with_data=int(len(nvalid)), stations_without_coordinates=missing_coords, coordinates_without_data=no_data,
               colocated_pairs_under_30m=pairs, dropped_colocated=int(len(drop)), years=years, test_year=best, n_candidates=n_best,
               candidate_ids=cand, prior_summer_years_with_design=prior_years if best is not None else [],
               candidate_coordinate_decimals_min=min_dec, gate_G3=g3, passes_G3=bool(all(g3.values())))
    os.makedirs(os.path.join(ROOT, 'results', 'v13', 'external'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'results', 'v13', 'external', f'audit_{city}.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'candidate_ids'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'Madison')

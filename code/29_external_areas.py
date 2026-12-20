#!/usr/bin/env python3
"""29_external_areas.py - settings v13 external test: download areas for Madison and the Twin Cities.

Same rule as the FAIRUrbTemp areas in config/download_areas_v13.json: extent of all stations with data + 3 km, rounded
outward to 0.01 degree; centre = mean station coordinate, rounded to 0.001 degree; area = dlon*111.32*cos(centre lat)
x dlat*111.32 km2. Station lists: Madison, the provider's WSC_Station_locations.csv (CC BY 4.0); Twin Cities,
data/external/twincities/interim/stations_TwinCities.csv (from the provider's Sensor_Info.xlsx). Only the box is stored.
Adds the two cities to config/download_areas_v13.json (existing entries unchanged).

Run from the 'City Heat' folder:  python3 code/29_external_areas.py
"""
import os, json, math
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = {'Madison': ('data/external/madison/raw/knb-lter-ntl/WSC_Station_locations.csv', 'LATITUDE', 'LONGITUDE',
                   'data/external/madison/interim/hourly_qc_Madison.parquet', 'SID'),
       'TwinCities': ('data/external/twincities/interim/stations_TwinCities.csv', 'lat', 'lon',
                      'data/external/twincities/interim/hourly_qc_TwinCities.parquet', 'station_id')}


def box(lat, lon):
    clat = lat.mean(); dlat = 3 / 111.32; dlon = 3 / (111.32 * math.cos(math.radians(clat)))
    a = dict(west=math.floor((lon.min() - dlon) * 100) / 100, south=math.floor((lat.min() - dlat) * 100) / 100,
             east=math.ceil((lon.max() + dlon) * 100) / 100, north=math.ceil((lat.max() + dlat) * 100) / 100,
             centre_lat=round(clat, 3), centre_lon=round(lon.mean(), 3), n_stations=int(len(lat)))
    a['area_km2'] = round((a['east'] - a['west']) * 111.32 * math.cos(math.radians(a['centre_lat'])) * (a['north'] - a['south']) * 111.32, 1)
    return a


p = os.path.join(ROOT, 'config', 'download_areas_v13.json'); A = json.load(open(p))
for city, (f, la, lo, hourly, idc) in SRC.items():
    S = pd.read_csv(os.path.join(ROOT, f), encoding='utf-8-sig'); cols = pd.read_parquet(os.path.join(ROOT, hourly)).columns
    S = S[S[idc].isin(cols)]
    A['areas'][city] = box(S[la].astype(float), S[lo].astype(float)); print(city, A['areas'][city])
A['external_note'] = ('Madison and TwinCities added 2026-12-18 by code/29_external_areas.py with the same rule, from the providers\' '
                      'station coordinates of all stations with data (Madison 151, Twin Cities 194).')
json.dump(A, open(p, 'w'), indent=1)

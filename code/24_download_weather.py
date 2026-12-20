#!/usr/bin/env python3
"""24_download_weather.py - settings v13, explanation.weather (C3).

Hourly ERA5 wind speed at 10 m and total cloud cover at each city's centre, 15 May to 31 August of the city's test
year, from the Open-Meteo historical archive (no account). Times in UTC; the night window is applied later.
Centres come from config/download_areas_v13.json (mean of public station coordinates).
Output: data/weather/era5_<City>_<year>.csv and _download_log.json.

Run from the 'City Heat' folder:  python3 code/24_download_weather.py
"""
import os, json, time, datetime as dt
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'weather')
AREAS = json.load(open(os.path.join(ROOT, 'config', 'download_areas_v13.json')))['areas']
URL = 'https://archive-api.open-meteo.com/v1/archive'


def test_year(city):
    p = os.path.join(ROOT, 'results', 'multicity_v11', f'meta_{city}.json')
    if os.path.exists(p): return json.load(open(p))['meta']['year']
    q = os.path.join(ROOT, 'results', 'v13', 'external', f'audit_{city}.json')       # external test cities (gate G3 audit)
    return json.load(open(q))['test_year'] if os.path.exists(q) else None


def main():
    os.makedirs(OUT, exist_ok=True); log = []
    for city, a in AREAS.items():
        y = test_year(city)
        if y is None: print(f'{city}: no test year on record, skipped'); continue
        path = os.path.join(OUT, f'era5_{city}_{y}.csv')
        if os.path.exists(path): print(f'{city}: already here'); continue
        q = dict(latitude=a['centre_lat'], longitude=a['centre_lon'], start_date=f'{y}-05-15', end_date=f'{y}-08-31',
                 hourly='wind_speed_10m,cloud_cover', wind_speed_unit='ms', timezone='GMT', models='era5')
        r = requests.get(URL, params=q, timeout=120)
        if r.status_code != 200:          # if the model name is refused, take the archive's default reanalysis and say so
            q.pop('models'); r = requests.get(URL, params=q, timeout=120)
        r.raise_for_status(); h = r.json()['hourly']
        with open(path, 'w') as o:
            o.write('time_utc,wind_speed_10m_ms,cloud_cover_pct\n')
            for t, wsp, cc in zip(h['time'], h['wind_speed_10m'], h['cloud_cover']):
                o.write(f'{t},{"" if wsp is None else wsp},{"" if cc is None else cc}\n')
        log.append(dict(city=city, year=y, file=os.path.basename(path), hours=len(h['time']), request=r.url))
        print(f'{city} {y}: {len(h["time"])} hours (model: {q.get("models", "archive default")})'); time.sleep(1)
    json.dump(dict(source=URL, when=dt.datetime.now().isoformat(timespec='seconds'), files=log),
              open(os.path.join(OUT, '_download_log.json'), 'w'), indent=1)
    print('Weather download finished.')


if __name__ == '__main__':
    main()

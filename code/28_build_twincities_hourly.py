#!/usr/bin/env python3
"""28_build_twincities_hourly.py - settings v13, external_test.data_rules (Twin Cities).

Source: Smoliak et al. (2024), Temperature Observations of the Twin Cities Canopy-Layer Urban Heat Island, DRUM,
doi:10.13020/r4pc-4x10 (licence CC BY-NC-ND 3.0 US). Input: data/external/twincities/raw/HOBO/ (Instrument.zip as unpacked).
The provider's quality-controlled values are Level2 (Level1 with outliers set to NaN; same timestamps).

Steps (nothing else is screened; settings v13 freezes the rules):
  1. Level2 clock = UTC-6. Checked on all 1,518 Level0 files: in 1,514 the Level1 value equals the Level0 second
     temperature column exactly when Level1 time = Level0 UTC time - 6 h. The four exceptions (UMN-088B2 Nov 2011,
     UMN-101A2 Feb-Mar 2013, UMN-199A3 Sep 2013, UMN-006A1 2014 not in Level1) lie outside every 15 May-31 Aug window;
     their periods are set to missing. UTC = Level2 time + 6 h.
  2. A value is used only inside the sensor's deployment period in the provider's metadata (Sensor_Info.xlsx), because
     outside it the sensor has no known location: from the install time (a date without a time: from the next local
     midnight) to the removal time (a date without a time: to the local midnight that starts the removal day). The
     provider's notes are applied: UMN-062A2 excluded ('Poorly sited; should not be included in dataset'), UMN-040A2
     first 24 h dropped, UMN-067A2 data from 1 Apr 2012 only. Sensors without metadata have no coordinates and are left out.
  3. Duplicate timestamps of one sensor are averaged.
  4. Hourly value = mean of the valid values in the UTC hour (label = hour start), valid if at least 50% of the expected
     samples are present (settings v6 hourly_rule). Expected samples per hour = 3600 s / the sensor's logging interval,
     taken as the most common spacing of its timestamps on that local day (60, 300 or 900 s in this network).
Output: data/external/twincities/interim/hourly_qc_TwinCities.parquet, stations_TwinCities.csv, build_TwinCities.json.
These derived files stay in the project folder; the licence does not allow altered data to be redistributed.

Run from the 'City Heat' folder:  python3 code/28_build_twincities_hourly.py
"""
import os, re, glob, json, datetime as dt
import numpy as np, pandas as pd, netCDF4, openpyxl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'external', 'twincities', 'raw', 'HOBO')
OUT = os.path.join(ROOT, 'data', 'external', 'twincities', 'interim')
TZ = 'America/Chicago'
CLOCK_TO_UTC = pd.Timedelta(hours=6)
BAD_CLOCK = {  # Level1/Level2 periods whose Level0 file does not follow the UTC-6 rule (Level2 clock, inclusive)
    'UMN-088B2': [('2011-10-31 23:00', '2011-11-18 00:00')],
    'UMN-101A2': [('2013-02-08 23:00', '2013-03-28 18:30')],
    'UMN-199A3': [('2013-09-10 23:00', '2013-09-19 20:30')],
}
EXCLUDE = {'UMN-062A2': 'provider note: Poorly sited; should not be included in dataset'}


def dms_minute_decimals(s):
    m = re.findall(r"(\d+)\.(\d+)", str(s)); return len(m[-1][1]) if m else 0      # minutes part; closing quote is missing in a few rows


def metadata():
    wb = openpyxl.load_workbook(os.path.join(RAW, 'Metadata', 'Sensor_Info.xlsx'), read_only=True, data_only=True)
    rows = list(wb['Data'].iter_rows(values_only=True)); M = pd.DataFrame([r for r in rows[1:] if r[3]], columns=rows[0])
    M['Sensor ID'] = M['Sensor ID'].astype(str).str.strip()
    M = M.set_index('Sensor ID')
    return M


def local_to_utc(ts, next_midnight):
    ts = pd.Timestamp(ts)
    if ts.hour == 0 and ts.minute == 0 and next_midnight: ts = ts + pd.Timedelta(days=1)
    return ts.tz_localize(TZ, ambiguous=True, nonexistent='shift_forward').tz_convert('UTC').tz_localize(None)


def read_level2(sid):
    d = netCDF4.Dataset(os.path.join(RAW, 'Level2', f'{sid}.nc')); t = d.variables['time']
    assert t.units == 'seconds since 2011-01-01 00:00:00', t.units
    clock = pd.to_datetime(np.asarray(t[:], dtype='int64'), unit='s', origin='2011-01-01')
    T = np.ma.filled(d.variables['T'][:].astype('float64'), np.nan); d.close()
    return pd.DataFrame({'clock': clock, 'T': T})


def interval_per_day(clock):
    s = pd.Series(clock).sort_values().drop_duplicates()
    gap = s.diff().dt.total_seconds().round(-1)                       # 299/301/901 s -> 300/900
    day = (s + CLOCK_TO_UTC).dt.tz_localize('UTC').dt.tz_convert(TZ).dt.date
    g = pd.DataFrame({'day': day.values, 'gap': gap.values}).dropna()
    g = g[g.gap.isin([60, 300, 900])]
    mode = g.groupby('day').gap.agg(lambda x: x.mode().iloc[0])
    overall = g.gap.mode().iloc[0] if len(g) else 900
    return mode, overall


def build():
    M = metadata(); log = dict(sensors=[], left_out={})
    files = sorted(os.path.basename(f)[:-3] for f in glob.glob(os.path.join(RAW, 'Level2', 'UMN-*.nc')))
    cols = {}
    for sid in files:
        if sid not in M.index: log['left_out'][sid] = 'no metadata (no coordinates)'; continue
        if sid in EXCLUDE: log['left_out'][sid] = EXCLUDE[sid]; continue
        D = read_level2(sid); n0 = int(D['T'].notna().sum())
        for a, b in BAD_CLOCK.get(sid, []):
            D.loc[(D.clock >= a) & (D.clock <= b), 'T'] = np.nan
        n_badclock = n0 - int(D['T'].notna().sum())
        D['utc'] = D.clock + CLOCK_TO_UTC
        r = M.loc[sid]; start = local_to_utc(r['Install Date'], True)
        end = local_to_utc(r['Removal Date'], False) if pd.notna(r['Removal Date']) else None
        if sid == 'UMN-040A2': start = start + pd.Timedelta(hours=24)
        if sid == 'UMN-067A2': start = max(start, local_to_utc('2012-04-01 00:00', False))
        inside = (D.utc >= start) & ((D.utc < end) if end is not None else True)
        n_outside = int((D['T'].notna() & ~inside).sum()); D.loc[~inside, 'T'] = np.nan
        mode, overall = interval_per_day(D.clock)
        D['hour'] = D.utc.dt.floor('h')
        D['day'] = D.utc.dt.tz_localize('UTC').dt.tz_convert(TZ).dt.date
        V = D.dropna(subset=['T']).groupby('utc', as_index=False).agg(T=('T', 'mean'), hour=('hour', 'first'), day=('day', 'first'))
        g = V.groupby('hour').agg(mean=('T', 'mean'), n=('T', 'size'), day=('day', 'first'))
        exp = 3600.0 / g.day.map(mode).fillna(overall).astype(float)
        keep = g.n >= 0.5 * exp
        cols[sid] = g.loc[keep, 'mean'].astype('float32')
        log['sensors'].append(dict(id=sid, level2_values=n0, set_missing_bad_clock=n_badclock, outside_deployment=n_outside,
                                   valid_hours=int(keep.sum()), hours_failing_50pct=int((~keep).sum()),
                                   interval_s=sorted(set(int(x) for x in mode.unique())) or [int(overall)],
                                   install=str(r['Install Date']), removal=str(r['Removal Date'])))
    W = pd.DataFrame(cols).sort_index(); W.index.name = 'time_utc'
    os.makedirs(OUT, exist_ok=True); W.to_parquet(os.path.join(OUT, 'hourly_qc_TwinCities.parquet'))
    S = M.loc[W.columns]
    st = pd.DataFrame({'station_id': W.columns,
                       'lat': S['Latitude (DD)'].astype(float).round(6).values, 'lon': S['Longitude (DD)'].astype(float).round(6).values,
                       'dms_minute_decimals': [min(dms_minute_decimals(a), dms_minute_decimals(b)) for a, b in zip(S['Latitude (DMS)'], S['Longitude (DMS)'])],
                       'height_cm': S['Sensor Height (cm)'].values, 'municipality': S['City'].values, 'lcz_provider': S['Local Climate Zone'].values,
                       'install': S['Install Date'].astype(str).values, 'removal': S['Removal Date'].astype(str).values})
    st['coord_decimals_equiv'] = st.dms_minute_decimals + 1      # 0.001 arc-minute = 0.0000167 degree, i.e. finer than 4 decimals
    st.to_csv(os.path.join(OUT, 'stations_TwinCities.csv'), index=False)
    info = dict(made=dt.datetime.now().isoformat(timespec='seconds'), source='DRUM doi:10.13020/r4pc-4x10, Instrument.zip, HOBO/Level2',
                licence='CC BY-NC-ND 3.0 US', clock='Level2 time = UTC - 6 h (checked on 1,514 of 1,518 Level0 files; exceptions masked)',
                stations=int(W.shape[1]), hours=int(W.shape[0]), first_utc=str(W.index.min()), last_utc=str(W.index.max()),
                values_outside_deployment_removed=int(sum(s['outside_deployment'] for s in log['sensors'])),
                values_set_missing_bad_clock=int(sum(s['set_missing_bad_clock'] for s in log['sensors'])),
                values_outside_minus40_50=int(((W < -40) | (W > 50)).sum().sum()), **log)
    json.dump(info, open(os.path.join(OUT, 'build_TwinCities.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'sensors'}, indent=1))


if __name__ == '__main__':
    build()

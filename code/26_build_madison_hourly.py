#!/usr/bin/env python3
"""26_build_madison_hourly.py - settings v13, external_test.data_rules (Madison).

Builds hourly air temperature (time_utc x station) from the provider's 15-minute files in
data/external/madison/raw/knb-lter-ntl/ (EDI knb-lter-ntl.324.26), unchanged except:
  - times are 'USA Chicago, Central Standard Time' per the package metadata (fixed UTC-6), converted to UTC;
  - duplicate readings of one station at one time are averaged;
  - hourly value = mean of the readings in the UTC hour (label = hour start), valid if at least 2 of the 4 expected
    15-minute readings are present (50%, settings v6 hourly_rule).
No other screening (settings v13 freezes the rules); values outside -40 to 50 C are counted and reported only.
Output: data/external/madison/interim/hourly_<year>.parquet and build_<year>.json; with 'combine', hourly_qc_Madison.parquet.

Run from the 'City Heat' folder:  python3 code/26_build_madison_hourly.py 2012 2013 ...   then   ... combine
"""
import os, sys, re, json, glob, datetime as dt
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'external', 'madison', 'raw', 'knb-lter-ntl')
OUT = os.path.join(ROOT, 'data', 'external', 'madison', 'interim')


def temp_file(year):
    hits = [f for f in glob.glob(os.path.join(RAW, '*.csv')) if re.search(r'Temp', os.path.basename(f)) and str(year) in os.path.basename(f)]
    if len(hits) != 1: sys.exit(f'{year}: expected one temperature file, found {hits}')
    return hits[0]


def build(year):
    f = temp_file(year)
    d = pd.read_csv(f, dtype={'sample_date': str, 'sample_time': str, 'SID': str}, na_values=['NA', ''], usecols=['sample_date', 'sample_time', 'SID', 'VALUE'])
    n_rows = len(d); d = d.dropna(subset=['sample_date', 'sample_time', 'SID'])
    t = d.sample_time.str.strip().str.replace('"', '', regex=False).str.zfill(4)
    ts = pd.to_datetime(d.sample_date.str.strip() + ' ' + t.str[:2] + ':' + t.str[2:], format='%Y-%m-%d %H:%M', errors='coerce')
    bad_time = int(ts.isna().sum())
    d = d.assign(utc=ts + pd.Timedelta(hours=6)).dropna(subset=['utc'])
    v = pd.to_numeric(d.VALUE, errors='coerce'); d = d.assign(VALUE=v)
    out_of_range = int(((v < -40) | (v > 50)).sum())
    d = d.dropna(subset=['VALUE'])
    d = d.groupby(['SID', 'utc'], as_index=False).VALUE.mean()          # duplicates of one station at one time
    d['hour'] = d.utc.dt.floor('h')
    g = d.groupby(['hour', 'SID']).VALUE.agg(['mean', 'count']).reset_index()
    g = g[g['count'] >= 2]
    W = g.pivot(index='hour', columns='SID', values='mean').sort_index().astype('float32')
    W.index.name = 'time_utc'
    os.makedirs(OUT, exist_ok=True)
    W.to_parquet(os.path.join(OUT, f'hourly_{year}.parquet'))
    info = dict(year=year, file=os.path.basename(f), rows=n_rows, unparsed_times=bad_time, values_outside_minus40_50=out_of_range,
                stations=int(W.shape[1]), hours=int(W.shape[0]), first_utc=str(W.index.min()), last_utc=str(W.index.max()),
                time_convention='Central Standard Time (UTC-6) per EML, converted to UTC', made=dt.datetime.now().isoformat(timespec='seconds'))
    json.dump(info, open(os.path.join(OUT, f'build_{year}.json'), 'w'), indent=1)
    print(info, flush=True)


def combine():
    parts = sorted(glob.glob(os.path.join(OUT, 'hourly_2*.parquet')))
    W = pd.concat([pd.read_parquet(p) for p in parts]).sort_index()
    W = W[~W.index.duplicated(keep='first')]
    W.to_parquet(os.path.join(OUT, 'hourly_qc_Madison.parquet'))
    print(f'combined {len(parts)} years: {W.shape[0]} hours x {W.shape[1]} stations, {W.index.min()} to {W.index.max()}')


if __name__ == '__main__':
    args = sys.argv[1:]
    if args == ['combine']: combine()
    else:
        for y in args: build(int(y))

"""01_build_hourly.py  -  FAIRUrbTemp: build QC-filtered hourly series per city.

Why: the Hourly/ files shipped with the dataset average ALL sub-hourly values,
including values flagged by quality control, and carry no flags. The proposal
requires flagged values to be dropped, so hourly means are rebuilt here from QC/.

Rules (fixed):
  * a value is flagged if its row Meta contains 'qc='
  * hour label = start of hour, UTC (matches the shipped Hourly files)
  * an hour is valid if >= 50% of the expected sub-hourly samples are present and unflagged
Reads the zips in place (no extraction). Usage:
  python3 01_build_hourly.py <raw_dir> <out_dir> [city ...]
"""
import sys, zipfile, glob, io, os, re, json
import numpy as np, pandas as pd

MIN_FRAC = 0.5
raw_dir, out_dir = sys.argv[1], sys.argv[2]
only = set(sys.argv[3:])
CITY = {'Freibourg': 'Freiburg'}

def read_sef(b):
    head = b[:4000].decode('utf-8', 'replace').splitlines()[:12]
    h = {l.split('\t')[0]: (l.split('\t')[1].strip() if '\t' in l else '') for l in head}
    d = pd.read_csv(io.BytesIO(b), sep='\t', skiprows=12, na_values=['NA'], skipinitialspace=True,
                    dtype={'Meta': str}, usecols=['Year', 'Month', 'Day', 'Hour', 'Minute', 'Value', 'Meta'],
                    encoding='utf-8', encoding_errors='replace')
    d = d.dropna(subset=['Year', 'Month', 'Day', 'Hour'])
    d['Minute'] = d['Minute'].fillna(0)
    t = pd.to_datetime(dict(year=d.Year, month=d.Month, day=d.Day, hour=d.Hour, minute=d.Minute), errors='coerce')
    d = d.assign(t=t).dropna(subset=['t'])
    return h, d

for z in sorted(glob.glob(os.path.join(raw_dir, 'QualityControl*_SEF_output.zip'))):
    city = re.search(r'QualityControl\d+_(\w+?)_SEF', os.path.basename(z)).group(1)
    city = CITY.get(city, city)
    if only and city not in only: continue
    zf = zipfile.ZipFile(z)
    files = lambda sub: sorted(i.filename for i in zf.infolist()
                               if not i.is_dir() and f'/{sub.lower()}/' in i.filename.lower() and i.filename.endswith('.tsv'))
    qc, raw = files('QC'), files('RAW')
    key = lambda n: os.path.basename(n).split('_AirTemp')[0].replace('.tsv', '')
    series, series_all, inv = {}, {}, []
    for n in qc:
        h, d = read_sef(zf.read(n))
        sid = h.get('ID') or key(n)
        if sid in series: sid = sid + '__' + key(n)
        dt = d.t.sort_values().diff().dt.total_seconds().div(60)
        step = float(dt[dt > 0].mode().iloc[0]) if (dt > 0).any() else np.nan
        exp = max(1, int(round(60 / step))) if step and step <= 60 else 1
        meta = d.Meta.fillna('')
        flagged = meta.str.contains('qc=', regex=False)
        ftypes = meta[flagged & d.Value.notna()].str.extract(r'qc=\s*([^|]*)')[0].str.strip().value_counts().to_dict()
        hr = d.t.dt.floor('h')
        ok = d.Value.notna() & ~flagged
        g = d.Value.where(ok).groupby(hr).agg(['mean', 'count'])
        s = g['mean'].where(g['count'] >= np.ceil(MIN_FRAC * exp))
        ga = d.Value.groupby(hr).agg(['mean', 'count'])
        sa = ga['mean'].where(ga['count'] >= np.ceil(MIN_FRAC * exp))
        series[sid], series_all[sid] = s.astype('float32'), sa.astype('float32')
        nv = int(d.Value.notna().sum())
        inv.append(dict(city=city, station_id=sid, file_key=key(n), name=h.get('Name'), lat=h.get('Lat'), lon=h.get('Lon'),
                        alt=h.get('Alt'), source=h.get('Source'), step_min=step, n_rows=len(d), n_values=nv,
                        n_flagged=int((flagged & d.Value.notna()).sum()),
                        pct_flagged=round(100 * float((flagged & d.Value.notna()).sum()) / nv, 3) if nv else np.nan,
                        first=str(d.t[d.Value.notna()].min()), last=str(d.t[d.Value.notna()].max()),
                        valid_hours_qc=int(s.notna().sum()), valid_hours_unfiltered=int(sa.notna().sum()),
                        flag_types=json.dumps(ftypes)))
    W = pd.DataFrame(series).sort_index(); W.index.name = 'time_utc'
    W = W.reindex(pd.date_range(W.index.min(), W.index.max(), freq='h', name='time_utc'))
    W.to_parquet(os.path.join(out_dir, f'hourly_qc_{city}.parquet'))
    WA = pd.DataFrame(series_all).reindex(W.index)
    WA.to_parquet(os.path.join(out_dir, f'hourly_unfiltered_{city}.parquet'))
    inv = pd.DataFrame(inv)
    inv.to_csv(os.path.join(out_dir, f'stations_{city}.csv'), index=False)
    missing = sorted(set(map(key, raw)) - set(map(key, qc)))
    with open(os.path.join(out_dir, f'build_log_{city}.json'), 'w') as f:
        json.dump(dict(city=city, n_qc_files=len(qc), n_raw_files=len(raw), raw_without_qc=missing,
                       n_hourly_shipped=len(files('Hourly'))), f, indent=1)
    print(city, 'stations', W.shape[1], 'hours', W.shape[0], 'raw_without_qc', missing, flush=True)
print('DONE', flush=True)

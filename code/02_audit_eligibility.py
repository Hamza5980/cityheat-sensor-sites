"""02_audit_eligibility.py - audit table and eligibility per city (proposal rule:
>= 20 stations with >= 80% valid hourly night-time values over a shared window of >= 60 days).
Night = 22:00-05:00 local time (hour-start labels 22,23,0,1,2,3,4). Flagged values already dropped.
Usage: python3 02_audit_eligibility.py <interim_dir> <results_dir>
"""
import sys, glob, os, json
import numpy as np, pandas as pd
interim, res = sys.argv[1], sys.argv[2]
TZ = dict(Zurich='Europe/Zurich', Basel='Europe/Zurich', Bern='Europe/Zurich', Biel='Europe/Zurich', Turku='Europe/Helsinki',
          Freiburg='Europe/Berlin', Berlin='Europe/Berlin', NoviSad='Europe/Belgrade', Amsterdam='Europe/Amsterdam',
          Birmingham='Europe/London', Rennes='Europe/Paris', Ghent='Europe/Brussels')
NIGHT = [22, 23, 0, 1, 2, 3, 4]; MINST, FRAC, WIN = 20, 0.80, 60
rows, excl = [], []
for f in sorted(glob.glob(os.path.join(interim, 'hourly_qc_*.parquet'))):
    city = os.path.basename(f)[10:-8]
    W = pd.read_parquet(f); inv = pd.read_csv(os.path.join(interim, f'stations_{city}.csv'))
    log = json.load(open(os.path.join(interim, f'build_log_{city}.json')))
    loc = W.index.tz_localize('UTC').tz_convert(TZ[city])
    N = W[np.isin(loc.hour, NIGHT)]
    nl = loc[np.isin(loc.hour, NIGHT)]
    night_date = (nl - pd.Timedelta(hours=12)).tz_localize(None).normalize()   # night belongs to the evening's date
    cnt = N.notna().groupby(night_date).sum()                                   # valid night hours per night x station
    days = pd.date_range(cnt.index.min(), cnt.index.max(), freq='D'); cnt = cnt.reindex(days, fill_value=0)
    roll = cnt.rolling(WIN).sum() / (WIN * len(NIGHT))                          # share valid in each 60-night window
    npass = (roll >= FRAC).sum(axis=1)
    best_end = npass.idxmax(); best_n = int(npass.max())
    # longest run of consecutive 60-night windows that each keep >= MINST passing stations (same-station set not enforced)
    # strict shared window: longest window in which >= MINST stations EACH have >= 80% valid night hours
    c = cnt.cumsum().values; c = np.vstack([np.zeros((1, c.shape[1])), c]); n = len(days)
    best_len, best_span, best_k = 0, None, 0
    for L in sorted(set(list(range(WIN, n + 1, 15)) + [n]), reverse=True):
        share = (c[L:] - c[:-L]) / (L * len(NIGHT)); k = (share >= FRAC).sum(axis=1)
        if k.max() >= MINST:
            i = int(k.argmax()); best_len, best_span, best_k = L, (days[i], days[i + L - 1]), int(k.max()); break
    jja = {}
    for y in sorted(set(days.year)):
        m = (days >= f'{y}-06-01') & (days <= f'{y}-08-31')
        if m.sum() >= 92: jja[y] = int(((cnt[m].sum() / (92 * len(NIGHT))) >= FRAC).sum())
    full = int(((cnt.sum() / (n * len(NIGHT))) >= FRAC).sum())
    passes = best_n >= MINST
    rows.append(dict(city=city, stations_qc_files=W.shape[1], raw_files=log['n_raw_files'],
                     first=str(W.index.min().date()), last=str(W.index.max().date()),
                     interval_min=inv.step_min.mode().iloc[0],
                     pct_values_flagged=round(100 * inv.n_flagged.sum() / inv.n_values.sum(), 2),
                     max_station_pct_flagged=inv.pct_flagged.max(),
                     pct_night_hours_valid=round(100 * N.notna().values.mean(), 1),
                     best60_n_stations=best_n, best60_window=f'{(best_end - pd.Timedelta(days=WIN - 1)).date()} to {best_end.date()}',
                     longest_shared_window_days=best_len, longest_window_n_stations=best_k,
                     longest_window=f'{best_span[0].date()} to {best_span[1].date()}' if best_span else '',
                     stations_80pct_full_record=full, jja_stations_by_year=json.dumps(jja),
                     eligible_test_city=passes))
    # station-level exclusions in the best 60-night window
    r = roll.loc[best_end]
    for s in r.index[r < FRAC]:
        excl.append(dict(city=city, station_id=s, reason=f'{100*r[s]:.0f}% valid night hours in best 60-night window (<80%)'))
    for s in log['raw_without_qc']:
        excl.append(dict(city=city, station_id=s, reason='RAW file has no matching QC file name (check)'))
A = pd.DataFrame(rows).sort_values('stations_qc_files', ascending=False)
A.to_csv(os.path.join(res, 'audit_table.csv'), index=False)
pd.DataFrame(excl).to_csv(os.path.join(res, 'excluded_stations.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 60)
print(A.iloc[:, :9].to_string(index=False)); print(A.iloc[:, [0] + list(range(9, A.shape[1]))].to_string(index=False))

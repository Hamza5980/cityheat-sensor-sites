#!/usr/bin/env python3
"""68_addendum10.py - settings v13 addendum 10 (config/settings_v13_addendum10_2026-12-31.json), written before any run.
E1  climate-zone strata (cityheat.rule_lcz_strata, unchanged): Z1 vs random (plain IDW), Z2 vs the free-map design
    (map-based, same source), Z3 vs the 7-night campaign design; day-block bootstrap intervals as 45_bootstrap_primary.py
E2  calibrated full-network benchmark: all other candidates by IDW plus 7-night campaign offsets; sensors needed
    against it for the C5 curves (unchanged)
E3  P1-P4 recounted without Zurich and Turku from results/v13/stats/bootstrap_all.csv
E4  physical diagnostics: Zurich sensor types (co-located pairs, pattern by type, free-map agreement within type);
    ERA5 night weather of the campaign window and test period against static share and offset gain (11 cities)
Output: results/v13/addendum10/
Run from the 'City Heat' folder:
  python3 code/68_addendum10.py E1 <City>  |  E2 <City>  |  E3  |  E4  |  summary
"""
import os, sys, json, glob, time, warnings
import numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon, spearmanr, mannwhitneyu
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

OUT = os.path.join(L.ROOT, 'results', 'v13', 'addendum10'); os.makedirs(OUT, exist_ok=True)
ST = os.path.join(L.ROOT, 'results', 'v13', 'stats'); B = 1000
CITIES = L.EU_TEST + ['Madison', 'TwinCities']; TOL = (0.1, 0.2, 0.3)


def choice_for(city):
    if city in L.US_CITIES: return {2: 'landsat_day', 4: 'fused', 8: 'fused', 16: 'fused'}
    C = pd.read_csv(os.path.join(ST, 'P1_choices.csv')); return {int(r.k): r.chosen for _, r in C[C.city == city].iterrows()}


def city_stats(rows_df, contrast, k, cities):
    """counts, sign test and Wilcoxon over cities, as 37_stats_designs.py / 52_nested_selection.py"""
    j = rows_df[(rows_df.contrast == contrast) & (rows_df.k == k) & rows_df.city.isin(cities)]
    if j.empty: return None
    dl = j['diff'].values; nz = dl[dl != 0]; better = int((nz < 0).sum())
    try: pw = float(wilcoxon(dl).pvalue)
    except Exception: pw = np.nan
    return dict(contrast=contrast, k=k, n_cities=len(j), n_better=better, n_worse=int((nz > 0).sum()), mean_a=float(j.design.mean()), mean_b=float(j.comparator.mean()),
                mean_diff_K=float(dl.mean()), median_ratio=float((j.design / j.comparator).median()),
                p_sign=float(binomtest(better, len(nz), 0.5).pvalue) if len(nz) else np.nan, p_wilcoxon=pw, cities=';'.join(j.city))


def run_E1(city):
    T0 = time.time(); d = L.design(city); X, Xt, w, N, nid_t = d['X'], d['Xt'], d['w'], d['N'], d['nid_t']
    KT = [k for k in [2, 4, 8, 16] if k in d['KS']]
    nights, g = np.unique(nid_t, return_inverse=True); nn = len(nights)
    rng = np.random.default_rng(ch.SEED); IDX = [rng.integers(0, nn, nn) for _ in range(B)]
    def agg(R):
        M = ~np.isnan(R); S = np.zeros((nn, R.shape[1])); C = np.zeros((nn, R.shape[1]))
        np.add.at(S, g, np.where(M, R ** 2, 0)); np.add.at(C, g, M.astype(float)); return S, C
    def boot_scores(parts):
        out = np.zeros(B)
        for S, C in parts:
            for b, i in enumerate(IDX):
                s, c = S[i].sum(0), C[i].sum(0); out[b] += np.nanmean(np.sqrt(np.where(c > 0, s / np.maximum(c, 1), np.nan)))
        return out / len(parts)
    def point(parts): return float(np.mean([np.nanmean(np.sqrt(np.where(C.sum(0) > 0, S.sum(0) / np.maximum(C.sum(0), 1), np.nan))) for S, C in parts]))
    P0 = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'patterns', f'patterns_{city}.csv'), index_col=0)
    assert list(P0.index) == list(d['W'].columns), 'pattern table not aligned with candidates'
    choice = choice_for(city)
    masks7 = ch.campaign_masks(d, 7); Xc7 = [X[m] for m in masks7]; camp_S = [ch.greedy(Xc, w, max(KT), ch.score) for Xc in Xc7]
    r0 = np.random.default_rng(ch.SEED); perms = [r0.permutation(N) for _ in range(200)]
    rows, sites = [], {}
    def add(contrast, k, a_parts, b_parts):
        diff = boot_scores(a_parts) - boot_scores(b_parts); lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(city=city, contrast=contrast, k=k, design=point(a_parts), comparator=point(b_parts), diff=point(a_parts) - point(b_parts),
                         lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    for k in KT:
        Sz = ch.rule_lcz_strata(d['F'], d['D'], k); sites[str(k)] = [d['W'].columns[i] for i in Sz]
        P = P0[choice[k]].values.astype(float); Sf = L.rule_pattern_spread(P, k)
        z_idw = [agg(ch.idw_resid(Xt, w, Sz))]; z_map = [agg(L.pattern_resid(Xt, nid_t, P, Sz))]
        rnd = [agg(ch.idw_resid(Xt, w, p[:k])) for p in perms]; free = [agg(L.pattern_resid(Xt, nid_t, P, Sf))]
        cmp_ = [agg(ch.idw_resid(Xt, w, o[:k]) + ch.offsets(ch.idw_resid(Xc7[r], w, o[:k]))[None, :]) for r, o in enumerate(camp_S)]
        add('Z1', k, z_idw, rnd); add('Z2', k, z_map, free); add('Z3', k, z_map, cmp_)
        zoff = float(np.mean([ch.score(ch.idw_resid(Xt, w, Sz) + ch.offsets(ch.idw_resid(Xc7[r], w, Sz))[None, :]) for r in range(len(Xc7))]))
        rows.append(dict(city=city, contrast='Z_offsets', k=k, design=zoff, comparator=np.nan, diff=np.nan, lo=np.nan, hi=np.nan, excludes_zero=False))
        rows[-4]['n_zones'] = int(d['F'].lcz_class.nunique()); rows[-4]['source'] = choice[k]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'E1_{city}.csv'), index=False)
    json.dump(dict(city=city, n_candidates=N, zones=d['F'].lcz_class.value_counts().to_dict(), sites=sites), open(os.path.join(OUT, f'E1_sites_{city}.json'), 'w'), indent=1, default=int)
    print(f'{city} E1 {time.time() - T0:6.0f}s', flush=True)


def run_E2(city):
    d = L.design(city); X, Xt, w, N = d['X'], d['Xt'], d['w'], d['N']; kmax = d['kmax']
    R = ch.idw_resid(Xt, w, range(N)); full = ch.score(R)
    cal = [ch.score(R + ch.offsets(ch.idw_resid(X[mk], w, range(N)))[None, :]) for mk in ch.campaign_masks(d, 7)]
    C5 = json.load(open(os.path.join(ST, f'C5_sensors_{city}.json'))); assert abs(C5['full_idw'] - full) < 1e-9, 'E_full differs from C5'
    def need(curve, bench, tol): return next((k for k, v in curve if k >= 2 and np.isfinite(v) and v <= (1 + tol) * bench), None)
    e_cal = float(np.mean(cal))
    res = dict(city=city, n=N, kmax=kmax, full_idw=full, full_cal=e_cal, full_cal_by_campaign=cal,
               need_cal={c: {str(t): need(list(zip(range(1, kmax + 1), v)), e_cal, t) for t in TOL} for c, v in C5['curves'].items()},
               need_idw=C5['need'])
    json.dump(res, open(os.path.join(OUT, f'E2_{city}.json'), 'w'), indent=1)
    print(city, 'E2 full', round(full, 3), 'cal', round(e_cal, 3), {c: res['need_cal'][c]['0.2'] for c in res['need_cal']}, flush=True)


def run_E3():
    A = pd.read_csv(os.path.join(ST, 'bootstrap_all.csv')); out = []
    seven = [c for c in L.EU_TEST if c not in ('Zurich', 'Turku')]
    for label, cities in (('nine', L.EU_TEST), ('seven', seven)):
        for con in ('P1', 'P2', 'P3', 'P4'):
            for k in (2, 4, 8, 16):
                r = city_stats(A, con, k, cities)
                if r: out.append(dict(set=label, **r))
    E = pd.DataFrame(out); E.to_csv(os.path.join(OUT, 'E3_summary.csv'), index=False)
    # check: the nine-city P1/P2 rows must reproduce results/v13/stats/P1_P2.csv
    P = pd.read_csv(os.path.join(ST, 'P1_P2.csv')); bad = 0
    for _, r in P.iterrows():
        e = E[(E.set == 'nine') & (E.contrast == r.contrast) & (E.k == r.k)].iloc[0]
        bad += int(e.n_better != r.n_better or abs(e.p_wilcoxon - r.p_wilcoxon) > 1e-12 or abs(e.p_sign - r.p_sign) > 1e-12)
    print('E3 check against P1_P2.csv:', 'reproduced' if not bad else f'{bad} rows differ', flush=True)
    print(E[E.set == 'seven'][['contrast', 'k', 'n_cities', 'n_better', 'n_worse', 'mean_diff_K', 'p_sign', 'p_wilcoxon']].round(4).to_string(index=False))


def run_E4():
    # ---- Zurich
    d = L.design('Zurich'); MM = pd.read_csv(os.path.join(L.INTERIM, 'measurement_metadata_all.csv'), dtype=str)
    MM = MM[MM.city_folder == 'Zurich'].drop_duplicates('station_id').set_index('station_id').sensor_type.str.strip()
    ST_Z = pd.read_csv(os.path.join(L.INTERIM, 'stations_Zurich.csv'), dtype={'file_key': str}).set_index('station_id').file_key
    typ = lambda sid: MM.get(ST_Z.get(sid, ''), np.nan)
    NF = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'logger', 'noise_floor.csv')); NF = NF[NF.city == 'Zurich'].copy()
    NF['type_a'] = NF.pair.str.split('|').str[0].map(typ); NF['type_b'] = NF.pair.str.split('|').str[1].map(typ)
    NF['same_type'] = NF.type_a == NF.type_b; NF['abs_mean_diff_K'] = NF.mean_diff_K.abs()
    pairs = {}
    for lab, j in (('same', NF[NF.same_type]), ('mixed', NF[~NF.same_type])):
        pairs[lab] = dict(n=int(len(j)), rmsd_median=float(j.rmsd_K.median()) if len(j) else None, rmsd_range=[float(j.rmsd_K.min()), float(j.rmsd_K.max())] if len(j) else None,
                          absdiff_median=float(j.abs_mean_diff_K.median()) if len(j) else None, absdiff_range=[float(j.abs_mean_diff_K.min()), float(j.abs_mean_diff_K.max())] if len(j) else None,
                          n_absdiff_ge_1_5K=int((j.abs_mean_diff_K >= 1.5).sum()))
    pt = d['pattern_test']; T = np.array([typ(s) for s in d['W'].columns], dtype=object)
    types = sorted(set(T[pd.notna(T)])); by = {}
    for t in types:
        v = pt[(T == t) & np.isfinite(pt)]; by[t] = dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)))
    a, b = pt[(T == types[0]) & np.isfinite(pt)], pt[(T == types[1]) & np.isfinite(pt)]
    pcent = pt.copy()
    for t in types: pcent[T == t] = pt[T == t] - np.nanmean(pt[T == t])
    P0 = pd.read_csv(os.path.join(L.ROOT, 'results', 'v13', 'patterns', 'patterns_Zurich.csv'), index_col=0)
    srcs = [c for c in P0.columns if c != 'pattern_test_EVAL_ONLY']; agree = {}
    def rho(p, q, m): m = m & np.isfinite(p) & np.isfinite(q); return dict(n=int(m.sum()), spearman=float(spearmanr(p[m], q[m])[0]))
    allm = np.ones(len(pt), bool)
    for s in srcs:
        p = P0[s].values.astype(float)
        agree[s] = dict(all=rho(p, pt, allm), type_centred=rho(p, pcent, allm), **{f'within_{t}': rho(p, pt, T == t) for t in types})
    # does the static pattern itself follow sensor type? share of its variance explained by type means
    ok = np.isfinite(pt); ss = float(((pt[ok] - pt[ok].mean()) ** 2).sum()); ssw = float(((pcent[ok]) ** 2).sum())
    Z = dict(colocated_pairs=NF[['pair', 'metres', 'rmsd_K', 'mean_diff_K', 'type_a', 'type_b', 'same_type']].to_dict('records'), pairs=pairs,
             pattern_by_type=by, mean_difference_K=float(by[types[0]]['mean'] - by[types[1]]['mean']), types_order=types,
             mannwhitney_p=float(mannwhitneyu(a, b, alternative='two-sided').pvalue), type_share_of_pattern_variance=float(1 - ssw / ss), agreement=agree)
    json.dump(Z, open(os.path.join(OUT, 'E4_zurich.json'), 'w'), indent=1, default=str)
    # shareable summaries without station identifiers (release policy: city- or type-level only)
    pd.DataFrame([dict(pairs=k, **{kk: (v if not isinstance(v, list) else f'{v[0]:.6f}-{v[1]:.6f}') for kk, v in pr.items()}) for k, pr in pairs.items()]).to_csv(os.path.join(OUT, 'E4_zurich_pairs_summary.csv'), index=False)
    pd.DataFrame([dict(type=t, **v) for t, v in by.items()] + [dict(type='difference_of_means', n=np.nan, mean=Z['mean_difference_K'], median=np.nan),
                  dict(type='mannwhitney_p', n=np.nan, mean=Z['mannwhitney_p'], median=np.nan), dict(type='type_share_of_pattern_variance', n=np.nan, mean=Z['type_share_of_pattern_variance'], median=np.nan)]).to_csv(os.path.join(OUT, 'E4_zurich_types.csv'), index=False)
    pd.DataFrame([dict(source=s_, measure=m_, n=v_['n'], spearman=v_['spearman']) for s_, d_ in agree.items() for m_, v_ in d_.items()]).to_csv(os.path.join(OUT, 'E4_zurich_agreement.csv'), index=False)
    print('E4 Zurich pairs', json.dumps(pairs), '\n pattern by type', json.dumps(by), 'MW p', round(Z['mannwhitney_p'], 4), 'type share', round(Z['type_share_of_pattern_variance'], 3))
    print(' agreement', json.dumps({s: {k: round(v['spearman'], 2) for k, v in agree[s].items()} for s in agree}))
    # ---- weather, eleven cities
    rows = []
    for c in CITIES:
        dc = L.design(c); nid = dc['nid']
        E = pd.read_csv(os.path.join(L.ROOT, 'data', 'weather', f'era5_{c}_{dc["year"]}.csv'), parse_dates=['time_utc']).set_index('time_utc')
        E.index = E.index.tz_localize('UTC').tz_convert(ch.TZ[c]); E = E[np.isin(E.index.hour, ch.NIGHT)]
        E['nid'] = (E.index - pd.Timedelta(hours=12)).tz_localize(None).normalize(); wx = E.groupby('nid')[['wind_speed_10m_ms', 'cloud_cover_pct']].mean()
        cn = pd.DatetimeIndex(sorted(set(np.asarray(nid[dc['camp']])))); tn = pd.DatetimeIndex(sorted(set(np.asarray(nid[dc['test']]))))
        wc, wt = wx[wx.index.isin(cn)], wx[wx.index.isin(tn)]
        V = json.load(open(os.path.join(L.ROOT, 'results', 'v13', 'explanation', f'c1_variance_{c}.json')))
        C5 = json.load(open(os.path.join(ST, f'C5_sensors_{c}.json'))); cu = C5['curves']
        rows.append(dict(city=c, nights_campaign=len(wc), nights_test=len(wt),
                         wind_campaign=float(wc.wind_speed_10m_ms.median()), wind_test=float(wt.wind_speed_10m_ms.median()),
                         cloud_campaign=float(wc.cloud_cover_pct.median()), cloud_test=float(wt.cloud_cover_pct.median()),
                         static_share=V['static_pattern_share'], offset_gain_k8=float(1 - cu['campaign7_offsets'][7] / cu['campaign7_idw'][7])))
    W = pd.DataFrame(rows); W['wind_change'] = W.wind_test - W.wind_campaign; W['cloud_change'] = W.cloud_test - W.cloud_campaign
    W.to_csv(os.path.join(OUT, 'E4_weather.csv'), index=False); cr = []
    for y in ('static_share', 'offset_gain_k8'):
        for x in ('cloud_test', 'wind_test', 'cloud_change', 'wind_change'):
            r = spearmanr(W[y], W[x]); cr.append(dict(y=y, x=x, n=len(W), spearman=float(r[0]), p=float(r[1])))
    for col in ('static_share', 'offset_gain_k8', 'cloud_test', 'wind_test', 'cloud_change', 'wind_change'):
        cr.append(dict(y='Birmingham_rank_ascending', x=col, n=len(W), spearman=float(W[col].rank().loc[W.city == 'Birmingham'].iloc[0]), p=np.nan))
    pd.DataFrame(cr).to_csv(os.path.join(OUT, 'E4_weather_corr.csv'), index=False)
    print(W.round(3).to_string(index=False)); print(pd.DataFrame(cr).round(3).to_string(index=False))


def summary():
    E = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, 'E1_*.csv'))) if not f.endswith('summary.csv')])
    out = []
    for con in ('Z1', 'Z2', 'Z3'):
        for k in (2, 4, 8, 16):
            r = city_stats(E, con, k, L.EU_TEST)
            if r: out.append(dict(set='Europe', **r))
            for c in ('Madison', 'TwinCities'):
                j = E[(E.contrast == con) & (E.k == k) & (E.city == c)]
                if len(j): out.append(dict(set=c, contrast=con, k=k, n_cities=1, n_better=int((j['diff'] < 0).sum()), n_worse=int((j['diff'] > 0).sum()),
                                           mean_a=float(j.design.iloc[0]), mean_b=float(j.comparator.iloc[0]), mean_diff_K=float(j['diff'].iloc[0]),
                                           median_ratio=float(j.design.iloc[0] / j.comparator.iloc[0]), p_sign=np.nan, p_wilcoxon=np.nan, cities=c))
    S = pd.DataFrame(out); S.to_csv(os.path.join(OUT, 'E1_summary.csv'), index=False)
    print(S[['set', 'contrast', 'k', 'n_cities', 'n_better', 'n_worse', 'mean_a', 'mean_b', 'median_ratio', 'p_sign', 'p_wilcoxon']].round(3).to_string(index=False))
    ex = E[E.contrast.isin(['Z1', 'Z2', 'Z3'])].groupby(['contrast', 'k']).excludes_zero.sum(); print('\nintervals excluding zero (of 11 cities):'); print(ex.to_string())
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, 'E2_*.json'))):
        r = json.load(open(f))
        for t in ('0.1', '0.2', '0.3'):
            rows.append(dict(city=r['city'], n=r['n'], full_idw=r['full_idw'], full_cal=r['full_cal'], tol=float(t),
                             **{f'cal_k_{c}': r['need_cal'][c][t] for c in r['need_cal']}, **{f'idw_k_{c}': r['need_idw'][c][t] for c in r['need_idw']}))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, 'E2_summary.csv'), index=False)
    print('\nE2 at 20%:'); print(T[T.tol == 0.2].round(3).to_string(index=False))


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'E1': run_E1(sys.argv[2])
    elif a == 'E2': run_E2(sys.argv[2])
    elif a == 'E3': run_E3()
    elif a == 'E4': run_E4()
    elif a == 'summary': summary()

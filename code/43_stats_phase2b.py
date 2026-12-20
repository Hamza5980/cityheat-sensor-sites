#!/usr/bin/env python3
"""43_stats_phase2b.py - settings v13 statistics and summaries for B1/B2 (P3, G4), B4 (F3, P4), B5, B3, C1, C3, C4.
Sign tests as settings v13 statistics (two-sided, ties dropped, Wilcoxon secondary; Holm within F3).
Output: results/v13/stats/P3.csv, G4.csv, breakeven.csv, F3.csv, P4.csv, B5.csv, C4.csv, C1.csv, C3.csv, B3.csv
Run from the 'City Heat' folder:  python3 code/43_stats_phase2b.py
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13lib as L
R13 = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R13, 'stats'); os.makedirs(OUT, exist_ok=True)
KT = [2, 4, 8, 16]
def test(a, b):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna(); dlt = j.a - j.b; nz = dlt[dlt != 0]; better = int((nz < 0).sum())
    p = binomtest(better, len(nz), 0.5).pvalue if len(nz) else np.nan
    try: pw = wilcoxon(dlt).pvalue
    except ValueError: pw = np.nan
    return dict(n_cities=len(j), n_better=better, n_worse=int((nz > 0).sum()), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff_K=float(dlt.mean()), median_ratio=float((j.a / j.b).median()), p_sign=p, p_wilcoxon=pw)
def holm(p):
    p = np.asarray(p, float); o = [i for i in np.argsort(p) if not np.isnan(p[i])]; adj = np.full(len(p), np.nan); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(o) - r) * p[i])); adj[i] = run
    return adj
def load(pattern): 
    f = sorted(glob.glob(os.path.join(R13, pattern))); return pd.concat([pd.read_csv(x) for x in f]) if f else pd.DataFrame()
# ---------------- B1 / P3 / G4
Lg = load('logger/logger_*.csv')
if len(Lg):
    m = Lg.groupby(['city', 'sd_b', 'sd_e', 'k'])[['uncalibrated', 'calibrated']].mean().reset_index(); m['gain'] = m.uncalibrated - m.calibrated
    ref = m[(m.sd_b == 0.2) & (m.sd_e == 0.1)].set_index(['city', 'k']); clean = m[(m.sd_b == 0) & (m.sd_e == 0)].set_index(['city', 'k'])
    P3 = pd.DataFrame([dict(contrast='P3', k=k, **test(ref.xs(k, level='k').calibrated, ref.xs(k, level='k').uncalibrated)) for k in KT if k in ref.index.get_level_values('k')])
    P3.to_csv(os.path.join(OUT, 'P3.csv'), index=False)
    G4 = pd.DataFrame(dict(gain_clean=clean.gain, gain_ref=ref.gain)).reset_index(); G4['below_half'] = G4.gain_ref < 0.5 * G4.gain_clean
    G4.to_csv(os.path.join(OUT, 'G4.csv'), index=False)
    be = []
    for (c, e, k), g in m.groupby(['city', 'sd_e', 'k']):
        g = g.sort_values('sd_b'); dd = (g.calibrated - g.uncalibrated).values; sb = g.sd_b.values
        if (dd < 0).all(): v = '>0.5'
        elif dd[0] >= 0: v = '<=0 (never helps)'
        else:
            i = int(np.argmax(dd >= 0)); v = f'{sb[i - 1] + (0 - dd[i - 1]) * (sb[i] - sb[i - 1]) / (dd[i] - dd[i - 1]):.2f}'
        be.append(dict(city=c, sd_e=e, k=k, breakeven_sd_b=v))
    pd.DataFrame(be).to_csv(os.path.join(OUT, 'breakeven.csv'), index=False)
    print('P3 (calibrated vs uncalibrated at sd_b 0.2, sd_e 0.1):'); print(P3[['k', 'n_cities', 'n_better', 'n_worse', 'mean_a', 'mean_b', 'median_ratio', 'p_sign']].round(3).to_string(index=False))
    print('G4: cities where the gain at the reference level is below half the noise-free gain, per k:', G4.groupby('k').below_half.sum().to_dict(), 'of', G4.groupby('k').size().to_dict())
    print('Noise-free calibration gain (K) per city, k=8:', clean.xs(8, level='k').gain.round(3).to_dict() if 8 in clean.index.get_level_values('k') else '')
    print(pd.DataFrame(be)[lambda x: (x.sd_e == 0.1)].pivot(index='city', columns='k', values='breakeven_sd_b').to_string())
NF = os.path.join(R13, 'logger', 'noise_floor.csv')
if os.path.exists(NF):
    nf = pd.read_csv(NF); print('\nB2 noise floor (co-located pairs): ', nf.groupby('city').agg(pairs=('pair', 'size'), rmsd_med=('rmsd_K', 'median'), absdiff_med=('mean_diff_K', lambda s: s.abs().median())).round(3).to_dict('index'))
# ---------------- B4 / F3 / P4
LD = load('ldo/ldo_*.csv')
if len(LD):
    city_m = LD.groupby(['city', 'design', 'source', 'k']).rmse.mean().reset_index()
    def s(design, source): return city_m[(city_m.design == design) & (city_m.source == source)].set_index(['city', 'k']).rmse
    RND, CMP = s('random', 'none'), s('campaign_greedy_idw', 'campaign_7'); rows = []
    for (dsg, src), _ in city_m.groupby(['design', 'source']):
        if dsg in ('random',): continue
        a = s(dsg, src)
        for k in KT:
            if k not in a.index.get_level_values('k'): continue
            rows.append(dict(family='F3', design=dsg, source=src, k=k, comparator='random', **test(a.xs(k, level='k'), RND.xs(k, level='k'))))
            if dsg != 'campaign_greedy_idw': rows.append(dict(family='F3', design=dsg, source=src, k=k, comparator='campaign_greedy_idw', **test(a.xs(k, level='k'), CMP.xs(k, level='k'))))
    F3 = pd.DataFrame(rows); F3['p_sign_holm'] = holm(F3.p_sign); F3.to_csv(os.path.join(OUT, 'F3.csv'), index=False)
    ch_ = pd.read_csv(os.path.join(OUT, 'P1_choices.csv')); p4 = {}
    for _, r in ch_.iterrows():
        v = city_m[(city_m.city == r.city) & (city_m.k == r.k) & (city_m.design == 'map_based') & (city_m.source == r.chosen)].rmse
        if len(v): p4[(r.city, r.k)] = float(v.iloc[0])
    P = pd.Series(p4); P.index.names = ['city', 'k']
    P4 = pd.DataFrame([dict(contrast='P4', k=k, **test(P.xs(k, level='k'), CMP.xs(k, level='k'))) for k in KT if k in P.index.get_level_values('k')])
    P4.to_csv(os.path.join(OUT, 'P4.csv'), index=False)
    print('\nP4 (held-out district: map-based with LOCO best free source vs 7-night campaign design):'); print(P4[['k', 'n_cities', 'n_better', 'n_worse', 'mean_a', 'mean_b', 'median_ratio', 'p_sign', 'p_wilcoxon']].round(3).to_string(index=False))
    print('F3 summary (better/worse vs campaign, median ratio):')
    print(F3[F3.comparator == 'campaign_greedy_idw'].assign(c=lambda x: x.n_better.astype(str) + '/' + x.n_worse.astype(str) + ' r' + x.median_ratio.round(2).astype(str)).pivot(index='source', columns='k', values='c').to_string())
    print('vs random:'); print(F3[F3.comparator == 'random'].assign(c=lambda x: x.n_better.astype(str) + '/' + x.n_worse.astype(str) + ' r' + x.median_ratio.round(2).astype(str)).pivot(index='source', columns='k', values='c').to_string())
# ---------------- B5 campaign size
SZ = load('campaign_size/size_*.csv')
if len(SZ):
    SZ['loggers'] = SZ.loggers.astype(str); g = SZ.groupby(['city', 'loggers', 'nights', 'k'])[['site_choice', 'calibrated', 'logger_nights']].mean().reset_index()
    g.to_csv(os.path.join(OUT, 'B5.csv'), index=False)
    t = g[g.k == 8].groupby(['loggers', 'nights'])[['site_choice', 'calibrated']].mean().round(3)
    print('\nB5 campaign size, mean over cities at k = 8 (site choice | calibrated):'); print(t.unstack('nights').to_string())
# ---------------- C4 value of measurement (LOCO best free source x siting) and tolerances
D = load('designs/designs_*.csv')
if len(D):
    D = D[D.city.isin(L.EU_TEST)]; NOD = ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'urbclim', 'fused']
    cand = D[(D.source.isin(NOD)) & (((D.family == 'A3') & (D.recon == 'pattern') & D.siting.isin(['pattern_spread', 'pattern_extremes', 'pattern_strata'])) |
                                     ((D.family == 'A1') & (D.recon == 'idw')))].copy(); cand['combo'] = cand.family + '|' + cand.source + '|' + cand.siting + '|' + cand.recon
    camp = D[(D.family == 'comparator') & (D.siting == 'campaign_greedy_idw') & (D.recon == 'idw_offset_own')].set_index(['city', 'k']).rmse
    full = D[D.family == 'reference'].set_index('city').rmse; rows = []
    for k in KT:
        v = cand[cand.k == k].pivot_table(index='city', columns='combo', values='rmse')
        for c in v.index:
            means = v.drop(index=c).mean(); order = [x for x in means.sort_values().index if np.isfinite(v.loc[c, x])]; pick = order[0]
            fe = float(v.loc[c, pick]); ce = float(camp[(c, k)])
            rows.append(dict(city=c, k=k, free_design=pick, free_error=fe, campaign_error=ce, diff_K=fe - ce, diff_rel_full=(fe - ce) / float(full[c]),
                             tol10=bool(fe <= 1.1 * ce), tol20=bool(fe <= 1.2 * ce), tol30=bool(fe <= 1.3 * ce)))
    C4 = pd.DataFrame(rows); C4.to_csv(os.path.join(OUT, 'C4.csv'), index=False)
    print('\nC4: free design within 10/20/30% of the campaign design (cities of 9), per k:')
    print(C4.groupby('k')[['tol10', 'tol20', 'tol30']].sum().to_string()); print('free design chosen (k=8):', C4[C4.k == 8].free_design.value_counts().to_dict())
# ---------------- C1, C3, B3
C1 = load('explanation/c1_stability_*.csv')
if len(C1):
    s1 = C1.groupby(['city', 'source'])[['spearman', 'r2', 'rmse_K']].mean().reset_index(); s1.to_csv(os.path.join(OUT, 'C1.csv'), index=False)
    print('\nC1 pattern stability (mean Spearman with the test-night pattern):'); print(s1.pivot(index='city', columns='source', values='spearman').round(2).to_string())
    V = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(os.path.join(R13, 'explanation', 'c1_variance_*.json')))])
    V['mode1'] = V.modes_share.map(lambda x: x['1']); V['mode3'] = V.modes_share.map(lambda x: x['3'])
    print('variance carried by the static pattern / first mode / three modes:'); print(V.set_index('city')[['static_pattern_share', 'mode1', 'mode3']].round(2).to_string())
W3 = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R13, 'explanation', 'c3_weather_*.json')))]
if W3:
    C3 = pd.DataFrame([dict(city=w['city'], nights=w['nights'], rho_wind=w['spearman_wind'], rho_cloud=w['spearman_cloud'],
                            **{f'calm_minus_even_k{k}': w['calm_campaign_error'][str(k)] - w['even_campaigns_mean_error'][str(k)] for k in KT if str(k) in w['calm_campaign_error']},
                            **{f'calm_beats_even_k{k}': w['calm_beats_even_count'][str(k)] for k in KT if str(k) in w['calm_beats_even_count']}) for w in W3])
    C3.to_csv(os.path.join(OUT, 'C3.csv'), index=False); print('\nC3 weather:'); print(C3.round(3).to_string(index=False))
B3 = load('coverage/coverage_*.csv')
if len(B3):
    B3.to_csv(os.path.join(OUT, 'B3.csv'), index=False)
    print('\nB3 coverage: candidates mean minus domain mean (domain SD units):'); print(B3.pivot(index='city', columns='variable', values='cand_mean_minus_domain_mean_sd').round(2).to_string())
    print('span of the domain 5-95% range:'); print(B3.pivot(index='city', columns='variable', values='span_5_95').round(2).to_string())

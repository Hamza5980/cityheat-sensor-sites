#!/usr/bin/env python3
"""51_number_check.py - E4: every number quoted in the manuscript, recomputed from result files and compared.
Each check: (where, claim as written, value recomputed and formatted the same way). Output: results/v13/paper/number_check.txt
Run from the 'City Heat' folder:  python3 code/51_number_check.py"""
import os, json, glob, re, numpy as np, pandas as pd
R = 'results/v13'; V11 = 'results/multicity_v11'; V12 = 'results/multicity_v12_ridge'
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']; US = ['Madison', 'TwinCities']; K = [2, 4, 8, 16]
def r2(x): return f'{np.floor(abs(x) * 100 + 0.5) / 100 * np.sign(x):.2f}'          # round half up, 2 dp
def r3(x): return f'{np.floor(abs(x) * 1000 + 0.5) / 1000 * np.sign(x):.3f}'
def pct(x): return f'{int(np.floor(x + 0.5))}'
def rng(v, f=r2): v = list(v); return f'{f(min(v))}-{f(max(v))}'
def seq(v, f=r2): return ', '.join(f(x) for x in v)
OUT = []; BAD = []
def chk(where, claim, got):
    ok = str(claim) == str(got); OUT.append(f"{'OK ' if ok else 'XX '} {where:34s} claim [{claim}]  data [{got}]")
    if not ok: BAD.append(OUT[-1])
D = pd.concat([pd.read_csv(f'{R}/designs/designs_{c}.csv') for c in EU + US])
def dz(fam, src, sit, rec, cities=EU):
    g = D[(D.family == fam) & (D.source == src) & (D.siting == sit) & (D.recon == rec) & D.city.isin(cities)]
    return g.groupby('k').rmse.mean()
def dc(fam, src, sit, rec, k, col='rmse'):
    g = D[(D.family == fam) & (D.source == src) & (D.siting == sit) & (D.recon == rec) & (D.k == k)].set_index('city')[col]; return g
ST = lambda f: pd.read_csv(f'{R}/stats/{f}.csv')
MA = pd.read_csv(f'{R}/explanation/map_agreement.csv'); EXT = json.load(open(f'{R}/external/external_descriptive.json'))
def sp(c, s): return MA[(MA.city == c) & (MA.source == s)].spearman.iloc[0] if c in EU else EXT[c]['C2_spearman'][s]
N = {c: int(D[(D.city == c) & (D.family == 'reference')].k.iloc[0]) for c in EU + US}
P12 = ST('P1_P2'); P3 = ST('P3'); P4 = ST('P4')
def P(t, k, col): t = t if not isinstance(t, tuple) else t[0][t[0].contrast == t[1]]; return t[t.k == k][col].iloc[0]
# ======================= abstract
chk('abs: candidates', '22-204', f'{min(N[c] for c in EU)}-{max(N[c] for c in EU)}')
fused = {c: sp(c, 'fused') for c in EU}
chk('abs: fused rho 7 cities', '0.61-0.86', rng([v for c, v in fused.items() if c not in ('Turku', 'Zurich')]))
chk('abs: P1 not better', '5,6,6,5 better', ','.join(str(int(P((P12, 'P1'), k, 'n_better'))) for k in K) + ' better')
chk('abs: P2 counts', '0,1,0,1 free better', ','.join(str(int(P((P12, 'P2'), k, 'n_better'))) for k in K) + ' free better')
chk('abs: P2 median ratio %', '34-63', f"{pct(100 * (min(P12[P12.contrast == 'P2'].median_ratio) - 1))}-{pct(100 * (max(P12[P12.contrast == 'P2'].median_ratio) - 1))}")
chk('abs: P3 lower %', '17-20', f"{pct(100 * (1 - max(P3.median_ratio)))}-{pct(100 * (1 - min(P3.median_ratio)))}")
B5 = ST('B5'); B5['loggers'] = B5.loggers.astype(str); b8 = B5[(B5.k == 8) & B5.city.isin(EU)].groupby(['loggers', 'nights'])[['site_choice', 'calibrated']].mean()
# 23 Dec 2026: 40-logger runs exist only in the four cities with >= 40 candidates, so the 40x30 comparison uses those four cities only
FOUR = sorted(B5[(B5.k == 8) & (B5.loggers == '40')].city.unique()); b8f = B5[(B5.k == 8) & B5.city.isin(FOUR)].groupby(['loggers', 'nights'])[['site_choice', 'calibrated']].mean()
chk('4.5: 40-logger cities', 'Basel,Bern,Turku,Zurich', ','.join(FOUR))
chk('abs/4.5: nine cities, all x7 vs 20x30', '0.60 vs 0.71', f"{r2(b8.loc[('all', 7), 'calibrated'])} vs {r2(b8.loc[('20', 30), 'calibrated'])}")
chk('4.5: four cities, all x7 vs 40x30', '0.59 vs 0.71', f"{r2(b8f.loc[('all', 7), 'calibrated'])} vs {r2(b8f.loc[('40', 30), 'calibrated'])}")
chk('4.5: cities where all x7 uses fewer logger-nights than 20x30; than 40x30', '7; 3', f"{sum(7 * N[c] < 600 for c in EU)}; {sum(7 * N[c] < 1200 for c in FOUR)}")
chk('4.5: 1 to 30 nights, 10 loggers; all candidates (nine cities)', '0.84-0.81; 0.72-0.55', f"{r2(b8.loc[('10', 1), 'calibrated'])}-{r2(b8.loc[('10', 30), 'calibrated'])}; {r2(b8.loc[('all', 1), 'calibrated'])}-{r2(b8.loc[('all', 30), 'calibrated'])}")
chk('abs: P4 free better k8 (of 9)', '7', f"{int(P(P4, 8, 'n_better'))}")
rep = pd.read_csv(f'{R}/external/replication.csv'); chk('abs: replicates', 'all True', 'all True' if rep.replicates.all() else 'not all')
# ======================= 2 Data
au = pd.read_csv('results/audit_table.csv').set_index('city')
chk('2.1: flagged <1% networks', '10', str(int((au.pct_values_flagged < 1).sum())))
chk('2.1: flagged NoviSad, Ghent', '6.7, 15.3', f"{au.loc['NoviSad', 'pct_values_flagged']:.1f}, {au.loc['Ghent', 'pct_values_flagged']:.1f}")
for c, y, n in [('Madison', 2018, 146), ('TwinCities', 2013, 135)]:
    a = json.load(open(f'{R}/external/audit_{c}.json')); ty = a.get('test_year'); nc = a.get('n_candidates', a.get('candidates'))
    chk(f'2.2: {c} test year, candidates', f'{y}, {n}', f'{ty}, {N[c]}')
a = json.load(open(f'{R}/external/audit_TwinCities.json')); chk('2.2: TwinCities co-located merged', '20', str(a.get('dropped_colocated', a.get('n_dropped_colocated', '?'))))
g1 = {os.path.basename(f)[3:-5]: json.load(open(f)) for f in glob.glob(f'{R}/g1/g1_*.json')}
chk('2.3: ECOSTRESS usable scenes', '11-49', f"{min(v['usable_night_scenes'] for v in g1.values())}-{max(v['usable_night_scenes'] for v in g1.values())}")
chk('2.3: every G1 city passes', '10', str(sum(v['passes_G1'] for v in g1.values())))
# Table 2 (tab_cities)
c5 = ST('C5'); c5 = c5[c5.tol == 0.2].set_index('city')
def kk(v): return '--' if pd.isna(v) else str(int(v))
for c in EU + US:
    full = D[(D.city == c) & (D.family == 'reference')].rmse.iloc[0]
    psd = MA[MA.city == c].pattern_sd_K.iloc[0] if c in EU else float(np.nanstd(pd.read_csv(f'{R}/patterns/patterns_{c}.csv').filter(like='pattern_test').iloc[:, 0]))
    ty = json.load(open(f'{R}/external/audit_{c}.json')).get('test_year') if c in US else json.load(open(f'{V11}/meta_{c}.json'))['meta']['year']
    got = f"{ty} {N[c]} {r2(full)} {r2(psd)} " + ' '.join(kk(c5.loc[c, x]) for x in ['k_random', 'k_campaign7_idw', 'k_campaign7_offsets', 'k_free_fused_mapbased'])
    claim = {'Zurich': '2021 204 0.74 0.89 20 3 2 --', 'Basel': '2022 119 0.75 0.95 12 3 2 3', 'Turku': '2021 67 0.64 0.63 11 4 2 --', 'Bern': '2020 55 0.81 0.90 7 3 2 3',
             'Freiburg': '2023 38 0.94 0.99 6 3 2 3', 'Biel': '2023 34 0.59 0.73 8 4 2 6', 'NoviSad': '2015 26 0.90 1.07 8 4 2 3', 'Amsterdam': '2016 23 0.55 0.50 7 2 2 2',
             'Birmingham': '2020 22 0.66 0.53 5 2 2 5', 'Madison': '2018 146 0.70 0.98 23 7 4 3', 'TwinCities': '2013 135 0.74 0.79 16 6 3 10'}[c]
    chk(f'Tab2: {c}', claim, got)
# ======================= 4.1 agreement
chk('4.1: Novi Sad, Freiburg ECOSTRESS; Freiburg Landsat', '0.87, 0.70; 0.70', f"{r2(sp('NoviSad', 'ecostress_night'))}, {r2(sp('Freiburg', 'ecostress_night'))}; {r2(sp('Freiburg', 'landsat_day'))}")
chk('4.1: Amsterdam ECOSTRESS, MODIS', '0.19, 0.18', f"{r2(sp('Amsterdam', 'ecostress_night'))}, {r2(sp('Amsterdam', 'modis_night'))}")
chk('4.1: Birmingham MODIS', '0.79', r2(sp('Birmingham', 'modis_night')))
ls7 = {c: sp(c, 'landsat_day') for c in EU if c not in ('Turku', 'Zurich')}
chk('4.1: Landsat range 7 cities', '0.28 (Basel)-0.76 (Birmingham)', f"{r2(min(ls7.values()))} ({min(ls7, key=ls7.get)})-{r2(max(ls7.values()))} ({max(ls7, key=ls7.get)})")
best = {c: max(sp(c, s) for s in ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused'] if not (c == 'Turku' and s == 'ecostress_night')) for c in EU}
chk('4.1: fused best (cities); within 0.03 (cities)', 'Bern,Biel,Freiburg; Basel,NoviSad', ','.join(c for c in EU if c not in ('Turku', 'Zurich') and best[c] - fused[c] < 1e-9) + '; ' + ','.join(c for c in EU if c not in ('Turku', 'Zurich') and 1e-9 < best[c] - fused[c] < 0.03))
chk('4.1: Turku fused', '0.42', r2(fused['Turku']))
zz = [sp('Zurich', s) for s in ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused']]
chk('4.1: Zurich all sources', '-0.20-0.19', rng(zz)); chk('4.1: Zurich pattern SD', '0.89', r2(MA[MA.city == 'Zurich'].pattern_sd_K.iloc[0]))
chk('4.1: Madison, TC fused; Madison Landsat', '0.93, 0.83; 0.66', f"{r2(sp('Madison', 'fused'))}, {r2(sp('TwinCities', 'fused'))}; {r2(sp('Madison', 'landsat_day'))}")
# ======================= 4.2 main
p1 = P12[P12.contrast == 'P1']; p2 = P12[P12.contrast == 'P2']
chk('4.2: P1 median ratios', '0.93-1.00', rng(p1.median_ratio)); chk('4.2: P1 p min', '>=0.5', '>=0.5' if p1.p_sign.min() >= 0.5 else str(p1.p_sign.min()))
chk('4.2: free vs random k8, k2', '0.87/0.88, 1.13/1.12', f"{r2(P(p1, 8, 'mean_a'))}/{r2(P(p1, 8, 'mean_b'))}, {r2(P(p1, 2, 'mean_a'))}/{r2(P(p1, 2, 'mean_b'))}")
chs = ST('P1_choices')
chk('4.2: chosen landsat k2, fused k8', '7, 8', f"{int(((chs.k == 2) & (chs.chosen == 'landsat_day')).sum())}, {int(((chs.k == 8) & (chs.chosen == 'fused')).sum())}")
chk('4.2: P2 p', '0.004,0.039,0.004,0.039', ','.join(f'{P(p2, k, "p_sign"):.3f}' for k in K))
chk('4.2: free vs campaign k8', '0.87 vs 0.60', f"{r2(P(p2, 8, 'mean_a'))} vs {r2(P(p2, 8, 'mean_b'))}")
sk = ST('C5_skill'); ske = sk[sk.city.isin(EU)].groupby('k').mean(numeric_only=True)
chk('4.2: skill free', '-8 to +1', f"{pct(ske.skill_free.min())} to +{pct(ske.skill_free.max())}")
chk('4.2: skill campaign IDW', '12-19', f"{pct(ske.skill_campaign_idw.min())}-{pct(ske.skill_campaign_idw.max())}")
chk('4.2: skill campaign offsets', '28-36', f"{pct(ske.skill_campaign_offsets.min())}-{pct(ske.skill_campaign_offsets.max())}")
for kq in K:
    ss4 = {c: float(dc('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own', kq)[c] - dc('A3', chs[(chs.k == kq) & (chs.city == c)].chosen.iloc[0], 'pattern_spread', 'pattern', kq)[c]) for c in EU}
    chk(f'4.2: free beats campaign k{kq} in', {2: '', 4: 'Birmingham', 8: '', 16: 'Birmingham'}[kq], ','.join(c for c, v in ss4.items() if v > 0))
chk('3.5: nested choices changed (of 36)', '14', str(int((chs.set_index(['city', 'k']).chosen.sort_index() != pd.read_csv(f'{R}/_superseded/stats_pre_nested_2026-12-19/P1_choices.csv').set_index(['city', 'k']).chosen.sort_index()).sum())))
f1 = ST('F1'); chk('4.2: F1 n tests', '72', str(len(f1))); chk('4.2: F1 ratio range', '0.83-1.12', rng(f1.median_ratio))
cons = f1.groupby(['source', 'rule']).n_better.min(); chk('4.2: any rule >=8/9 at all k', 'none', 'none' if (cons < 8).all() else str(cons[cons >= 8]))
tt = pd.read_csv(f'{V11}/table_tests.csv'); ed = tt[(tt.a == 'edge rule') & (tt.b == 'random')].set_index('k')
chk('4.2: edge rule k2, k16 wins', '8, 2', f"{int(ed.loc[2].a_wins)}, {int(ed.loc[16].a_wins)}")
ms_ = tt[(tt.a == 'maximum spread') & (tt.b == 'random')].drop_duplicates('k').set_index('k')
chk('4.2: max spread wins; |mean diff| max', '5,6,4,5; 0.04', f"{','.join(str(int(ms_.loc[k].a_wins)) for k in K)}; {r2(ms_.loc[K].mean_diff_K.abs().max())}")
c4 = ST('C4'); chk('4.2: C4 not within 20% (of 9), per k', '7,8,8,8', ','.join(str(int((~c4[c4.k == k].tol20.astype(bool)).sum())) for k in K))
# ======================= 4.3 matching
A3 = D[(D.family == 'A3') & (D.recon == 'pattern') & D.city.isin(EU)]
def spread_vs_random(src, k):
    s = A3[(A3.source == src) & (A3.siting == 'pattern_spread') & (A3.k == k)].set_index('city').rmse; r = A3[(A3.source == src) & (A3.siting == 'random') & (A3.k == k)].set_index('city').rmse
    q = (s / r).dropna(); return q.median(), int((q < 1).sum()), len(q)
FREE = ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused']; CAMP = ['campaign_1', 'campaign_7', 'campaign_30']
chk('4.3: spread/random k2 free', '0.47-0.67', rng([spread_vs_random(s, 2)[0] for s in FREE]))
chk('4.3: spread/random k2 campaigns', '0.53-0.56', rng([spread_vs_random(s, 2)[0] for s in CAMP]))
chk('4.3: k2 cities better (min)', '>=8', '>=8' if min(spread_vs_random(s, 2)[1] for s in FREE + CAMP) >= 8 else str(min(spread_vs_random(s, 2)[1] for s in FREE + CAMP)))
chk('4.3: k4 lower %', '9-14', f"{pct(100 * (1 - max(spread_vs_random(s, 4)[0] for s in FREE + CAMP)))}-{pct(100 * (1 - min(spread_vs_random(s, 4)[0] for s in FREE + CAMP)))}")
f2 = ST('F2'); g = f2[(f2.source == 'campaign_7') & (f2.rule == 'pattern_spread')]
gr = g[g.comparator.str.startswith('random')].set_index('k'); gc = g[g.comparator.str.startswith('7-night')].set_index('k')
chk('4.3: camp7 spread vs random k4-16', '9,9,9; 0.72-0.80', f"{','.join(str(int(gr.loc[k].n_better)) for k in [4, 8, 16])}; {rng(gr.loc[[4, 8, 16]].median_ratio)}")
chk('4.3: camp7 spread vs campaign k4-16', '1.03-1.05', rng(gc.loc[[4, 8, 16]].median_ratio))
g30 = f2[(f2.source == 'campaign_30') & (f2.rule == 'pattern_spread') & f2.comparator.str.startswith('7-night')].set_index('k')
chk('4.3: camp30 vs campaign k4-16', '0.95-0.98', rng(g30.loc[[4, 8, 16]].median_ratio))
chk('4.3: matched', '0.74, 0.63, 0.60, 0.58', seq(dz('A3', 'campaign_7', 'campaign_matched_pattern', 'pattern')[K]))
chk('4.3: campaign design', '0.71, 0.65, 0.60, 0.57', seq(dz('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own')[K]))
chk('4.3: QR IDW', '1.64, 1.34, 1.10, 0.90', seq(dz('B6', 'campaign_7', 'qr_pivot', 'idw')[K]))
chk('4.3: random IDW', '1.12, 0.98, 0.88, 0.80', seq(dz('comparator', 'none', 'random', 'idw')[K]))
qr = {k: int((dc('B6', 'campaign_7', 'qr_pivot', 'idw', k)[EU] > dc('comparator', 'none', 'random', 'idw', k)[EU]).sum()) for k in K}
chk('4.3: QR worse than random (cities)', 'every size (mean)', 'every size (mean)' if all(dz('B6', 'campaign_7', 'qr_pivot', 'idw')[K] > dz('comparator', 'none', 'random', 'idw')[K]) else 'no')
OUT.append(f'    info: QR worse than random in cities per k: {qr}')
qo, qm = dz('B6', 'campaign_7', 'qr_pivot', 'idw_offset_own'), dz('B6', 'campaign_7', 'qr_pivot', 'pattern'); ro_, rm_ = dz('comparator', 'none', 'random', 'idw_offset7'), dz('A3', 'campaign_7', 'random', 'pattern')
chk('4.3: QR k8 offsets; map-based (vs random)', '0.84 vs 0.67; 0.80 vs 0.65', f"{r2(qo[8])} vs {r2(ro_[8])}; {r2(qm[8])} vs {r2(rm_[8])}")
chk('4.3: QR worse under every mapping, every k', 'True', str(all(qo[K] > ro_[K]) and all(qm[K] > rm_[K])))
cr = {s: int((dc('A3', s, 'core_rural_pair', 'pattern', 2)[EU] < dc('comparator', 'none', 'random', 'idw', 2)[EU]).sum()) for s in ['fused', 'modis_night']}
chk('4.3: core-rural better (fused, MODIS)', '6, 2', f"{cr['fused']}, {cr['modis_night']}")
# ======================= 4.4 calibration
ci = dz('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw'); co = dz('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own')
ro = dz('comparator', 'none', 'random', 'idw_offset7'); rr = dz('comparator', 'none', 'random', 'ridge7'); ri = dz('comparator', 'none', 'random', 'idw')
chk('4.4: random IDW -> campaign IDW k2, k8', '1.12->0.91, 0.88->0.75', f"{r2(ri[2])}->{r2(ci[2])}, {r2(ri[8])}->{r2(ci[8])}")
chk('4.4: + offsets k2, k8', '0.71, 0.60', f"{r2(co[2])}, {r2(co[8])}")
gain_site, gain_cal = (ri - ci)[K], (ci - co)[K]
chk('4.4: site vs calibration gain: about equal k2 (|diff|<0.02), cal larger k4-16', 'True', str(abs(gain_site[2] - gain_cal[2]) < 0.02 and all(gain_cal[[4, 8, 16]] > gain_site[[4, 8, 16]])))
chk('4.4: random + offsets k2, k8', '0.84, 0.67', f"{r2(ro[2])}, {r2(ro[8])}")
chk('4.4: random+off < campaign IDW all k', 'True', str(all(ro[K] < ci[K])))
chk('4.4: random ridge', '0.78, 0.65, 0.56, 0.50', seq(rr[K])); chk('4.4: ridge <= campaign k4-16', 'True', str(all(rr[[4, 8, 16]] <= co[[4, 8, 16]])))
rs = pd.concat([pd.read_csv(f) for f in glob.glob(f'{V12}/ridgesel_*.csv')]); 
rsm = rs.groupby(['rule', 'k', 'city']).rmse_ridge.mean().unstack('city')
dd = (rsm.loc['7-night campaign, ridge-matched'] - rsm.loc['random']) if 'random' in rsm.index.get_level_values(0) else None
rt = pd.read_csv(f'{V12}/table_ridgesel_tests.csv'); rt = rt[(rt.a == '7-night campaign, ridge-matched') & (rt.b == 'random')].set_index('k')
chk('4.4: ridge-matched vs random wins', '9,9,9,9', ','.join(str(int(rt.loc[k].a_wins)) for k in K))
rsm2 = rs.groupby(['rule', 'city', 'k']).rmse_ridge.mean().unstack('k').loc['7-night campaign, ridge-matched'].mean()
chk('4.4: ridge-matched mean diff range', '0.02-0.13', rng([rr[k] - rsm2[k] for k in K]))
rtab = pd.read_csv(f'{V12}/table_ridgesel_rmse.csv').set_index('rule'); OUT.append('    info: ridge rmse rows random / matched: ' + str(rtab.loc[['random', '7-night campaign, ridge-matched']].to_dict('split')['data']))
chk('4.4: P3 counts', '9,8,8,8', ','.join(str(int(P(P3, k, 'n_better'))) for k in K))
g4 = ST('G4'); chk('4.4: G4 below half max', '3', str(int(g4.groupby('k').below_half.sum().max())))
be = ST('breakeven'); be = be[be.sd_e == 0.1].pivot(index='city', columns='k', values='breakeven_sd_b')
chk('4.4: >0.5 everywhere', 'Basel,Bern,Freiburg,NoviSad,Zurich', ','.join(c for c in be.index if (be.loc[c] == '>0.5').all()))
num = lambda c, ks=K: [float(be.loc[c, k]) for k in ks if re.match(r'^[0-9.]+$', str(be.loc[c, k]))]
chk('4.4: Biel k>=4', '0.42-0.44', rng(num('Biel', [4, 8, 16]))); chk('4.4: Amsterdam+Turku', '0.25-0.40', rng(num('Amsterdam') + num('Turku')))
lg = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/logger/logger_Birmingham.csv')])
m0 = lg[(lg.sd_b == 0) & (lg.sd_e == 0)].groupby('k')[['uncalibrated', 'calibrated']].mean(); gn = (m0.calibrated - m0.uncalibrated)
chk('4.4: Birmingham noise-free loss k>=4', '0.04-0.06', rng(gn.loc[[4, 8, 16]]))
nf = pd.read_csv(f'{R}/logger/noise_floor.csv')
for c, n_, rg in [('Basel', 6, '0.25-0.93'), ('Zurich', 12, '0.29-2.70')]:
    g = nf[nf.city == c]; chk(f'4.4: co-located pairs {c}', f'{n_} {rg}', f"{len(g)} {rng(g.rmsd_K)}")
gz = nf[nf.city == 'Zurich']; big = gz[gz.mean_diff_K.abs() >= 1.8]
chk('4.4: Zurich pairs |mean diff|>=1.8', '4 1.8-2.3', f"{len(big)} {big.mean_diff_K.abs().min():.1f}-{big.mean_diff_K.abs().max():.1f}")
skc = sk.groupby('city').skill_campaign_offsets.agg(['min', 'max'])
chk('4.4: Zurich campaign skill; top city', '35-47; Basel', f"{pct(skc.loc['Zurich', 'min'])}-{pct(skc.loc['Zurich', 'max'])}; {skc['max'].idxmax()}")
med = pd.read_csv(f'{V11}/table_medoid_tests.csv'); mr = med[(med.measure == 'rmse') & (med.a == '7-night medoids') & (med.b == 'random')].set_index('k')
mc = med[(med.measure == 'rmse') & (med.a == '7-night medoids') & (med.b == '7-night campaign')].set_index('k')
chk('4.4: medoids vs random mean diff range', '0.01-0.11', rng([-mr.loc[k].mean_diff for k in K]))
chk('4.4: campaign beats medoids every city; diff', '0,0,0,0; 0.08-0.11', f"{','.join(str(int(mc.loc[k].a_wins)) for k in K)}; {rng(mc.loc[K].mean_diff)}")
st = pd.read_csv(f'{V11}/table_secondary_tests.csv') if 'same-season history' in open(f'{V11}/table_secondary_tests.csv').read() else None
hs = st[(st.iloc[:, 0] == 'rmse') & (st.a == 'same-season history') & (st.b == '7-night campaign')].set_index('k') if st is not None else None
if hs is not None:
    chk('4.4: week better than history (cities of 7), range', '2-4', f"{int(min(hs.loc[k].n_cities - hs.loc[k].a_wins for k in K))}-{int(max(hs.loc[k].n_cities - hs.loc[k].a_wins for k in K))}")
    chk('4.4: history vs week |mean diff| max; p min', '0.013; 0.45', f"{r3(hs.loc[K].mean_diff.abs().max())}; {hs.loc[K].sign_p.min():.2f}")
# ======================= 4.5 campaign
chk('4.5: all-candidate week has fewer logger-nights than 20 x 30 (cities)', '7', str(sum(N[c] * 7 < 600 for c in EU)))
chk('4.5: 10 loggers 1->30 calibrated; all', '0.84->0.81; 0.72->0.55', f"{r2(b8.loc[('10', 1), 'calibrated'])}->{r2(b8.loc[('10', 30), 'calibrated'])}; {r2(b8.loc[('all', 1), 'calibrated'])}->{r2(b8.loc[('all', 30), 'calibrated'])}")
chk('4.5: 10 loggers site choice 1, 30', '0.86, 0.86', f"{r2(b8.loc[('10', 1), 'site_choice'])}, {r2(b8.loc[('10', 30), 'site_choice'])}")
gp = f2[(f2.source == 'partial_campaign_20') & (f2.rule == 'pattern_spread')]; gpr = gp[gp.comparator.str.startswith('random')].set_index('k'); gpc = gp[gp.comparator.str.startswith('7-night')].set_index('k')
chk('4.5: partial20 vs random k4-16', '8,7,7; 0.87-0.91', f"{','.join(str(int(gpr.loc[k].n_better)) for k in [4, 8, 16])}; {rng(gpr.loc[[4, 8, 16]].median_ratio)}")
chk('4.5: partial20 vs campaign % higher', '27-43', f"{pct(100 * (gpc.median_ratio.min() - 1))}-{pct(100 * (gpc.median_ratio.max() - 1))}")
var = {c: json.load(open(f'{R}/explanation/c1_variance_{c}.json')) for c in EU}
key = [k for k in var['Basel'] if 'static' in k][0]
chk('4.5: static share min (city), max (city)', '43 (Birmingham), 78 (Basel)', f"{pct(100 * min(v[key] for v in var.values()))} ({min(var, key=lambda c: var[c][key])}), {pct(100 * max(v[key] for v in var.values()))} ({max(var, key=lambda c: var[c][key])})")
c1 = ST('C1')
for s, cl in [('campaign_7', '0.80-0.96'), ('campaign_1', '0.68-0.90'), ('campaign_30', '0.92-0.99'), ('earlier_summer', '0.86-0.99')]:
    chk(f'4.5: C1 {s}', cl, rng(c1[(c1.source == s) & c1.city.isin(EU)].spearman))
chk('4.5: earlier-summer cities', '7', str(c1[(c1.source == 'earlier_summer') & c1.city.isin(EU)].city.nunique()))
c3 = ST('C3').set_index('city')
chk('4.5: cloud rho range', '-0.48--0.74', f"{r2(c3.rho_cloud.max())}-{r2(c3.rho_cloud.min())}")
wcity = c3[c3.rho_wind <= -0.4].index.tolist(); chk('4.5: wind cities (n)', '3', str(len(wcity)))
chk('4.5: wind rho range', '-0.48--0.63', f"{r2(c3.loc[wcity].rho_wind.max())}-{r2(c3.loc[wcity].rho_wind.min())}")
cm = c3[[f'calm_minus_even_k{k}' for k in K]]
better = cm[(cm < 0).all(axis=1)]; worse = cm[(cm > 0).all(axis=1)]
chk('4.5: calm better cities; range', '4; 0.01-0.06', f"{len(better)}; {rng(-better.values.ravel())}")
chk('4.5: calm worse cities; range', '4; 0.04-0.14', f"{len(worse)}; {rng(worse.values.ravel())}")
# ======================= 4.6 left-out district
chk('4.6: P4 counts k2-8 (free better)', '3,6,7', ','.join(str(int(P(P4, k, 'n_better'))) for k in [2, 4, 8]))
chk('4.6: P4 k8 means; p; Wilcoxon', '0.94 vs 1.06; 0.18; 0.16', f"{r2(P(P4, 8, 'mean_a'))} vs {r2(P(P4, 8, 'mean_b'))}; {P(P4, 8, 'p_sign'):.2f}; {P(P4, 8, 'p_wilcoxon'):.2f}")
from scipy.stats import binomtest, wilcoxon as _wil
LDr = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/ldo/ldo_*.csv')]); LDm = LDr.groupby(['city', 'design', 'source', 'k']).rmse.mean()
NB = LDr[LDr.design == 'campaign_greedy_idw'].groupby(['city', 'k']).block.nunique(); ok6 = [c for c in EU if NB.get((c, 16), 0) == 5]
a6 = np.array([LDm[(c, 'map_based', chs[(chs.city == c) & (chs.k == 16)].chosen.iloc[0], 16)] for c in ok6]); b6 = np.array([LDm[(c, 'campaign_greedy_idw', 'campaign_7', 16)] for c in ok6]); d6 = a6 - b6
chk('4.6/Tab4: P4 k16 six cities', '6: 5/1 0.95 vs 1.05 0.90 0.22 0.094', f"{len(ok6)}: {int((d6 < 0).sum())}/{int((d6 > 0).sum())} {r2(a6.mean())} vs {r2(b6.mean())} {r2(np.median(a6 / b6))} {binomtest(int((d6 < 0).sum()), len(d6)).pvalue:.2f} {_wil(d6).pvalue:.3f}")
chk('Tab4 note: P4 k16 nine cities; p', '8/1; 0.039', f"{int(P(P4, 16, 'n_better'))}/{int(P(P4, 16, 'n_worse'))}; {P(P4, 16, 'p_sign'):.3f}")
# 31 Dec 2026: campaign vs free-map design at the candidates (P2) and inside the left-out block (P4), per city and k, Europe and US (exploratory, descriptive)
_b = ST('bootstrap_all'); _p2 = _b[_b.contrast == 'P2'].set_index(['city', 'k']); _p4 = _b[_b.contrast == 'P4'].set_index(['city', 'k'])
_keys = [x for x in _p4.index if x in _p2.index]
_won_all = sum(_p2.loc[x, 'diff'] > 0 for x in _keys); _won_blk = sum(_p4.loc[x, 'diff'] > 0 for x in _keys)
_dec = sum(_p4.loc[x, 'comparator'] / _p4.loc[x, 'design'] > _p2.loc[x, 'comparator'] / _p2.loc[x, 'design'] for x in _keys)
chk('abs/4.6: campaign wins at candidates; in block; advantage smaller in block (of n)', '40; 14; 41 (41)', f"{_won_all}; {_won_blk}; {_dec} ({len(_keys)})")
chk('3.6: cities with <5 blocks at k16', 'Amsterdam,Birmingham,NoviSad', ','.join(c for c in EU if NB.get((c, 16), 0) < 5))
f3 = ST('F3')
def f3r(src): g = f3[(f3.source == src) & (f3.comparator == 'random') & (f3.design != 'campaign_greedy_idw')].set_index('k'); return g
g = f3r('free_regression'); chk('4.6: free_regression vs random', '7-9; 0.79-0.85', f"{int(g.n_better.min())}-{int(g.n_better.max())}; {rng(g.median_ratio)}")
g = f3r('fused'); chk('4.6: fused vs random', '7-8; 0.80-0.87', f"{int(g.n_better.min())}-{int(g.n_better.max())}; {rng(g.median_ratio)}")
g = f3r('campaign_7_extended'); chk('4.6: campaign extended vs random', '7-8', f"{int(g.n_better.min())}-{int(g.n_better.max())}")
# ======================= 4.7 sensors / warm
chk('4.7: random EU; US', '5-20; 23, 16', f"{int(c5.loc[EU].k_random.min())}-{int(c5.loc[EU].k_random.max())}; {int(c5.loc['Madison'].k_random)}, {int(c5.loc['TwinCities'].k_random)}")
chk('4.7: campaign IDW EU; US', '2-4; 7, 6', f"{int(c5.loc[EU].k_campaign7_idw.min())}-{int(c5.loc[EU].k_campaign7_idw.max())}; {int(c5.loc['Madison'].k_campaign7_idw)}, {int(c5.loc['TwinCities'].k_campaign7_idw)}")
chk('4.7: offsets EU; US', '2-2; 4, 3', f"{int(c5.loc[EU].k_campaign7_offsets.min())}-{int(c5.loc[EU].k_campaign7_offsets.max())}; {int(c5.loc['Madison'].k_campaign7_offsets)}, {int(c5.loc['TwinCities'].k_campaign7_offsets)}")
fr = c5.loc[EU].k_free_fused_mapbased; chk('4.7: free EU reached', '7 cities 2-6', f"{int(fr.notna().sum())} cities {int(fr.min())}-{int(fr.max())}")
def wm(fam, src, sit, rec, col): return D[(D.family == fam) & (D.source == src) & (D.siting == sit) & (D.recon == rec) & (D.k == 8) & D.city.isin(EU)][col].mean()
FRD = pd.concat([D[(D.family == 'A3') & (D.source == r.chosen) & (D.siting == 'pattern_spread') & (D.recon == 'pattern') & (D.k == 8) & (D.city == r.city)] for _, r in chs[chs.k == 8].iterrows()])
chk('4.7: free-map design (nested) warm %, tail', '47, 2.15', f"{pct(100 * FRD.warm_overlap.mean())}, {r2(FRD.tail_error.mean())}")
chk('4.7: warm overlap % (fused shown for reference)', '76, 58, 48, 47', ', '.join(pct(100 * wm(*a, 'warm_overlap')) for a in [('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own'), ('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw'), ('comparator', 'none', 'random', 'idw_warm50'), ('A3', 'fused', 'pattern_spread', 'pattern')]))
chk('4.7: tail error (first three)', '1.61, 2.17, 2.51', ', '.join(r2(wm(*a, 'tail_error')) for a in [('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own'), ('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw'), ('comparator', 'none', 'random', 'idw_warm50')]))
# ======================= 4.8 external / Table 6
for _, r in rep.iterrows():
    k8 = r.k8.split(' vs '); OUT.append(f"    info Tab6 {r.city} {r.headline[:3]}: holds {r.n_k_holding}/4, k8 {r2(float(k8[0]))} vs {r2(float(k8[1]))}")
claimT6 = {('Madison', 'H1'): '4 0.69 0.73', ('Madison', 'H2'): '4 0.73 0.81', ('Madison', 'H3'): '3 0.73 0.74', ('Madison', 'H4'): '4 0.69 0.90',
           ('TwinCities', 'H1'): '4 0.74 0.90', ('TwinCities', 'H2'): '4 0.78 0.87', ('TwinCities', 'H3'): '3 0.90 0.94', ('TwinCities', 'H4'): '4 0.74 0.90'}
for _, r in rep.iterrows():
    k8 = r.k8.split(' vs '); chk(f"Tab6: {r.city} {r.headline[:2]}", claimT6[(r.city, r.headline[:2])], f"{r.n_k_holding} {r2(float(k8[0]))} {r2(float(k8[1]))}")
h3 = rep[rep.headline.str.startswith('H3')].set_index('city'); OUT.append(f"    info H3 holds_at_k: {h3.holds_at_k.to_dict()}")
chk('4.8: Madison P1 k8', '0.73 vs 0.99', f"{r2(EXT['Madison']['P1_free_vs_random_idw']['8'][0])} vs {r2(EXT['Madison']['P1_free_vs_random_idw']['8'][1])}")
chk('4.8: TC P1 k8', '0.90 vs 0.98', f"{r2(EXT['TwinCities']['P1_free_vs_random_idw']['8'][0])} vs {r2(EXT['TwinCities']['P1_free_vs_random_idw']['8'][1])}")
for c in US:
    p1u = EXT[c]['P1_free_vs_random_idw']; p4u = EXT[c]['P4_block_free_vs_campaign']
    chk(f'4.8: {c} P1 free<random at k', '4,8,16', ','.join(k for k in ['2', '4', '8', '16'] if p1u[k][0] < p1u[k][1]))
    chk(f'4.8: {c} P4 free<campaign at k', '4,8,16', ','.join(k for k in ['2', '4', '8', '16'] if p4u[k][0] < p4u[k][1]))
# ======================= 4.9 robustness, Table 5
bs = ST('bootstrap_all'); bs['grp'] = np.where(bs.city.isin(US), 'US', 'EU')
def bcount(ct, grp, k): g = bs[(bs.contrast == ct) & (bs.grp == grp) & (bs.k == k)]; return f"{int((g.excludes_zero & (g['diff'] < 0)).sum())}/{int((g.excludes_zero & (g['diff'] > 0)).sum())}"
claimB = {'P1': ['3/3', '6/3', '5/2', '3/3'], 'P2': ['0/9', '1/8', '0/8', '1/8'], 'P3': ['9/0', '8/1', '8/1', '7/1'], 'P4': ['2/6', '6/3', '5/2', '4/1']}
for ct in claimB:
    chk(f'Tab5/4.9: bootstrap {ct} EU', ' '.join(claimB[ct]), ' '.join(bcount(ct, 'EU', k) for k in K))
for ct, cl in [('P2', '0/2'), ('P3', '2/0')]:
    chk(f'4.9: bootstrap {ct} US all k', cl, cl if all(bcount(ct, 'US', k) == cl for k in K) else ' '.join(bcount(ct, 'US', k) for k in K))
for nm_, t, cl in [('P1', (P12, 'P1'), None), ('P2', (P12, 'P2'), None), ('P3', P3, None), ('P4', P4, None)]:
    rows = []
    for k in K:
        tt_ = t if not isinstance(t, tuple) else t[0][t[0].contrast == t[1]]; r = tt_[tt_.k == k].iloc[0]
        ps = '1.00' if r.p_sign > 0.995 else (f'{r.p_sign:.3f}' if r.p_sign < 0.1 else f'{r.p_sign:.2f}')
        pw = '1.00' if r.p_wilcoxon > 0.995 else (f'{r.p_wilcoxon:.3f}' if r.p_wilcoxon < 0.1 else f'{r.p_wilcoxon:.2f}')
        rows.append(f"{int(r.n_better)}/{int(r.n_worse)} {r2(r.mean_a)}v{r2(r.mean_b)} {r2(r.median_ratio)} {ps} {pw}")
    OUT.append(f'    Tab5 {nm_} recomputed: ' + ' | '.join(rows))
ss = pd.read_csv(f'{R}/sensitivity/source_sensitivity.csv')
m = ss.merge(ss[ss.source == ss.main][['city', 'family', 'main', 'siting', 'recon', 'k', 'rmse']], on=['city', 'family', 'main', 'siting', 'recon', 'k'], suffixes=('', '_m')); m = m[m.source != m.main]; m['d'] = m.rmse - m.rmse_m
chk('4.9: source sens mean abs', '0.06', r2(m.d.abs().mean())); chk('4.9: per-alternative mean change', '-0.01--+0.01', f"{r2(m.groupby('source').d.mean().min())}--+{r2(m.groupby('source').d.mean().max())}")
b3 = ST('B3'); bb = b3[b3.variable == 'built_share_500m'].set_index('city').cand_mean_minus_domain_mean_sd
big = bb[bb.index.isin(EU) & (bb > 0.5)]
chk('4.9: built share >0.5 SD cities (EU); range', '7; 0.86-1.57', f"{len(big)}; {rng(big)}")
OUT.append(f"    info: built share Birmingham {r2(bb['Birmingham'])}, Turku {r2(bb['Turku'])}")
b2 = bs[(bs.contrast == 'P2') & (bs.grp == 'EU') & bs.excludes_zero]
chk('4.9: P2 boot free better (city@k)', 'Birmingham@4,Birmingham@16', ','.join(f'{r.city}@{r.k}' for _, r in b2[b2['diff'] < 0].iterrows()))
chk('4.9: Madison, TC built', '1.01, 0.12', f"{r2(EXT['Madison']['B3_candidates_minus_domain_sd']['built_share_500m'])}, {r2(EXT['TwinCities']['B3_candidates_minus_domain_sd']['built_share_500m'])}")
el = b3[b3.variable == 'elevation_rel_city_m'].set_index('city').span_5_95; low = el[el.index.isin(EU) & (el < 0.8)]
chk('4.9: elevation span <0.8 cities; %', 'Basel,Bern,Biel; 56-70', f"{','.join(low.index)}; {pct(100 * low.min())}-{pct(100 * low.max())}")
# ======================= discussion extras
c1c = c1[(c1.source == 'campaign_7')].set_index('city'); OUT.append(f"    info: Birmingham campaign_7 pattern RMSE {c1c.loc['Birmingham', 'rmse_K']:.3f} (max over EU: {c1c.loc[EU].rmse_K.idxmax()})")
chk('5.2: Birmingham largest campaign-test pattern RMSE', 'Birmingham', c1c.loc[EU].rmse_K.idxmax())
chk('5.1: Zurich noise floor max RMSD', '2.7', f"{gz.rmsd_K.max():.1f}")
chk('5.4: break-even >=0.25 in cities (n of 9, excl. Birmingham)', '8', str(sum(1 for c in EU if c != 'Birmingham' and all((str(be.loc[c, k]) == '>0.5') or (re.match(r'^[0-9.]+$', str(be.loc[c, k])) and float(be.loc[c, k]) >= 0.25) for k in K))))
def holm_ok(ps):
    o = np.argsort(ps); keep = np.zeros(len(ps), bool)
    for i, j in enumerate(o):
        if ps[j] <= 0.05 / (len(ps) - i): keep[j] = True
        else: break
    return ','.join(str(K[j]) for j in range(len(ps)) if keep[j]) or 'none'
P4six = {'p_sign': binomtest(int((d6 < 0).sum()), len(d6)).pvalue, 'p_wilcoxon': _wil(d6).pvalue}   # P4 at k = 16 is reported for the six all-block cities
hol = {f'{c}-{t}': holm_ok([P((P12, c), k, col) if c in ('P1', 'P2') else (P4six[col] if (c == 'P4' and k == 16) else P({'P3': P3, 'P4': P4}[c], k, col)) for k in K]) for c in ['P1', 'P2', 'P3', 'P4'] for t, col in [('s', 'p_sign'), ('w', 'p_wilcoxon')]}
chk('3.9: Holm over k (sign/Wilcoxon)', 'P1 none/none; P2 2,8/2,4,8,16; P3 2/2; P4 none/none', '; '.join(f"{c} {hol[c + '-s']}/{hol[c + '-w']}" for c in ['P1', 'P2', 'P3', 'P4']))
AU = f'{R}/audit'; h1 = pd.read_csv(f'{AU}/H01_all.csv'); h1 = h1[h1.city.isin(EU)].dropna(); from scipy.stats import spearmanr as _sp
chk('4.10: H01 n combos; rho k4-16; rho k2', '53; 0.69-0.83; 0.30', f"{len(h1[h1.k == 2])}; {rng([_sp(h1[h1.k == k].spearman, h1[h1.k == k].skill).correlation for k in [4, 8, 16]])}; {r2(_sp(h1[h1.k == 2].spearman, h1[h1.k == 2].skill).correlation)}")
chk('4.10: H01 pos skill >=0.6 range; <0.6 max', '81-93; 46', f"{rng([100 * (h1[(h1.k == k) & (h1.spearman >= 0.6)].skill > 0).mean() for k in K], pct)}; {pct(max(100 * (h1[(h1.k == k) & (h1.spearman < 0.6)].skill > 0).mean() for k in K))}")
chk('4.10: H01 contrast covered |rho| max', '<0.25', '<0.25' if max(abs(_sp(h1[h1.k == k].contrast_recovered, h1[h1.k == k].skill).correlation) for k in K) < 0.25 else 'no')
h2 = pd.read_csv(f'{AU}/H02_all.csv'); h2 = h2[h2.city.isin(EU)].groupby('case').median(numeric_only=True)
chk('4.10: H02 I ratio fused k2; zero-amp random, spread', '18; 31, 0', f"{pct(h2.loc['fused_k2', 'I_spread'] / h2.loc['fused_k2', 'I_random_median'])}; {pct(100 * h2.loc['fused_k2', 'zero_amp_random'])}, {pct(100 * h2.loc['fused_k2', 'zero_amp_spread'])}")
h8 = pd.read_csv(f'{AU}/H08_all.csv'); h8 = h8[h8.city.isin(EU)].groupby('k').median(numeric_only=True)
chk('4.10: H08 Jaccard; random; CV%', '0.17-0.54; 0.04-0.27; 8-10', f"{rng(h8.jaccard_mean)}; {rng(h8.jaccard_random)}; {rng(100 * h8.error_cv, pct)}")
a5 = pd.read_csv(f'{AU}/A05_availability.csv'); chk('3.6: availability min > 99%', 'True', str(a5[['free', 'random', 'campaign']].min().min() > 0.99))
# ======================= addendum 8 (retrospective checks)
LS = pd.read_csv(f'{R}/leakage/leakage_summary.csv'); CS = pd.read_csv(f'{R}/leakage/coldstart.csv')
chk('A8 L1: leakage all passed, controls detect, cold start', 'True', str(bool(LS.all_passed.all() and LS.controls_detect.all() and CS.passed.all() and LS.cities.min() == 11)))
QS = pd.read_csv(f'{R}/qr_modal/qrm_summary.csv'); qm = QS[(QS.group == 'Europe') & (QS.reconstruction == 'modal') & (QS.placement == 'QR (native POD)')].set_index('k')
chk('A8 Q1: QR modal worse than random (cities) range', '6-8', f"{int(qm.worse_than_random.min())}-{int(qm.worse_than_random.max())}")
HCt = pd.read_csv(f'{R}/historical/hist_contrasts.csv')
h1 = HCt[HCt.contrast == 'P1']; h2 = HCt[HCt.contrast == 'P2']
chk('A8 M1: hist P1 better range; p min', '4-7; 0.18', f"{int(h1.n_better.min())}-{int(h1.n_better.max())}; {h1.p_sign.min():.2f}")
chk('A8 M1: hist P2 campaign better (cities) range', '8-9', f"{int(h2.n_worse.min())}-{int(h2.n_worse.max())}")
EBs = pd.read_csv(f'{R}/equal_budget/eb_summary.csv'); eb = EBs[EBs.group == 'Europe']
chk('A8 E1: 140 more loggers better k2,4,8; 280 cities and wins', '9,8,8; 4: 4,4,4,4', f"{','.join(str(int(v)) for v in eb[eb.budget == 140].sort_values('k').cities_more_loggers_better)}; {int(eb[eb.budget == 280].cities.max())}: {','.join(str(int(v)) for v in eb[eb.budget == 280].sort_values('k').cities_more_loggers_better)}")
chk('A8 E1: placement and calibration larger with more loggers (all rows)', 'True', str(bool(((eb.placement_more_loggers > eb.placement_more_nights) & (eb.calibration_more_loggers > eb.calibration_more_nights)).all())))
chk('A8 E1: measured nearly equal (max |diff| < min overall diff)', 'True', str(bool((eb.measured_more_loggers - eb.measured_more_nights).abs().max() < (eb.err_more_nights - eb.err_more_loggers).min())))
DMs = pd.read_csv(f'{R}/durability/dur_city_means.csv'); l1 = DMs[(DMs.universe == 'per lag') & (DMs.lag == 1) & DMs.city.isin(EU)]
chk('A8 C1: EU lag-1 median retained range (cities)', '6; 99-106', f"{l1.city.nunique()}; {pct(l1.groupby('k').retained_pct.median().min())}-{pct(l1.groupby('k').retained_pct.median().max())}")
chk('A8 C1: Zurich retained range', '57-69', rng(DMs[(DMs.city == 'Zurich')].retained_pct, pct))
chk('A8 C1: Madison per-lag retained range', '71-123', rng(DMs[(DMs.city == 'Madison') & (DMs.universe == 'per lag')].retained_pct, pct))
chk('A8 C1: transfer always lowers error', 'True', str(bool((DMs.G_transfer > 0).all())))
chk('4.10: skill>0 below 0.6 by k', '46, 38, 15, 0', ', '.join(pct(100 * (h1x[(h1x.k == k) & (h1x.spearman < 0.6)].skill > 0).mean()) for k in K)) if (h1x := pd.read_csv(f'{R}/audit/H01_all.csv').query('city in @EU').dropna()) is not None else None
# ======================= addendum 9 and revised text (20 Dec)
chk('abs: P2 Wilcoxon max p', '0.008', f"{P12[P12.contrast == 'P2'].p_wilcoxon.max():.3f}")
chk('5.3: P4 Europe sign p min', '0.18', f"{min(P(P4, k, 'p_sign') for k in [4, 8]):.2f}")
NC = pd.read_csv(f'{R}/nested/P1_choices_nested.csv')
chk('5.1: nested choices changed', '14 of 36', f"{int(NC.changed.sum())} of {len(NC)}")
chk('4.2: Landsat k2; fused k8 (cities)', '7; 8', f"{int(((NC.k == 2) & (NC.chosen == 'landsat_day')).sum())}; {int(((NC.k == 8) & (NC.chosen == 'fused')).sum())}")
HCh = pd.read_csv(f'{R}/historical/hist_choices.csv')
fam = lambda x: str(x).split('|')[0] if '|' in str(x) else str(x)
HCh = HCh[HCh.city.isin(EU)]; famc = HCh.chosen_hist.str.replace(r'_(prior|hist)$', '', regex=True) != HCh.chosen_main
chk('5.1: historical family changes (Europe)', '14 of 36', f"{int(famc.sum())} of {len(HCh)}")
DV = pd.read_csv(f'{R}/durability/dur_variability.csv'); dv1 = DV[(DV.lag == 1) & (DV.universe == 'per lag')]
g4 = dv1[dv1.city.isin(['Amsterdam', 'Bern', 'Freiburg', 'Turku'])]
chk('4.4: AMS/BER/FRE/TUR lag-1 retained; CI incl 100', '93-134; True', f"{rng(g4.retained_pct, pct)}; {bool(((g4.retained_lo <= 100) & (g4.retained_hi >= 100)).all())}")
bs = dv1[dv1.city == 'Basel']; zu = dv1[dv1.city == 'Zurich']; tc = dv1[dv1.city == 'TwinCities']
chk('4.4: Basel lag-1 retained; CI', '85-88; 77-95', f"{rng(bs.retained_pct, pct)}; {pct(bs.retained_lo.min())}-{pct(bs.retained_hi.max())}")
chk('4.4: Zurich lag-1 retained; CI', '57-69; 29-111', f"{rng(zu.retained_pct, pct)}; {pct(zu.retained_lo.min())}-{pct(zu.retained_hi.max())}")
chk('4.4: Twin Cities lag-1 retained', '104-112', rng(tc.retained_pct, pct))
md = DV[(DV.city == 'Madison') & (DV.universe == 'per lag')]
dv2 = DV[(DV.lag == 2) & (DV.universe == 'per lag')]
chk('4.4: lag-2 retained Basel; Turku', '74-80; 117-130', f"{rng(dv2[dv2.city == 'Basel'].retained_pct, pct)}; {rng(dv2[dv2.city == 'Turku'].retained_pct, pct)}")
chk('4.4: only Madison has lags > 2', 'True', str(set(DV[DV.lag > 2].city) == {'Madison'}))
chk('4.4: Madison per-lag retained lags 1-6', '71-123', rng(md.retained_pct, pct))
chk('4.4: mean transfer gain > 0 every row', 'True', str(bool((DV.G_transfer_mean > 0).all())))
# 23 Dec 2026: count the main (per-lag) analysis only; the Madison fixed-candidate rows reuse the same campaigns and are reported separately (Table S18)
DVp = DV[DV.universe == 'per lag']; DVf = DV[DV.universe != 'per lag']
chk('4.4: positive campaign transfers, main analysis; exceptions; all in Madison', '476 of 480; 4; True', f"{int(DVp.transfer_positive_campaigns.sum())} of {int(DVp.campaigns.sum())}; {int(DVp.campaigns.sum() - DVp.transfer_positive_campaigns.sum())}; {bool((DVp[DVp.city != 'Madison'].transfer_positive_campaigns == DVp[DVp.city != 'Madison'].campaigns).all())}")
chk('S18: Madison fixed-candidate check', '187 of 192; Madison', f"{int(DVf.transfer_positive_campaigns.sum())} of {int(DVf.campaigns.sum())}; {','.join(sorted(DVf.city.unique()))}")
QH1 = pd.read_csv(f'{R}/qr_modal/qrm_hyperparameters.csv') if os.path.exists(f'{R}/qr_modal/qrm_hyperparameters.csv') else None
Q2 = pd.read_csv(f'{R}/qr_modal2/q2_summary.csv'); Q2H = pd.read_csv(f'{R}/qr_modal2/q2_hyperparameters.csv')
qw = Q2[(Q2.group == 'Europe') & (Q2.placement == 'QR (native POD)')]
chk('4.3: QR worse than random, wide; rank k-1', '6-8; 7-9', f"{int(qw[qw.variant == 'wide'].worse_than_random.min())}-{int(qw[qw.variant == 'wide'].worse_than_random.max())}; {int(qw[qw.variant == 'wide_rank_k_minus_1'].worse_than_random.min())}-{int(qw[qw.variant == 'wide_rank_k_minus_1'].worse_than_random.max())}")
chk('4.3/S19: largest lambda share, wide grid (max %)', '1.1', f"{100 * Q2H[Q2H.variant == 'wide'].lambda_max_share.max():.1f}")
if QH1 is not None:
    chk('4.3: largest lambda share, addendum 8 grid (min-max %)', '33-85', rng(100 * QH1.lambda_at_max_share, pct))
TS = pd.read_csv(f'{R}/leakage2/target_summary.csv'); CA = pd.read_csv(f'{R}/leakage2/cold_all.csv')
chk('4.9/S20: proper flagged 0, leaky flagged 100', 'True', str(bool((TS[~TS.leaky_control].flagged_share == 0).all() and (TS[TS.leaky_control].flagged_share == 1).all() and (TS.configurations == 44).all())))
chk('4.9/S20: cold start all passed, leaky detected (9 cities x 3)', 'True; 27', f"{bool(CA.passed.all() and CA.control_detects.all())}; {len(CA)}")
# 31 Dec 2026: settings addendum 10 (results/v13/addendum10, code/68_addendum10.py)
A10 = f'{R}/addendum10'
Z1 = pd.read_csv(f'{A10}/E1_summary.csv'); ze = lambda con: Z1[(Z1.set == 'Europe') & (Z1.contrast == con)].sort_values('k')
chk('4.2/abs: climate-zone strata beat random, Europe (k=2..16)', '7, 6, 5, 6', ', '.join(str(int(v)) for v in ze('Z1').n_better))
chk('4.2: climate-zone strata vs random, median ratios; min sign p', '0.89-0.99; 0.18', f"{rng(ze('Z1').median_ratio)}; {r2(ze('Z1').p_sign.min())}")
chk('4.2: climate-zone strata beat free-map design (map-based)', '3, 2, 4, 5', ', '.join(str(int(v)) for v in ze('Z2').n_better))
chk('4.2: campaign beat climate-zone strata; max sign p', '9, 9, 9, 8; 0.039', f"{', '.join(str(int(v)) for v in ze('Z3').n_worse)}; {r3(ze('Z3').p_sign.max())}")
zu3 = Z1[(Z1.set.isin(['Madison', 'TwinCities'])) & (Z1.contrast == 'Z3')]
chk('4.2: campaign beat climate-zone strata in both US cities at every size', 'True; 8', f"{bool((zu3.n_worse == 1).all())}; {len(zu3)}")
ZJ = json.load(open(f'{A10}/E4_zurich.json')); big = [q for q in ZJ['colocated_pairs'] if abs(q['mean_diff_K']) >= 1.5]
shared = pd.Series([x for q in big for x in q['pair'].split('|')]).value_counts()
chk('4.4: Zurich pairs >= 1.5 K; of them sharing one station; those pairs all same type', '4; 3; True', f"{len(big)}; {int(shared.iloc[0])}; {all(q['same_type'] for q in big if shared.index[0] in q['pair'])}")
wt = [v[f'within_{t}']['spearman'] for v in ZJ['agreement'].values() for t in ZJ['types_order']]
chk('5.2: type mean difference; MW p; type share %; within-type Spearman range', '0.19; 0.18; 1; -0.27-0.29', f"{r2(abs(ZJ['mean_difference_K']))}; {r2(ZJ['mannwhitney_p'])}; {pct(100 * ZJ['type_share_of_pattern_variance'])}; {rng(wt)}")
WC = pd.read_csv(f'{A10}/E4_weather_corr.csv'); wc = lambda y, x, col='spearman': WC[(WC.y == y) & (WC.x == x)][col].iloc[0]
chk('4.5/abs: static share, offset gain vs test wind (rho; p)', '-0.73, -0.84; 0.011, 0.001', f"{r2(wc('static_share', 'wind_test'))}, {r2(wc('offset_gain_k8', 'wind_test'))}; {r3(wc('static_share', 'wind_test', 'p'))}, {r3(wc('offset_gain_k8', 'wind_test', 'p'))}")
chk('4.5: static share, offset gain vs test cloud (rho)', '-0.40, -0.09', f"{r2(wc('static_share', 'cloud_test'))}, {r2(wc('offset_gain_k8', 'cloud_test'))}")
WW = pd.read_csv(f'{A10}/E4_weather.csv').set_index('city')
chk('4.5: Birmingham windiest, cloudiest test; smallest static share; only negative offset gain', 'True; True; True; True',
    f"{WW.wind_test.idxmax() == 'Birmingham'}; {WW.cloud_test.idxmax() == 'Birmingham'}; {WW.static_share.idxmin() == 'Birmingham'}; {list(WW[WW.offset_gain_k8 < 0].index) == ['Birmingham']}")
E2 = {c: json.load(open(f'{A10}/E2_{c}.json')) for c in EU + ['Madison', 'TwinCities']}
nc = lambda c, x: E2[c]['need_cal'][x]['0.2']
chk('4.8/5.5: campaign+offsets vs calibrated network, Europe; Madison; Twin Cities', '2-6; 9; 7', f"{min(nc(c, 'campaign7_offsets') for c in EU)}-{max(nc(c, 'campaign7_offsets') for c in EU)}; {nc('Madison', 'campaign7_offsets')}; {nc('TwinCities', 'campaign7_offsets')}")
chk('4.8: random reaches calibrated tolerance; free design reaches it', 'Birmingham; Amsterdam, Birmingham, Madison', f"{', '.join(c for c in E2 if nc(c, 'random') is not None)}; {', '.join(c for c in E2 if nc(c, 'free_fused_mapbased') is not None)}")
chk('Tab2: calibrated column (Zurich, Basel, Turku, Bern, Freiburg, Biel, Novi Sad, Amsterdam, Birmingham, Madison, Twin Cities)', '3, 6, 4, 4, 3, 5, 5, 2, 2, 9, 7',
    ', '.join(str(nc(c, 'campaign7_offsets')) for c in ['Zurich', 'Basel', 'Turku', 'Bern', 'Freiburg', 'Biel', 'NoviSad', 'Amsterdam', 'Birmingham', 'Madison', 'TwinCities']))
chk('6: calibrated-network range, all cities; S23 Birmingham calibrated > IDW', '2-9; True', f"{min(nc(c, 'campaign7_offsets') for c in E2)}-{max(nc(c, 'campaign7_offsets') for c in E2)}; {E2['Birmingham']['full_cal'] > E2['Birmingham']['full_idw']}")
E3 = pd.read_csv(f'{A10}/E3_summary.csv'); e7 = lambda con: E3[(E3.set == 'seven') & (E3.contrast == con)].sort_values('k')
chk('4.9: without Zurich/Turku, free beat random; min sign p; Wilcoxon k=8', '4, 6, 6, 5; 0.125; 0.047', f"{', '.join(str(int(v)) for v in e7('P1').n_better)}; {r3(e7('P1').p_sign.min())}; {r3(e7('P1').set_index('k').p_wilcoxon[8])}")
chk('4.9: without Zurich/Turku, campaign beat free; calibration paid', '7, 6, 7, 6; 7, 6, 6, 6', f"{', '.join(str(int(v)) for v in e7('P2').n_worse)}; {', '.join(str(int(v)) for v in e7('P3').n_better)}")
chk('4.9/5.4: without Zurich/Turku, P4 free beat campaign; k=16 cities; p at k=8', '2, 6, 7, 4; 4; 0.016', f"{', '.join(str(int(v)) for v in e7('P4').n_better)}; {int(e7('P4').set_index('k').n_cities[16])}; {r3(e7('P4').set_index('k').p_sign[8])}")
# 31 Dec 2026: settings addendum 11 (post hoc record) and the remaining addendum 10 outputs
A11 = f'{R}/addendum11'
H1 = pd.read_csv(f'{A11}/H1_summary.csv'); h1 = lambda g: H1[H1.group == g].sort_values('k')
chk('4.2: same offsets, campaign sites beat climate-zone strata, Europe; US; Europe median ratio range', '7, 8, 8, 9; 2, 2, 2, 2; 1.07-1.11',
    f"{', '.join(str(int(v)) for v in h1('Europe').campaign_better)}; {', '.join(str(int(v)) for v in h1('US').campaign_better)}; {rng(h1('Europe').median_ratio_lcz_to_campaign)}")
H2 = pd.read_csv(f'{A11}/H2_wind_loo.csv')
def loo(y):
    r = H2[(H2.y == y) & (H2.left_out != 'none')]; return f"{r2(r[r.left_out == 'Birmingham'].spearman.iloc[0])}; {r2(r.spearman.min())} to {r2(r.spearman.max())}"
chk('4.5: offset gain vs wind, without Birmingham; leave-one-out range', '-0.78; -0.93 to -0.78', loo('offset_gain_k8'))
chk('4.5: static share vs wind, without Birmingham; leave-one-out range', '-0.64; -0.83 to -0.64', loo('static_share'))
T2c = pd.read_csv(f'{A10}/E2_summary.csv'); tc = {t: T2c[T2c.tol == t].cal_k_campaign7_offsets for t in (0.1, 0.2, 0.3)}
chk('4.8/S23: campaign+offsets vs calibrated network, medians at 10/20/30%; ranges', '9, 4, 3; 2-17, 2-9, 2-5',
    f"{', '.join(f'{tc[t].median():.0f}' for t in (0.1, 0.2, 0.3))}; {', '.join(f'{tc[t].min():.0f}-{tc[t].max():.0f}' for t in (0.1, 0.2, 0.3))}")
chk('4.9: without Zurich/Turku, campaign beat free in comparisons', '26 of 28', f"{int(e7('P2').n_worse.sum())} of {int(e7('P2').n_cities.sum())}")
pp = ST('P1_P2'); pp2 = pp[pp.contrast == 'P2'].set_index('k')
chk('abs/CL: P2 sign test p at 2 and 8; at 4 and 16 (nine cities)', '0.004; 0.039', f"{r3(max(pp2.p_sign[2], pp2.p_sign[8]))}; {r3(max(pp2.p_sign[4], pp2.p_sign[16]))}")
os.makedirs(f'{R}/paper', exist_ok=True)
open(f'{R}/paper/number_check.txt', 'w').write('\n'.join(OUT) + f'\n\n{len(BAD)} mismatches of {sum(1 for o in OUT if o.startswith(("OK", "XX")))} checks\n' + '\n'.join(BAD) + '\n')
print('\n'.join(BAD) if BAD else 'no mismatches'); print(len(BAD), 'mismatches of', sum(1 for o in OUT if o.startswith(('OK', 'XX'))), 'checks')

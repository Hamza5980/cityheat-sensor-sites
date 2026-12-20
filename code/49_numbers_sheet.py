#!/usr/bin/env python3
"""49_numbers_sheet.py - compact sheet of the numbers the manuscript quotes, read only from results/v13.
Output: results/v13/paper/numbers_sheet.txt   Run: python3 code/49_numbers_sheet.py"""
import os, json, glob, numpy as np, pandas as pd
R = 'results/v13'; EU = ['Amsterdam','Basel','Bern','Biel','Birmingham','Freiburg','NoviSad','Turku','Zurich']; US = ['Madison','TwinCities']
out = []; P = lambda *a: out.append(' '.join(str(x) for x in a))
D = pd.concat([pd.read_csv(f'{R}/designs/designs_{c}.csv') for c in EU + US])
def get(c, fam, src, sit, rec, k):
    r = D[(D.city == c) & (D.family == fam) & (D.source == src) & (D.siting == sit) & (D.recon == rec) & (D.k == k)]
    return r.iloc[0] if len(r) else None
P('== cities: n, full-network idw error, test-night pattern SD')
ma = pd.read_csv(f'{R}/explanation/map_agreement.csv')
for c in EU + US:
    f = D[(D.city == c) & (D.family == 'reference')].iloc[0]
    g = ma[ma.city == c]; sd = g['pattern_sd_K'].iloc[0] if len(g) else np.nan
    P(c, int(f.k), round(f.rmse, 3), round(sd, 2) if sd == sd else '')
designs = [('random IDW', 'comparator', 'none', 'random', 'idw'), ('random +offsets7', 'comparator', 'none', 'random', 'idw_offset7'),
           ('random ridge7', 'comparator', 'none', 'random', 'ridge7'), ('camp7 greedy IDW', 'comparator', 'campaign_7', 'campaign_greedy_idw', 'idw'),
           ('camp7 greedy +offsets', 'comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own'),
           ('QR pivot IDW', 'B6', 'campaign_7', 'qr_pivot', 'idw'), ('QR pivot +offsets', 'B6', 'campaign_7', 'qr_pivot', 'idw_offset_own'), ('QR pivot map-based', 'B6', 'campaign_7', 'qr_pivot', 'pattern'),
           ('camp7 pattern spread mb', 'A3', 'campaign_7', 'pattern_spread', 'pattern'), ('camp7 matched mb', 'A3', 'campaign_7', 'campaign_matched_pattern', 'pattern'),
           ('camp7 random mb', 'A3', 'campaign_7', 'random', 'pattern'), ('camp30 spread mb', 'A3', 'campaign_30', 'pattern_spread', 'pattern'), ('camp1 spread mb', 'A3', 'campaign_1', 'pattern_spread', 'pattern'),
           ('partial20 spread mb', 'A3', 'partial_campaign_20', 'pattern_spread', 'pattern'), ('fused spread mb', 'A3', 'fused', 'pattern_spread', 'pattern'),
           ('fused random mb', 'A3', 'fused', 'random', 'pattern'), ('fused strata IDW', 'A1', 'fused', 'pattern_strata', 'idw'), ('lcreg strata IDW', 'A1', 'lc_regression', 'pattern_strata', 'idw'),
           ('landsat strata IDW', 'A1', 'landsat_day', 'pattern_strata', 'idw'), ('modis strata IDW', 'A1', 'modis_night', 'pattern_strata', 'idw')]
for grp, cities in (('EU mean', EU), ('US', US)):
    P(f'== {grp} rmse / mae / warm_overlap / tail_error by k')
    for name, *key in designs:
        for k in (2, 4, 8, 16):
            rows = [get(c, *key, k) for c in cities]; rows = [r for r in rows if r is not None]
            if not rows: continue
            f = lambda col: np.nanmean([r[col] for r in rows]) if any(pd.notna(r[col]) for r in rows) else np.nan
            vals = ' '.join(f'{r.rmse:.3f}' for r in rows) if grp == 'US' else ''
            P(f'{name:26s} k={k:2d} n={len(rows)} rmse={f("rmse"):.3f} mae={f("mae"):.3f} warm={f("warm_overlap"):.3f} tail={f("tail_error"):.3f} {vals}')
    # warm measures of random use idw_warm50
    for k in (2, 4, 8, 16):
        rows = [get(c, 'comparator', 'none', 'random', 'idw_warm50', k) for c in cities]; rows = [r for r in rows if r is not None]
        P(f'{"random IDW (warm50)":26s} k={k:2d} warm={np.nanmean([r.warm_overlap for r in rows]):.3f} tail={np.nanmean([r.tail_error for r in rows]):.3f}')
P('== C5 sensors needed (tol 0.1/0.2/0.3)'); c5 = pd.read_csv(f'{R}/stats/C5.csv')
for _, r in c5.iterrows(): P(r.city, r.tol, r.k_random, r.k_campaign7_idw, r.k_campaign7_offsets, r.k_free_fused_mapbased)
P('== F1 (better/worse, ratio) by source x rule'); f1 = pd.read_csv(f'{R}/stats/F1.csv')
for (s, ru), g in f1.groupby(['source', 'rule']): P(f'{s:16s} {ru:20s}', ' | '.join(f'k{int(r.k)} {int(r.n_better)}/{int(r.n_worse)} {r.median_ratio:.2f} p{r.p_sign:.3f}' for _, r in g.sort_values('k').iterrows()))
P('== F2'); f2 = pd.read_csv(f'{R}/stats/F2.csv')
for (s, ru, cmp), g in f2.groupby(['source', 'rule', 'comparator']): P(f'{s:20s} {ru:24s} vs {cmp[:12]:12s}', ' | '.join(f'k{int(r.k)} {int(r.n_better)}/{int(r.n_worse)} {r.median_ratio:.2f}' for _, r in g.sort_values('k').iterrows()))
P('== F3'); f3 = pd.read_csv(f'{R}/stats/F3.csv')
for (de, s, cmp), g in f3.groupby(['design', 'source', 'comparator']): P(f'{de:24s} {s:20s} vs {cmp[:12]:12s}', ' | '.join(f'k{int(r.k)} {int(r.n_better)}/{int(r.n_worse)} {r.median_ratio:.2f}' for _, r in g.sort_values('k').iterrows()))
for f in ('P1_P2', 'P3', 'P4', 'G4', 'C3', 'C1'):
    P(f'== {f}'); P(pd.read_csv(f'{R}/stats/{f}.csv').round(3).to_string(index=False))
P('== P1 choices'); P(pd.read_csv(f'{R}/stats/P1_choices.csv').groupby(['k', 'chosen']).size().to_string())
P('== C4'); c4 = pd.read_csv(f'{R}/stats/C4.csv'); P(c4.round(3).to_string(index=False))
P('== breakeven sd_e 0.1'); be = pd.read_csv(f'{R}/stats/breakeven.csv'); P(be[be.sd_e == 0.1].pivot(index='city', columns='k', values='breakeven_sd_b').to_string())
P('== B3 cand minus domain (SD) and span'); b3 = pd.read_csv(f'{R}/stats/B3.csv'); P(b3.pivot(index='city', columns='variable', values='cand_mean_minus_domain_mean_sd').round(2).to_string()); P(b3.pivot(index='city', columns='variable', values='span_5_95').round(2).to_string())
P('== B5 mean over EU at k=8'); b5 = pd.read_csv(f'{R}/stats/B5.csv'); P(b5[(b5.k == 8) & b5.city.isin(EU)].groupby(['loggers', 'nights'])[['site_choice', 'calibrated']].mean().round(3).unstack().to_string())
P('== B5 US k=8'); P(b5[(b5.k == 8) & b5.city.isin(US)].pivot_table(index=['city', 'loggers'], columns='nights', values='calibrated').round(3).to_string())
P('== noise floor'); nf = glob.glob(f'{R}/logger/noise_floor*.csv'); P(pd.read_csv(nf[0]).round(2).to_string(index=False) if nf else 'none')
P('== C1 variance'); 
for c in EU + US:
    j = json.load(open(f'{R}/explanation/c1_variance_{c}.json')); P(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in j.items() if not isinstance(v, (list, dict))})
P('== replication'); P(pd.read_csv(f'{R}/external/replication.csv').to_string(index=False))
P('== bootstrap excludes zero counts'); bs = pd.read_csv(f'{R}/stats/bootstrap_all.csv'); bs['grp'] = np.where(bs.city.isin(US), 'US', 'EU')
P(bs.assign(better=(bs.excludes_zero & (bs['diff'] < 0)).astype(int), worse=(bs.excludes_zero & (bs['diff'] > 0)).astype(int)).groupby(['contrast', 'grp', 'k'])[['better', 'worse']].sum().unstack('k').to_string())
P('== bootstrap P2/P3 ranges EU'); 
for ct in ('P2', 'P3'):
    g = bs[(bs.contrast == ct) & (bs.grp == 'EU')]; P(ct, g.groupby('k')['diff'].agg(['min', 'max']).round(3).to_string())
P('== source sensitivity'); ss = pd.read_csv(f'{R}/sensitivity/source_sensitivity.csv')
m = ss.merge(ss[ss.source == ss.main][['city', 'family', 'main', 'siting', 'recon', 'k', 'rmse']], on=['city', 'family', 'main', 'siting', 'recon', 'k'], suffixes=('', '_m')); m = m[m.source != m.main]; m['d'] = m.rmse - m.rmse_m
P(m.groupby('source')['d'].agg(['mean', 'min', 'max', 'size']).round(3).to_string()); P('abs mean diff overall', round(m.d.abs().mean(), 3), 'share |d|<0.1', round((m.d.abs() < 0.1).mean(), 3))
ext = json.load(open(f'{R}/external/external_descriptive.json')); P('== external descriptive keys', list(ext.keys())[:40])
for f in sorted(glob.glob(f'{R}/external/audit_*.json')):
    j = json.load(open(f)); P(os.path.basename(f), {k: v for k, v in j.items() if not isinstance(v, (list, dict))})
open(f'{R}/paper/numbers_sheet.txt', 'w').write('\n'.join(out) + '\n'); print(len(out), 'lines')

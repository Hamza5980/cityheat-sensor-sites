#!/usr/bin/env python3
"""50_supplement_tables.py - LaTeX tables (Tables S2-S8; Table S1, the map layers, is static in supplement/tab_S0_layers.tex) for the supplementary material, read only from results/v13.
Output: 'Paper - Building and Environment/supplement/tab_S*.tex'   Run: python3 code/50_supplement_tables.py"""
import os, numpy as np, pandas as pd
R = 'results/v13'; OUT = 'Paper - Building and Environment/supplement'
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']; US = ['Madison', 'TwinCities']
NM = {'NoviSad': 'Novi Sad', 'TwinCities': 'Twin Cities'}; nm = lambda c: NM.get(c, c)
SRC = {'lc_regression': 'Land-cover regression', 'free_regression': 'Satellite regression', 'landsat_day': 'Landsat day', 'modis_night': 'MODIS night',
       'ecostress_night': 'ECOSTRESS night', 'fused': 'Combined map', 'campaign_1': '1-night campaign', 'campaign_7': '7-night campaign', 'campaign_30': '30-night campaign',
       'partial_campaign_10': 'Partial campaign, 10 sites', 'partial_campaign_20': 'Partial campaign, 20 sites', 'partial_campaign_40': 'Partial campaign, 40 sites',
       'campaign_7_extended': '7-night campaign, extended'}
RULE = {'pattern_strata': 'strata', 'pattern_spread': 'spread', 'pattern_greedy_idw': 'greedy on pattern'}
def cell(r): return f"{int(r.n_better)}/{int(r.n_worse)} ({r.median_ratio:.2f})"
def write(name, body): open(os.path.join(OUT, name), 'w').write(body); print('wrote', name)
FIT = ('tab:S4', 'tab:S10')   # tables wider than the text block are scaled to the text width
def table(cap, label, head, rows, note, colspec):
    a, b = ("\\resizebox{\\textwidth}{!}{%\n", "%\n}") if label in FIT else ("", "")
    return (f"\\begin{{table}}[!htbp]\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\centering\\small\n{a}\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
            + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}" + b + "\n\n\\smallskip\\parbox{\\textwidth}{\\footnotesize " + note + "}\n\\end{table}\n")
K = [2, 4, 8, 16]; HK = ' & '.join(f'$k = {k}$' for k in K)
# S1: F1
f1 = pd.read_csv(f'{R}/stats/F1.csv'); rows = []
for s in ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused']:
    for ru in ['pattern_strata', 'pattern_spread', 'pattern_greedy_idw']:
        g = f1[(f1.source == s) & (f1.rule == ru)].set_index('k')
        rows.append(f"{SRC[s]}, {RULE[ru]} & " + ' & '.join(cell(g.loc[k]) for k in K))
write('tab_S1.tex', table('Family F1: siting from free maps for a plain IDW network, against random sites with plain IDW (nine European cities).', 'tab:S2',
      'Source and rule & ' + HK, rows, 'Cells: cities in which the rule had the lower / higher error than random sites, and the median over cities of the error ratio. ECOSTRESS: eight cities (Turku not covered). No comparison survives the planned Holm correction, which cannot be reached with nine cities; the families are descriptive.', 'l' + 'c' * 4))
# S2: F2
f2 = pd.read_csv(f'{R}/stats/F2.csv'); rows = []
for s in ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused', 'campaign_1', 'campaign_7', 'campaign_30', 'partial_campaign_10', 'partial_campaign_20', 'partial_campaign_40']:
    g = f2[(f2.source == s) & (f2.rule == 'pattern_spread')]
    a = g[g.comparator.str.startswith('random')].set_index('k'); b = g[g.comparator.str.startswith('7-night')].set_index('k')
    rows.append(f"{SRC[s]} & " + ' & '.join(cell(a.loc[k]) for k in K) + ' & ' + ' & '.join(f"{int(b.loc[k].n_better)}/{int(b.loc[k].n_worse)}" for k in K))
write('tab_S2.tex', table('Family F2: map-based mapping with spread siting, against random sites with plain IDW and against the campaign design (nine European cities).', 'tab:S3',
      ' & \\multicolumn{4}{c}{vs random sites, IDW} & \\multicolumn{4}{c}{vs campaign design} \\\\\nPattern source & ' + HK + ' & ' + ' & '.join(f'{k}' for k in K), rows,
      'Cells as in Table S2; for the campaign design only the counts are shown. ECOSTRESS: eight cities. Partial campaign at 40 sites: the four cities with more than 42 candidates.', 'l' + 'c' * 8))
# S3: F3
f3 = pd.read_csv(f'{R}/stats/F3.csv'); rows = []
for de, s in [('campaign_greedy_idw', 'campaign_7')] + [('map_based', x) for x in ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused', 'partial_campaign_20', 'campaign_7_extended']]:
    g = f3[(f3.design == de) & (f3.source == s)]
    a = g[g.comparator == 'random'].set_index('k'); b = g[g.comparator != 'random'].set_index('k')
    lab = 'Campaign sites, IDW' if de == 'campaign_greedy_idw' else f'{SRC[s]}, map-based'
    rows.append(f"{lab} & " + ' & '.join(cell(a.loc[k]) for k in K) + ' & ' + (' & '.join(f"{int(b.loc[k].n_better)}/{int(b.loc[k].n_worse)}" for k in K) if len(b) else ' & '.join(['--'] * 4)))
write('tab_S3.tex', table('Family F3: errors in the left-out spatial block, against random sites and against the campaign sites (nine European cities).', 'tab:S4',
      ' & \\multicolumn{4}{c}{vs random sites} & \\multicolumn{4}{c}{vs campaign sites} \\\\\nDesign & ' + HK + ' & ' + ' & '.join(f'{k}' for k in K), rows,
      'Cells as in Tables S2 and S3. Inside the left-out block no offsets exist, so the campaign sites are mapped by plain IDW. At $k = 16$, Amsterdam, Birmingham and Novi Sad are means over their three, three and four feasible blocks (Table S13).', 'l' + 'c' * 8))
# S4: per-city errors
D = pd.concat([pd.read_csv(f'{R}/designs/designs_{c}.csv') for c in EU + US])
ch = pd.read_csv(f'{R}/stats/P1_choices.csv').set_index(['city', 'k']).chosen
USF = {2: 'landsat_day', 4: 'fused', 8: 'fused', 16: 'fused'}
def get(c, fam, src, sit, rec, k):
    r = D[(D.city == c) & (D.family == fam) & (D.source == src) & (D.siting == sit) & (D.recon == rec) & (D.k == k)]
    return r.rmse.iloc[0] if len(r) else np.nan
rows = []
for c in EU + US:
    vals = []
    for k in K:
        src = ch.get((c, k), USF[k]) if c in EU else USF[k]
        vals += [get(c, 'comparator', 'none', 'random', 'idw', k), get(c, 'comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own', k), get(c, 'A3', src, 'pattern_spread', 'pattern', k)]
    rows.append(nm(c) + ' & ' + ' & '.join('--' if v != v else f'{v:.2f}' for v in vals))
write('tab_S4.tex', table('Night-time error (K) of the three main designs in each city.', 'tab:S5',
      ' & \\multicolumn{3}{c}{$k = 2$} & \\multicolumn{3}{c}{$k = 4$} & \\multicolumn{3}{c}{$k = 8$} & \\multicolumn{3}{c}{$k = 16$} \\\\\nCity & ' + ' & '.join(['R', 'C', 'F'] * 4), rows,
      'R: random sites, plain IDW (mean of 200 draws). C: campaign design, greedy sites on a 7-night campaign with offsets (mean of eight campaigns). F: free-map design, map-based mapping with spread siting and the free source chosen on the other European cities by nested selection (Table S10; US cities: Landsat at $k = 2$, combined map otherwise).', 'l' + 'c' * 12))
# S5: source sensitivity
ss = pd.read_csv(f'{R}/sensitivity/source_sensitivity.csv')
m = ss.merge(ss[ss.source == ss.main][['city', 'family', 'main', 'siting', 'recon', 'k', 'rmse']], on=['city', 'family', 'main', 'siting', 'recon', 'k'], suffixes=('', '_m')); m = m[m.source != m.main]; m['d'] = m.rmse - m.rmse_m
LAB = {'landsat_day_prior': 'Landsat, years before the test year', 'modis_night_prior': 'MODIS, years before the test year', 'modis_night_strict': 'MODIS, good-quality pixels only', 'modis_night_produced': 'MODIS, every produced pixel'}
rows = [f"{LAB[s]} & {int(g.city.nunique())} & {len(g)} & {g.d.mean():+.3f} & {g.d.abs().mean():.3f} & {g.d.min():+.3f} & {g.d.max():+.3f} & {(g.d < 0).mean() * 100:.0f}" for s, g in m.groupby('source')]
write('tab_S5.tex', table('Sensitivity of design errors to the satellite composites: change in error (K) when the main composite is replaced.', 'tab:S6',
      'Alternative map & Cities & Designs & Mean & Mean abs. & Min & Max & Lower (\\%)', rows,
      'Designs: pattern strata and spread with plain IDW, and spread with map-based mapping, at $k = 2, 4, 8, 16$, in the nine European and two US cities. Lower: share of designs whose error fell. The Twin Cities has no Landsat composite before its test year (2013).', 'lccccccc'))
# S6: loggers x nights
b5 = pd.read_csv(f'{R}/stats/B5.csv'); b5['loggers'] = b5.loggers.astype(str)
g = b5[(b5.k == 8) & b5.city.isin(EU)].groupby(['loggers', 'nights'])[['site_choice', 'calibrated']].mean()
rows = []
for lg in ['10', '20', '40', 'all']:
    rows.append((f'{lg} loggers' if lg != 'all' else 'All candidates') + ' & ' + ' & '.join(f"{g.loc[(lg, n), 'site_choice']:.3f}" for n in [1, 3, 7, 14, 30]) + ' & ' + ' & '.join(f"{g.loc[(lg, n), 'calibrated']:.3f}" for n in [1, 3, 7, 14, 30]))
write('tab_S6.tex', table('Campaign size: mean night-time error (K) at 8 sensors over the nine European cities, by number of loggers and nights.', 'tab:S7',
      ' & \\multicolumn{5}{c}{Site choice only (IDW)} & \\multicolumn{5}{c}{With offsets} \\\\\nLoggers & ' + ' & '.join(['1', '3', '7', '14', '30'] * 2), rows,
      'Columns: campaign length in nights. Loggers stand at random candidates (the subsets of the partial campaigns) or at all candidates; the 8 permanent sites are chosen among the measured ones, and offsets exist only at measured sites.', 'l' + 'c' * 10))
# S7: break-even bias
be = pd.read_csv(f'{R}/stats/breakeven.csv'); be = be[be.sd_e == 0.1].pivot(index='city', columns='k', values='breakeven_sd_b')
rows = [nm(c) + ' & ' + ' & '.join(str(be.loc[c, k]).replace('<=0 (never helps)', 'never').replace('>0.5', '$>$0.5') for k in K) for c in EU + US if c in be.index]
write('tab_S7.tex', table('Break-even logger bias (K): the bias SD above which calibration no longer lowers the error (hourly noise SD 0.1 K).', 'tab:S8',
      'City & ' + HK, rows, 'Never: calibration raised the error at that size even with no logger bias. The grid of bias SDs was 0, 0.1, 0.2, 0.3 and 0.5 K; values between grid points are interpolated.', 'lcccc'))

# ---------------- audit additions (settings v13 addendum 7): Tables S10-S13, numbered after the settings table S9
SHORT = {'lc_regression': 'LC reg.', 'free_regression': 'Sat. reg.', 'landsat_day': 'Landsat', 'modis_night': 'MODIS', 'ecostress_night': 'ECOSTRESS', 'fused': 'Combined'}
new = pd.read_csv(f'{R}/stats/P1_choices.csv').set_index(['city', 'k']).chosen
old = pd.read_csv(f'{R}/_superseded/stats_pre_nested_2026-12-19/P1_choices.csv').set_index(['city', 'k']).chosen
rows = [nm(c) + ' & ' + ' & '.join(SHORT[new[(c, k)]] + ('' if new[(c, k)] == old[(c, k)] else f' ({SHORT[old[(c, k)]]})') for k in K) for c in EU]
write('tab_S10.tex', table('Free source of the free-map design in each European city, chosen by nested leave-one-city-out selection.', 'tab:S10', 'City & ' + HK, rows,
      'For held-out city $V$, each free source was scored in every other European city $H$ with the learned maps (land-cover regression, satellite regression and the combined map built on them) refitted without both $H$ and $V$; the source with the lowest mean error over the eight cities $H$ was chosen. In brackets: the choice before this correction, when the regressions scored in $H$ had been trained with $V$ (14 of 36 choices changed). US cities: Landsat at $k = 2$ and the combined map at $k \\ge 4$, fixed beforehand.', 'l' + 'c' * 4))
A = f'{R}/audit'; h1 = pd.read_csv(f'{A}/H01_all.csv'); h1 = h1[h1.city.isin(EU)].dropna(); h8 = pd.read_csv(f'{A}/H08_all.csv')
from scipy.stats import spearmanr
def rho(a, b): return f'{spearmanr(a, b).correlation:.2f}'
def share(g): return f'{(g.skill > 0).mean() * 100:.0f}\\% ({len(g)})'
rows = ['\\multicolumn{5}{@{}l}{\\textit{Map agreement and design value (53 city--source combinations)}}',
        'Spearman: agreement vs skill & ' + ' & '.join(rho(h1[h1.k == k].spearman, h1[h1.k == k].skill) for k in K),
        'Spearman: contrast covered vs skill & ' + ' & '.join(rho(h1[h1.k == k].contrast_recovered, h1[h1.k == k].skill) for k in K),
        'Spearman: rank displacement vs skill & ' + ' & '.join(rho(h1[h1.k == k].rank_displacement, h1[h1.k == k].skill) for k in K),
        'Skill $> 0$ when agreement $\\ge 0.6$ & ' + ' & '.join(share(h1[(h1.k == k) & (h1.spearman >= 0.6)]) for k in K),
        'Skill $> 0$ when agreement $< 0.6$ & ' + ' & '.join(share(h1[(h1.k == k) & (h1.spearman < 0.6)]) for k in K),
        '\\addlinespace\\multicolumn{5}{@{}l}{\\textit{Stability of campaign sites across the eight 7-night campaigns}}']
for lab, cs in (('European cities', EU), ('US cities', US)):
    g = h8[h8.city.isin(cs)].groupby('k').median(numeric_only=True)
    rows += [f'Jaccard overlap, {lab} & ' + ' & '.join(f"{g.loc[k, 'jaccard_mean']:.2f}" for k in K),
             f'\\quad random sets & ' + ' & '.join(f"{g.loc[k, 'jaccard_random']:.2f}" for k in K),
             f'\\quad CV of error across campaigns (\\%) & ' + ' & '.join(f"{100 * g.loc[k, 'error_cv']:.0f}" for k in K)]
write('tab_S11.tex', table('Exploratory diagnostics (settings addendum 7): what makes a free map useful, and how stable campaign sites are.', 'tab:S11', 'Measure & ' + HK, rows,
      'Agreement: Spearman correlation of the free map with the test-period night pattern at the candidates. Skill: free map with spread siting and map-based mapping against random sites with plain IDW (\\%). Contrast covered: range of the test-period pattern spanned by the chosen sites, over its full range. Rank displacement: mean absolute difference between the chosen sites\' ranks in the map and in the pattern (0--1). In brackets: number of combinations. These correlations pool combinations across cities and use the test-period pattern, which is not known when sites are chosen; they diagnose the results and are not a siting rule; the 0.6 level is an exploratory, retrospective cut, not a validated criterion for choosing a map. Jaccard overlap: intersection over union of the two site sets, mean over the 28 pairs of campaigns, median over cities; random sets: expected overlap of two random sets of the same size. CV: coefficient of variation of the calibrated campaign design\'s error over the eight campaigns, median over cities.', 'l' + 'c' * 4))
h2 = pd.read_csv(f'{A}/H02_all.csv'); h2 = h2[h2.city.isin(EU)].groupby('case').median(numeric_only=True)
CASE = {'fused_k2': 'Combined map, $k = 2$', 'fused_k4': 'Combined map, $k = 4$', 'campaign_7_k2': '7-night campaign, $k = 2$', 'campaign_7_k4': '7-night campaign, $k = 4$'}
rows = [f"{CASE[c]} & {h2.loc[c, 'I_spread']:.1f} & {h2.loc[c, 'I_random_median']:.1f} & {h2.loc[c, 'rmse_spread']:.2f} & {h2.loc[c, 'rmse_random']:.2f} & {100 * h2.loc[c, 'zero_amp_spread']:.0f} & {100 * h2.loc[c, 'zero_amp_random']:.0f} & {h2.loc[c, 'rho_I_rmse_random']:.2f}" for c in CASE]
write('tab_S12.tex', table('Exploratory diagnostic (settings addendum 7): pattern information of the chosen sites and the map-based reconstruction (nine European cities, medians).', 'tab:S12',
      ' & \\multicolumn{2}{c}{$I(S)$} & \\multicolumn{2}{c}{Error (K)} & \\multicolumn{2}{c}{Zero-amplitude nights (\\%)} & \\\\\nPattern & Spread & Random & Spread & Random & Spread & Random & $\\rho(I, E)$', rows,
      'Pattern information $I(S) = \\sum_{i \\in S} (z_i - \\bar{z}_S)^2$, with $z$ the pattern standardised over the candidates. Random: 200 random sets (median of $I$, mean error). Zero-amplitude nights: share of test nights on which the amplitude $\\alpha_n$ of Eq. (5) was set to zero. $\\rho(I, E)$: Spearman correlation between $I(S)$ and error over the random sets. Campaign rows: mean over the eight campaigns.', 'l' + 'c' * 7))
f6 = pd.read_csv(f'{A}/A06_feasibility.csv').set_index('city'); a5 = pd.read_csv(f'{A}/A05_availability.csv').groupby('city')[['free', 'random', 'campaign']].min()
rows = [f"{nm(c)} & {int(f6.loc[c, 'candidates'])} & {f6.loc[c, 'partial_campaigns'].replace(',', ', ')} & {int(f6.loc[c, 'ldo_blocks_k8'])} & {int(f6.loc[c, 'ldo_blocks_k16'])} & {int(f6.loc[c, 'threshold_search_max_k'])} & {100 * a5.loc[c].min():.1f}" for c in EU + US]
write('tab_S13.tex', table('Feasibility of each analysis and prediction availability, per city.', 'tab:S13',
      'City & Candidates & \\hd{Partial\\\\campaigns} & \\hd{Blocks,\\\\$k = 8$} & \\hd{Blocks,\\\\$k = 16$} & \\hd{Largest $k$,\\\\sensors needed} & \\hd{Availability\\\\(\\%)}', rows,
      'Partial campaigns: logger numbers $m$ that fit ($m \\le N - 2$). Blocks: left-out blocks with enough remaining candidates for $k$ sites (of five); P4 at $k = 16$ uses the six cities with all five. Largest $k$: upper limit of the search for the number of sensors needed ($\\min(32, N - 1)$). Availability: smallest share, over designs (free-map, random, campaign) and $k$, of observed test hours at the candidates that received a prediction. Campaign-size runs choose at most $m - 2$ sites among $m$ loggers, so 10 loggers allow $k \\le 8$.', 'lcccccc'))

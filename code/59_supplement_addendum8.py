#!/usr/bin/env python3
"""59_supplement_addendum8.py - Supplementary Tables S14-S18 for the settings v13 addendum 8 analyses, read only from results/v13.
Run from the 'City Heat' folder:  python3 code/59_supplement_addendum8.py"""
import os, json, numpy as np, pandas as pd
R = 'results/v13'; OUT = 'Paper - Building and Environment/supplement'
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']; NM = {'NoviSad': 'Novi Sad', 'TwinCities': 'Twin Cities'}; nm = lambda c: NM.get(c, c)
K = [2, 4, 8, 16]
def table(cap, label, head, rows, note, colspec, fit=False):
    a, b = ("\\resizebox{\\textwidth}{!}{%\n", "}\n") if fit else ("", "")
    return (f"\\begin{{table}}[!htbp]\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\centering\\small\n{a}\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
            + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}" + ("%" if fit else "") + "\n" + b + "\n\\smallskip\\parbox{\\textwidth}{\\footnotesize " + note + "}\n\\end{table}\n")
def write(n, b): open(os.path.join(OUT, n), 'w').write(b); print('wrote', n)
def p(x): return '--' if not np.isfinite(x) else ('1.00' if x > 0.995 else (f'{x:.3f}' if x < 0.1 else f'{x:.2f}'))
# S14 leakage
S = pd.read_csv(f'{R}/leakage/leakage_summary.csv'); C = pd.read_csv(f'{R}/leakage/coldstart.csv')
rows = [f"{r.method.replace('(Appendix A)', '(Section S7)')} & {int(r.cities)} & {int(r.configurations)} & {int(r.targets)} & {r.max_change_own_K:.0e} & {r.min_control_change_K:.2f} & {'yes' if r.all_passed and r.controls_detect else 'no'}" for _, r in S.iterrows()]
for t, g in C.groupby(C.test.str[:3]):
    lab = {'(a)': 'Cold start (a): held-out target $+5$\\,K, its free maps', '(b)': 'Cold start (b): nested refit, $H$ target $+5$\\,K', '(c)': 'Cold start (c): all test records $+25$\\,K, site choice'}[t]
    rows.append(f"{lab} & {g.city.nunique()} & {len(g)} & -- & {g.max_change.max():.0e} & -- & {'yes' if g.passed.all() else 'no'}")
write('tab_S14.tex', table('Leakage tests (settings addendum 8): change in a target\'s own prediction when its own test-period record is raised by 25\\,K.', 'tab:S14',
      'Method & Cities & Configurations & Targets & \\hd{Largest change\\\\(K)} & \\hd{Control, smallest\\\\change (K)} & Passed', rows,
      'Configurations: city $\\times$ $k$ (2, 4, 8, 16 and 32 where $k \\le N - 2$) $\\times$ two site sets (a random order and the greedy sites of the first 7-night campaign). Targets: every chosen site and 10 unchosen sites per configuration. Pass: largest change $\\le 10^{-9}$\\,K (changes shown are floating-point rounding). Control: raising one other chosen site\'s record must change an unchosen target\'s prediction. Cold-start rows: largest change in the free maps (a, b) or in the chosen sites (c).', 'lcccccc', fit=True))
# S15 QR and modal
Q = pd.read_csv(f'{R}/qr_modal/qrm_summary.csv'); rows = []
REC = {'idw': 'Plain IDW', 'idw_offsets': 'IDW + campaign offsets', 'modal': 'Native modal'}; PL = {'random': 'random', 'QR (native POD)': 'QR pivots', 'campaign greedy': 'campaign greedy'}
for grp in ('Europe', 'US'):
    rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{'Nine European cities' if grp == 'Europe' else 'Madison and the Twin Cities'}}}}}")
    for rec in ('idw', 'idw_offsets', 'modal'):
        for pl in ('random', 'QR (native POD)', 'campaign greedy'):
            g = Q[(Q.group == grp) & (Q.reconstruction == rec) & (Q.placement == pl)].set_index('k')
            cells = [f"{g.loc[k, 'mean_error']:.2f}" + ('' if pl == 'random' else f" ({int(g.loc[k, 'better_than_random'])}/{int(g.loc[k, 'worse_than_random'])})") for k in K]
            rows.append(f"{REC[rec]}, {PL[pl]} & " + ' & '.join(cells))
H = pd.read_csv(f'{R}/qr_modal/qrm_hyperparameters.csv')
write('tab_S15.tex', table('QR-pivot placement under its native modal reconstruction (settings addendum 8): mean night-time error (K) and, in brackets, cities in which the placement beats random sites under the same reconstruction.', 'tab:S15',
      'Reconstruction, placement & $k = 2$ & $k = 4$ & $k = 8$ & $k = 16$', rows,
      f"Random: 50 random orders, each paired with one of the eight 7-night campaigns. QR pivots: native POD-QR on the leading $k$ modes of the temporal-mean-removed campaign data. Campaign greedy: the campaign design's sites. Native modal: campaign site means plus the leading $r$ scaled modes, coefficients fitted by penalised least squares to the chosen sites each hour; $r \\le k$ and $\\lambda \\in \\{{0, 0.01, 0.04, 0.25\\}}$\\,K$^2$ chosen by leave-one-night-out cross-validation inside each campaign. The largest $\\lambda$ was chosen in {100 * H.lambda_at_max_share.min():.0f}\\% to {100 * H.lambda_at_max_share.max():.0f}\\% of fits, so a wider grid might help the modal reconstruction. Like IDW with offsets, the modal reconstruction uses campaign site means and so is calibrated.", 'lcccc'))
# S16 historical maps
HC = pd.read_csv(f'{R}/historical/hist_contrasts.csv'); CH = pd.read_csv(f'{R}/historical/hist_choices.csv'); MA = {r.contrast + str(r.k): r for _, r in pd.read_csv(f'{R}/stats/P1_P2.csv').iterrows()}
P4m = pd.read_csv(f'{R}/stats/P4.csv').set_index('k'); rows = []
LAB = {'P1': 'P1: vs random sites, IDW', 'P2': 'P2: vs campaign design', 'P4': 'P4: vs campaign design, left-out block'}
for c in ('P1', 'P2', 'P4'):
    g = HC[HC.contrast == c].set_index('k')
    rows.append(f"{LAB[c]} & " + ' & '.join(f"{int(g.loc[k, 'n_better'])}/{int(g.loc[k, 'n_worse'])} ({p(g.loc[k, 'p_sign'])})" for k in K))
    rows.append("\\quad mean error, historical vs main design & " + ' & '.join(f"{g.loc[k, 'mean_a']:.2f} vs " + (f"{MA[c + str(k)].mean_a:.2f}" if c != 'P4' else ('--' if k == 16 else f"{P4m.loc[k, 'mean_a']:.2f}")) for k in K))
e = CH[CH.city.isin(EU)]; fam = (e.chosen_hist.str.replace('_prior', '').str.replace('_hist', '') != e.chosen_main).sum()
us = CH[~CH.city.isin(EU)]
write('tab_S16.tex', table('Free-map design with satellite inputs restricted to observations before each test year (settings addendum 8), nine European cities: cities in which the design has the lower / higher error, sign-test $p$ in brackets.', 'tab:S16',
      'Contrast & $k = 2$ & $k = 4$ & $k = 8$ & $k = 16$', rows,
      f"Historical sources: Landsat and MODIS composites from years before the test year, ECOSTRESS before the test year in Basel, Biel and Freiburg only (other cities lack 10 usable scenes before their test year), the satellite regression refitted on those composites, the land-cover regression unchanged, and the combined map rebuilt from them; the source was chosen by nested selection among these. The chosen source family differed from the main design in {fam} of 36 city--size cases; the design's error changed by a mean of {e.change_K.mean():+.3f}\\,K (mean absolute {e.change_K.abs().mean():.3f}\\,K). P4 at $k = 16$: the six cities with all five blocks feasible. Main-design P4 at $k = 16$ is not shown here; Table 4a of the main text gives it for the six cities with all blocks feasible. Not historical: the land-cover (ESA WorldCover 2021), building-height (GHSL 2018), local-climate-zone and elevation layers, and the other cities' test-year patterns used to train the regressions. US: the campaign design beat the historical free-map design at every size in Madison and at 4 to 16 sensors in the Twin Cities (no Landsat composite exists before 2013).", 'lcccc'))
# S17 equal budgets
EB = pd.read_csv(f'{R}/equal_budget/eb_summary.csv'); rows = []
for grp in ('Europe', 'US'):
    rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{'European cities' if grp == 'Europe' else 'Madison and the Twin Cities'}}}}}")
    for _, r in EB[EB.group == grp].iterrows():
        rows.append(f"{int(r.budget)}: {r.more_loggers} vs {r.more_nights} & {int(r.k)} & {int(r.cities)} & {r.err_more_loggers:.2f} / {r.err_more_nights:.2f} & {int(r.cities_more_loggers_better)} & "
                    f"{r.placement_more_loggers:.2f} / {r.placement_more_nights:.2f} & {r.calibration_more_loggers:.2f} / {r.calibration_more_nights:.2f} & {r.measured_more_loggers:.2f} / {r.measured_more_nights:.2f} & {r.unmeasured_more_loggers:.2f} / {r.unmeasured_more_nights:.2f}")
write('tab_S17.tex', table('Campaigns at exactly equal logger-nights (settings addendum 8): more loggers for fewer nights against fewer loggers for more nights.', 'tab:S17',
      'Budget: arms & $k$ & Cities & \\hd{Error (K)} & \\hd{More loggers\\\\better} & \\hd{Placement\\\\gain (K)} & \\hd{Calibration\\\\gain (K)} & \\hd{Error at\\\\measured (K)} & \\hd{Error at\\\\unmeasured (K)}', rows,
      'Arms: loggers $\\times$ nights; each cell gives more loggers / more nights. Error: greedy sites among the measured ones with offsets at measured sites, at all candidates. Placement gain: random minus greedy sites among the measured ones, both plain IDW. Calibration gain: greedy without minus with offsets. Measured / unmeasured: error at the candidates that did / did not carry a logger (these sets differ between arms; offsets cannot help unmeasured sites). Budgets are used only where every arm fits ($m \\le N - 2$): 280 logger-nights in Basel, Bern, Turku and Zurich. Means over the eight campaigns and ten logger subsets of each arm (20 random draws for the random sites). Equal logger-nights are not equal costs: equipment, installation and maintenance scale differently with loggers and nights.', 'lcccccccc', fit=True))
# S18 durability (with addendum 9 C2 campaign-level intervals; run code/62_durability_variability.py first)
DV = pd.read_csv(f'{R}/durability/dur_variability.csv'); rows = []
order = EU + ['Madison', 'TwinCities']
for (c, lag), g in sorted(DV[DV.universe == 'per lag'].groupby(['city', 'lag']), key=lambda t: (order.index(t[0][0]), t[0][1])):
    g = g.set_index('k')
    rows.append(f"{nm(c)} & {lag} & {int(g.n_universe.iloc[0])} & {g.loc[8, 'G_same_mean']:.2f} / {g.loc[8, 'G_transfer_mean']:.2f} & "
                + ' & '.join(f"{g.loc[k, 'retained_pct']:.0f} [{g.loc[k, 'retained_lo']:.0f}, {g.loc[k, 'retained_hi']:.0f}]" for k in [2, 8, 16]) + f" & {int(g.transfer_positive_campaigns.sum())}/{int(g.campaigns.sum())}")
fx = DV[DV.universe != 'per lag']; pl = DV[DV.universe == 'per lag']
write('tab_S18.tex', table('Calibration durability (settings addenda 8 and 9): calibration gain with offsets from the test year\'s own campaign and with offsets transferred from a campaign $L$ years earlier, and the share retained with a 95\\% interval over campaigns.', 'tab:S18',
      'City & $L$ & Candidates & \\hd{Gain, same / transferred\\\\$k = 8$ (K)} & \\hd{Retained (\\%)\\\\$k = 2$} & \\hd{Retained (\\%)\\\\$k = 8$} & \\hd{Retained (\\%)\\\\$k = 16$} & \\hd{Campaigns with\\\\transfer gain}', rows,
      f"Gain: error of plain IDW minus error with offsets, test-year scoring at the same candidates with the same permanent sites (greedy on the earlier campaign); means over eight 7-night campaigns. Candidates: test-year candidates with at least 80\\% valid night hours in the earlier campaign window. Retained: mean transferred over mean same-year gain; in brackets, 2.5th and 97.5th percentiles over 2000 bootstrap resamples of the eight campaigns. Above 100\\% means the earlier offsets did better than the same-year ones, which are themselves estimated from one week. Last column: campaign-level transfers that lowered the error, over $k = 2, 4, 8, 16$. Madison on a fixed set of {int(fx.n_universe.iloc[0])} candidates eligible at every lag: retained {fx.retained_pct.min():.0f}\\% to {fx.retained_pct.max():.0f}\\% over lags 1 to 6, with transfer gains in {int(fx.transfer_positive_campaigns.sum())} of {int(fx.campaigns.sum())} campaign transfers; this check reuses the per-lag campaigns, so it is a sensitivity analysis, not additional evidence. Main analysis: {int(pl.transfer_positive_campaigns.sum())} of {int(pl.campaigns.sum())} campaign transfers lowered the error, all {['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][int(pl.campaigns.sum() - pl.transfer_positive_campaigns.sum())]} exceptions in Madison. The eight campaign windows of a year overlap, so the intervals describe variation between campaigns rather than independent replicates. Station sensors may have been replaced between years; such changes are part of what is tested.", 'lccccccc', fit=True))

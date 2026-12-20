#!/usr/bin/env python3
"""63_supplement_addendum9.py - Supplementary Tables S19 (QR/modal sensitivity) and S20 (extended leakage tests) for
settings v13 addendum 9, read only from results/v13.  Run from the 'City Heat' folder:  python3 code/63_supplement_addendum9.py"""
import os, numpy as np, pandas as pd
R = 'results/v13'; OUT = 'Paper - Building and Environment/supplement'; K = [2, 4, 8, 16]
def table(cap, label, head, rows, note, colspec, fit=False):
    a, b = ("\\resizebox{\\textwidth}{!}{%\n", "}\n") if fit else ("", "")
    return (f"\\begin{{table}}[!htbp]\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\centering\\small\n{a}\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
            + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}" + ("%" if fit else "") + "\n" + b + "\n\\smallskip\\parbox{\\textwidth}{\\footnotesize " + note + "}\n\\end{table}\n")
def write(n, s): open(os.path.join(OUT, n), 'w').write(s); print('wrote', n)
Q = pd.read_csv(f'{R}/qr_modal2/q2_summary.csv'); H = pd.read_csv(f'{R}/qr_modal2/q2_hyperparameters.csv'); Q1 = pd.read_csv(f'{R}/qr_modal/qrm_summary.csv')
VAR = {'grid8': 'Addendum 8: $\\lambda \\le 0.25$, $r \\le k$', 'wide': 'Wider grid: $\\lambda \\le 64$, $r \\le k$', 'wide_rank_k_minus_1': 'Wider grid, $r \\le k - 1$'}
PL = {'random': 'random', 'QR (native POD)': 'QR pivots', 'campaign greedy': 'campaign greedy'}; rows = []
for grp in ('Europe', 'US'):
    rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{'Nine European cities' if grp == 'Europe' else 'Madison and the Twin Cities'}}}}}")
    for var in ('grid8', 'wide', 'wide_rank_k_minus_1'):
        for pl in ('random', 'QR (native POD)', 'campaign greedy'):
            g = (Q1[(Q1.group == grp) & (Q1.reconstruction == 'modal') & (Q1.placement == pl)] if var == 'grid8' else Q[(Q.variant == var) & (Q.group == grp) & (Q.placement == pl)]).set_index('k')
            rows.append(f"{VAR[var]}, {PL[pl]} & " + ' & '.join(f"{g.loc[k, 'mean_error']:.2f}" + ('' if pl == 'random' else f" ({int(g.loc[k, 'better_than_random'])}/{int(g.loc[k, 'worse_than_random'])})") for k in K))
lm = H.groupby('variant').lambda_max_share.max()
rk = H.groupby('variant').rank_max_share.agg(['min', 'max'])
write('tab_S19.tex', table('Sensitivity of the native modal reconstruction to its penalty grid and rank (settings addendum 9): mean night-time error (K) and, in brackets, cities in which the placement beats random sites under the same reconstruction.', 'tab:S19',
      'Penalty grid and rank, placement & $k = 2$ & $k = 4$ & $k = 8$ & $k = 16$', rows,
      f"All variants: rank $r$ and penalty $\\lambda$ (K$^2$) chosen by leave-one-night-out cross-validation inside each 7-night campaign, placements and scoring as in Table S15. Addendum 8 grid: $\\lambda \\in \\{{0, 0.01, 0.04, 0.25\\}}$, whose largest value was chosen in 33\\% to 85\\% of fits. Wider grid: $\\lambda \\in \\{{0, 0.01, 0.04, 0.25, 1, 4, 16, 64\\}}$; its largest value was chosen in at most {100 * lm.max():.1f}\\% of fits. The largest admissible rank was chosen in {100 * rk.loc['wide', 'min']:.0f}\\% to {100 * rk.loc['wide', 'max']:.0f}\\% of fits with $r \\le k$ and {100 * rk.loc['wide_rank_k_minus_1', 'min']:.0f}\\% to {100 * rk.loc['wide_rank_k_minus_1', 'max']:.0f}\\% with $r \\le k - 1$ (always at $k = 2$, where only $r = 1$ is admissible); a rank at its bound is expected, since it cannot exceed the number of chosen sites. Rank $r \\le k - 1$: every chosen target, predicted from the other $k - 1$ chosen sites, faces a determined or overdetermined fit.", 'lcccc', fit=True))
T = pd.read_csv(f'{R}/leakage2/target_summary.csv'); C = pd.read_csv(f'{R}/leakage2/cold_all.csv')
NAME = {'modal (r = min(k, 4), lambda = 0.04)': 'Modal ($r = \\min(k, 4)$, $\\lambda = 0.04$)', 'IDW': 'IDW', 'IDW + offsets': 'IDW + offsets',
        'map-based, 7-night campaign pattern': 'Map-based, 7-night campaign pattern', 'map-based, combined free map': 'Map-based, combined free map',
        'ridge (Appendix A)': 'Ridge (Section S7)', 'LEAKY control: IDW with self-weight': 'Leaky variant: IDW with self-weight',
        'LEAKY control: map-based, target in its own amplitude': 'Leaky variant: map-based, target in its own amplitude'}
rows = ["\\multicolumn{5}{@{}l}{\\textit{(a) Target tests: the target's own test record perturbed (11 cities, 44 configurations each)}}"]
for _, r in T.sort_values(['leaky_control', 'method']).iterrows():
    rows.append(f"{NAME[r.method]} & {r.max_change:.1e} & {r.max_change_unchosen:.1e} & {100 * r.flagged_share:.0f}\\% & --")
rows.append("\\addlinespace\n\\multicolumn{5}{@{}l}{\\textit{(b) Cold-start tests: held-out records perturbed (nine European cities)}}")
LAB = {'(a)': 'Held-out city: its free maps (leaky variant: regressions trained with the city)', '(b)': 'Nested source selection rebuilt (leaky variant: own error in the criterion)', '(c)': 'All test records: campaign sites and patterns, free-map sites (leaky variant: campaign + test pattern)'}
for t, g in C.groupby(C.test.str[:3]):
    rows.append(f"{LAB[t]} & {g.max_change.max():.1e} & -- & {100 * (~g.passed).mean():.0f}\\% & {g.leaky_control_change.min():.2f}")
note = ('Perturbation $\\delta_j(t) = u_j + v_j s(t) + e_j(t)$ with $u_j \\sim U(-5, 5)$\\,K, $v_j \\sim U(-3, 3)$, $s(t)$ a standardised random walk and $e_j(t) \\sim N(0, 1)$\\,K, which cannot cancel in hourly anomalies; seed 20261220 plus the city index. '
        'Target tests: $k = 2, 4, 8, 16$, greedy sites of the first campaign, every chosen site and 10 unchosen sites. Largest change: of a prediction (panel a) or of a free map, selection criterion, site set or pattern (panel b), in K. '
        'Flagged: share of configurations or cities in which the proper pipeline changed by more than $10^{-9}$\\,K; both leaky target variants were flagged in every configuration. '
        'Leaky variant: smallest change of the deliberately leaky variant over cities, which shows that each test detects a prohibited flow.')
tab = ("\\begin{table}[!htbp]\n\\caption{Extended leakage tests (settings addendum 9): site-specific, time-varying perturbations and deliberately leaky variants.}\n\\label{tab:S20}\n\\centering\\small\n"
       "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}Xcccc@{}}\n\\toprule\n"
       "Method or test & \\hd{Largest change,\\\\targets (K)} & \\hd{Largest change,\\\\unchosen (K)} & Flagged & \\hd{Leaky variant,\\\\change (K)} \\\\\n\\midrule\n"
       + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabularx}\n\n\\smallskip\\parbox{\\textwidth}{\\footnotesize " + note + "}\n\\end{table}\n")
write('tab_S20.tex', tab)

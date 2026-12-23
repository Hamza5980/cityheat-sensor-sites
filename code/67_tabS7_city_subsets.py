#!/usr/bin/env python3
"""67_tabS7_city_subsets.py - Supplementary Table S7 (campaign size) with every row averaging the same cities.
Panel (a): nine European cities (10, 20 loggers, all candidates). Panel (b): the four cities with at least
40 candidates (10, 20, 40 loggers, all candidates). Replaces the S7 block of 50_supplement_tables.py, whose
40-logger row averaged four cities while the other rows averaged nine (corrected 23 Dec 2026).
Run from the 'City Heat' folder:  python3 code/67_tabS7_city_subsets.py <output_dir>"""
import os, sys, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, 'results', 'v13')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'Paper - Building and Environment', 'supplement')
os.makedirs(OUT, exist_ok=True)
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']
b5 = pd.read_csv(f'{R}/stats/B5.csv'); b5['loggers'] = b5.loggers.astype(str); b5 = b5[(b5.k == 8) & b5.city.isin(EU)]
FOUR = sorted(b5[b5.loggers == '40'].city.unique()); assert FOUR == ['Basel', 'Bern', 'Turku', 'Zurich'], FOUR
N = [1, 3, 7, 14, 30]
def rows(cities, levels):
    out = []
    for lg in levels:
        g = b5[b5.city.isin(cities) & (b5.loggers == lg)]
        assert g.city.nunique() == len(cities)
        m = g.groupby('nights')[['site_choice', 'calibrated']].mean()
        out.append((f'{lg} loggers' if lg != 'all' else 'All candidates') + ' & ' + ' & '.join(f"{m.loc[n, 'site_choice']:.3f}" for n in N) + ' & ' + ' & '.join(f"{m.loc[n, 'calibrated']:.3f}" for n in N) + r' \\')
    return out
L = [r'\begin{table}[!htbp]',
     r'\caption{Campaign size: mean night-time error (K) at 8 sensors, by number of loggers and nights, (a) over the nine European cities and (b) over the four cities with at least 40 candidates, the only ones where 40-logger campaigns were possible.}',
     r'\label{tab:S7}', r'\centering\small', r'\begin{tabular}{lcccccccccc}', r'\toprule',
     r' & \multicolumn{5}{c}{Site choice only (IDW)} & \multicolumn{5}{c}{With offsets} \\',
     r'Loggers & ' + ' & '.join(['1', '3', '7', '14', '30'] * 2) + r' \\', r'\midrule',
     r'\multicolumn{11}{@{}l}{\textit{(a) Nine European cities}} \\'] + rows(EU, ['10', '20', 'all']) + \
    [r'\midrule', r'\multicolumn{11}{@{}l}{\textit{(b) Basel, Bern, Turku and Zurich (at least 40 candidates)}} \\'] + rows(FOUR, ['10', '20', '40', 'all']) + \
    [r'\bottomrule', r'\end{tabular}', '',
     r'\smallskip\parbox{\textwidth}{\footnotesize Columns: campaign length in nights. Loggers stand at random candidates (the subsets of the partial campaigns) or at all candidates; the 8 permanent sites are chosen among the measured ones, and offsets exist only at measured sites. Each panel averages the same cities in every row.}',
     r'\end{table}']
open(os.path.join(OUT, 'tab_S6.tex'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

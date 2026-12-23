#!/usr/bin/env python3
"""66_fig6_city_subsets.py - Fig. 6 (loggers against nights) drawn so that every line averages the same cities.
Panel (a): 10 and 20 loggers and all candidates, nine European cities.
Panel (b): 10, 20 and 40 loggers and all candidates, the four European cities with at least 40 candidates
(40-logger campaigns exist only there). Replaces the Fig. 6 block of 47_figures_v13.py, whose 40-logger line
averaged four cities while the other lines averaged nine (corrected 23 Dec 2026).
Run from the 'City Heat' folder:  python3 code/66_fig6_city_subsets.py <output_dir>
"""
import os, sys, glob
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, 'results', 'v13')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'Paper - Building and Environment', 'figures'); os.makedirs(OUT, exist_ok=True)
EU = ['Zurich', 'Basel', 'Turku', 'Bern', 'Freiburg', 'Biel', 'NoviSad', 'Amsterdam', 'Birmingham']
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'lines.linewidth': 2})
W2 = 7.48
SZ = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'campaign_size', 'size_*.csv'))]); SZ['loggers'] = SZ.loggers.astype(str)
S8 = SZ[(SZ.k == 8) & SZ.city.isin(EU)].groupby(['city', 'loggers', 'nights']).calibrated.mean().reset_index()
FOUR = sorted(S8[S8.loggers == '40'].city.unique())
assert len(FOUR) == 4, FOUR
ramp = {'10': '#84b9f3', '20': '#338ced', '40': '#1b64be', 'all': '#0e3d7e'}
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True)
panels = [(axes[0], EU, ['10', '20', 'all'], '(a) Nine European cities'),
          (axes[1], FOUR, ['10', '20', '40', 'all'], '(b) Four cities with at least 40 candidates')]
for ax, cities, levels, title in panels:
    sub = S8[S8.city.isin(cities)]
    for m in levels:
        g = sub[sub.loggers == m]
        assert g.city.nunique() == len(cities), (m, g.city.unique())
        h = g.groupby('nights').calibrated.mean().reset_index().sort_values('nights')
        ax.plot(h.nights, h.calibrated, color=ramp[m], marker='o', ms=4)
        ax.text(31.5, h.calibrated.iloc[-1], 'all sites' if m == 'all' else f'{m} loggers', fontsize=6.8, color=INK2, va='center')
    ax.set_xscale('log'); ax.set_xticks([1, 3, 7, 14, 30]); ax.set_xticklabels([1, 3, 7, 14, 30]); ax.set_xlim(0.8, 70)
    ax.set_xlabel('Campaign length (nights)'); ax.set_title(title, loc='left', fontsize=8)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel('Night-time error at 8 sensors,\ncalibrated (K)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig6_loggers_nights.pdf')); plt.close(fig)
print('four cities:', FOUR)

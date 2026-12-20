#!/usr/bin/env python3
"""47_figures_v13.py - result figures of the revised manuscript (settings v13), drawn from results/v13 only.
Output: 'Paper - Building and Environment/figures/fig2..fig7_*.pdf' (vector, Elsevier widths).
Run from the 'City Heat' folder:  python3 code/47_figures_v13.py
"""
import os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, 'results', 'v13')
OUT = os.path.join(ROOT, 'Paper - Building and Environment', 'figures'); os.makedirs(OUT, exist_ok=True)
EU = ['Zurich', 'Basel', 'Turku', 'Bern', 'Freiburg', 'Biel', 'NoviSad', 'Amsterdam', 'Birmingham']; US = ['Madison', 'TwinCities']
NAME = {'NoviSad': 'Novi Sad', 'TwinCities': 'Twin Cities'}; nm = lambda c: NAME.get(c, c)
C1, C2, C3, GRAY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#9c9c9c', '#191919', '#666666'
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'lines.linewidth': 2})
W1, W2 = 3.54, 7.48; KT = [2, 4, 8, 16]
def grid(ax): ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'designs', 'designs_*.csv'))])
q = lambda c, f, s, si, r: D[(D.city == c) & (D.family == f) & (D.source == s) & (D.siting == si) & (D.recon == r)].set_index('k').rmse
CH = pd.read_csv(os.path.join(R, 'stats', 'P1_choices.csv')); USF = {2: 'landsat_day', 4: 'fused', 8: 'fused', 16: 'fused'}
def free_src(c, k): return USF[k] if c in US else CH[(CH.city == c) & (CH.k == k)].chosen.iloc[0]
def jitter(n, w=0.18): return np.linspace(-w, w, n) if n > 1 else np.zeros(1)

# ---------------- Fig 2: map agreement (Spearman) heatmap
SRC = ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'fused']
SRCN = ['Land-cover\nregression', 'Free-map\nregression', 'Landsat\nday LST', 'MODIS\nnight LST', 'ECOSTRESS\nnight LST', 'All maps\ncombined']
rows = []
for c in EU + US:
    P = pd.read_csv(os.path.join(R, 'patterns', f'patterns_{c}.csv'), index_col=0); y = P['pattern_test_EVAL_ONLY']
    rows.append([spearmanr(P[s], y, nan_policy='omit')[0] if s in P else np.nan for s in SRC])
M = np.array(rows)
cmap = LinearSegmentedColormap.from_list('div', ['#ec4647', '#efefef', '#257de0'])
fig, ax = plt.subplots(figsize=(W2 * 0.72, 3.5))
im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]; ax.text(j, i, '–' if np.isnan(v) else f'{v:.2f}', ha='center', va='center', fontsize=7, color=INK if (np.isnan(v) or abs(v) < 0.6) else 'white')
ax.set_xticks(range(len(SRC))); ax.set_xticklabels(SRCN); ax.set_yticks(range(len(EU + US))); ax.set_yticklabels([nm(c) for c in EU + US])
ax.axhline(len(EU) - 0.5, color='white', lw=3); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('Spearman correlation with the\nmeasured night-time pattern'); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig2_map_agreement.pdf')); plt.close(fig)

# ---------------- Fig 3: skill against random choice (plain IDW), three designs
designs = [('Free maps, map-based mapping', C1, lambda c, k: q(c, 'A3', free_src(c, k), 'pattern_spread', 'pattern')[k]),
           ('7-night campaign, site choice', C2, lambda c, k: q(c, 'comparator', 'campaign_7', 'campaign_greedy_idw', 'idw')[k]),
           ('7-night campaign, site choice + offsets', C3, lambda c, k: q(c, 'comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own')[k])]
fig, ax = plt.subplots(figsize=(W2 * 0.7, 3.5)); off = [-0.27, 0, 0.27]
for (lab, col, fn), o in zip(designs, off):
    means = []
    for xi, k in enumerate(KT):
        v_eu = [100 * (1 - fn(c, k) / q(c, 'comparator', 'none', 'random', 'idw')[k]) for c in EU]
        v_us = [100 * (1 - fn(c, k) / q(c, 'comparator', 'none', 'random', 'idw')[k]) for c in US]
        ax.scatter(xi + o + jitter(len(v_eu), 0.07), v_eu, s=12, color=col, alpha=0.55, lw=0, zorder=2)
        ax.scatter(xi + o + np.array([-0.05, 0.05]), v_us, s=16, facecolor='white', edgecolor=col, lw=1.1, zorder=3, marker='D')
        means.append(np.mean(v_eu)); ax.plot([xi + o - 0.1, xi + o + 0.1], [np.mean(v_eu)] * 2, color=col, lw=2.2, solid_capstyle='round', zorder=4)
    ax.plot([], [], color=col, lw=2.2, label=lab)
ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(range(len(KT))); ax.set_xticklabels(KT); ax.set_xlabel('Number of permanent sensors')
ax.set_ylabel('Error reduction against random\nsites with plain IDW (%)'); grid(ax); LO = -62; ax.set_ylim(LO, 55)
for xi, k in enumerate(KT):                                   # cities below the axis limit are marked at the edge with their value
    for c in EU:
        v = 100 * (1 - designs[0][2](c, k) / q(c, 'comparator', 'none', 'random', 'idw')[k])
        if v < LO: ax.annotate(f'{nm(c)} {v:.0f}%', xy=(xi + off[0], LO + 1), xytext=(xi + off[0] + 0.08, LO + 9), fontsize=6.5, color=INK2, arrowprops=dict(arrowstyle='->', color=INK2, lw=0.6))
ax.scatter([], [], s=12, color=GRAY, label='European city (bar: mean of nine)'); ax.scatter([], [], s=16, facecolor='white', edgecolor=GRAY, marker='D', label='US city')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_skill_designs.pdf')); plt.close(fig)

# ---------------- Fig 4: siting matched to mapping (map-based reconstruction): pattern_spread / random siting
fig, ax = plt.subplots(figsize=(W1, 2.7)); series = [('All free maps combined', C1, 'fused'), ('7-night campaign pattern', C2, 'campaign_7')]
for (lab, col, s), o in zip(series, [-0.15, 0.15]):
    for xi, k in enumerate(KT):
        r_eu = [q(c, 'A3', s, 'pattern_spread', 'pattern')[k] / q(c, 'A3', s, 'random', 'pattern')[k] for c in EU]
        r_us = [q(c, 'A3', s, 'pattern_spread', 'pattern')[k] / q(c, 'A3', s, 'random', 'pattern')[k] for c in US]
        ax.scatter(xi + o + jitter(len(r_eu), 0.06), r_eu, s=11, color=col, alpha=0.55, lw=0)
        ax.scatter(xi + o + np.array([-0.04, 0.04]), r_us, s=14, facecolor='white', edgecolor=col, lw=1.1, marker='D')
        ax.plot([xi + o - 0.09, xi + o + 0.09], [np.median(r_eu)] * 2, color=col, lw=2.2, solid_capstyle='round')
    ax.plot([], [], color=col, lw=2.2, label=lab)
ax.axhline(1, color=INK2, lw=0.8); ax.set_yscale('log'); ax.set_ylim(0.08, 2.4); ax.set_yticks([0.1, 0.25, 0.5, 1, 2]); ax.set_yticklabels(['0.1', '0.25', '0.5', '1', '2']); ax.minorticks_off()
ax.set_xticks(range(len(KT))); ax.set_xticklabels(KT); ax.set_xlabel('Number of permanent sensors'); ax.set_ylabel('Error ratio: sites spread along\nthe pattern / random sites')
grid(ax); ax.legend(frameon=False, loc='upper right'); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig4_siting_matched.pdf')); plt.close(fig)

# ---------------- Fig 5: calibration gain against logger bias (k = 8, sd_e = 0.1 K)
LG = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'logger', 'logger_*.csv'))])
g = LG[(LG.k == 8) & (LG.sd_e.isin([0.0, 0.1]))].groupby(['city', 'sd_b', 'sd_e'])[['uncalibrated', 'calibrated']].mean().reset_index()
g = g[(g.sd_e == 0.1) | ((g.sd_b == 0) & (g.sd_e == 0))]; g = g[~((g.sd_b == 0) & (g.sd_e == 0.1))]; g['d'] = g.calibrated - g.uncalibrated
fig, ax = plt.subplots(figsize=(W1, 2.7))
ax.text(0.21, 0.225, 'reference level', ha='left', va='top', fontsize=6.5, color=INK2)   # audit A11: no signed-bias band on an SD axis
for c in EU + US:
    h = g[g.city == c].sort_values('sd_b'); col = C2 if c in US else GRAY
    ax.plot(h.sd_b, h.d, color=col, lw=1.0 if c in EU else 1.4, alpha=0.8, ls='-' if c in EU else '--')
    if c in ('Birmingham', 'Basel'): ax.text(0.51, h.d.iloc[-1], nm(c), fontsize=6.5, color=INK2, va='center')
mean = g[g.city.isin(EU)].groupby('sd_b').d.mean(); ax.plot(mean.index, mean.values, color=C1, lw=2.2, label='Mean of nine European cities')
ax.plot([], [], color=GRAY, lw=1, label='European city'); ax.plot([], [], color=C2, lw=1.4, ls='--', label='US city')
ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0.2, color=INK2, lw=0.6, ls=':')
ax.set_xlabel('SD of the fixed bias of each campaign logger (K)'); ax.set_ylabel('Calibrated minus uncalibrated\nerror at 8 sensors (K)')
ax.set_xlim(-0.01, 0.86); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5]); grid(ax); ax.legend(frameon=False, loc='lower right', fontsize=6.3, bbox_to_anchor=(1.02, 0.0)); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig5_logger_bias.pdf')); plt.close(fig)

# ---------------- Fig 6: loggers against nights (calibrated error, k = 8, mean of nine European cities)
SZ = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'campaign_size', 'size_*.csv'))]); SZ['loggers'] = SZ.loggers.astype(str)
s = SZ[(SZ.k == 8) & SZ.city.isin(EU)].groupby(['city', 'loggers', 'nights']).calibrated.mean().groupby(['loggers', 'nights']).mean().reset_index()
fig, ax = plt.subplots(figsize=(W1, 2.6)); ramp = {'10': '#84b9f3', '20': '#338ced', '40': '#1b64be', 'all': '#0e3d7e'}
for m in ['10', '20', '40', 'all']:
    h = s[s.loggers == m].sort_values('nights'); ax.plot(h.nights, h.calibrated, color=ramp[m], marker='o', ms=4)
    dy = {'20': 0.006, '40': -0.006}.get(m, 0.0)
    ax.text(31.5, h.calibrated.iloc[-1] + dy, 'all sites' if m == 'all' else f'{m} loggers', fontsize=6.8, color=INK2, va='center')
ax.set_xscale('log'); ax.set_xticks([1, 3, 7, 14, 30]); ax.set_xticklabels([1, 3, 7, 14, 30]); ax.set_xlim(0.8, 60)
ax.set_xlabel('Campaign length (nights)'); ax.set_ylabel('Night-time error at 8 sensors,\ncalibrated (K)'); grid(ax)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig6_loggers_nights.pdf')); plt.close(fig)

# ---------------- Fig 7: left-out spatial block: error at the block relative to the campaign design
LDr = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'ldo', 'ldo_*.csv'))]); LD = LDr.groupby(['city', 'design', 'source', 'k']).rmse.mean()
NB = LDr[LDr.design == 'campaign_greedy_idw'].groupby(['city', 'k']).block.nunique()   # audit A06: only cities where all five blocks are feasible
fig, ax = plt.subplots(figsize=(W1, 2.7)); series = [('Free maps, map-based', C1, 'free'), ('Campaign pattern\nextended by maps', C3, 'ext'), ('Random sites', GRAY, 'rnd')]
for (lab, col, key), o in zip(series, [-0.22, 0, 0.22]):
    for xi, k in enumerate(KT):
        vals = {}
        for c in EU + US:
            if NB.get((c, k), 0) < 5: continue
            try:
                camp = LD[(c, 'campaign_greedy_idw', 'campaign_7', k)]
                v = {'free': LD[(c, 'map_based', free_src(c, k), k)], 'ext': LD[(c, 'map_based', 'campaign_7_extended', k)], 'rnd': LD[(c, 'random', 'none', k)]}[key]
                vals[c] = v / camp
            except KeyError: pass
        eu = [v for c, v in vals.items() if c in EU]; us = [v for c, v in vals.items() if c in US]
        ax.scatter(xi + o + jitter(len(eu), 0.06), eu, s=10, color=col, alpha=0.55, lw=0)
        ax.scatter(xi + o + np.array([-0.04, 0.04])[:len(us)], us, s=13, facecolor='white', edgecolor=col, lw=1.1, marker='D')
        ax.plot([xi + o - 0.08, xi + o + 0.08], [np.median(eu)] * 2, color=col, lw=2.2, solid_capstyle='round')
    ax.plot([], [], color=col, lw=2.2, label=lab)
ax.axhline(1, color=INK2, lw=0.8); ax.set_xticks(range(len(KT))); ax.set_xticklabels(KT); ax.set_xlabel('Number of permanent sensors')
ax.set_ylabel('Error in the left-out block,\nrelative to the campaign design'); ax.set_ylim(0.55, 1.75); grid(ax); ax.legend(frameon=False, loc='upper right', fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig7_left_out_district.pdf')); plt.close(fig)
print('figures written to', OUT, sorted(os.listdir(OUT)))

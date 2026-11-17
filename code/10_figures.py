"""10_figures.py - main figures from results/multicity (settings v6). Usage: python3 10_figures.py <multicity_dir> <fig_dir>"""
import sys, os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
BLUE, ORANGE, AQUA, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED, 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK, 'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
CITIES = ['Zurich', 'Basel', 'Turku', 'Bern', 'Freiburg', 'Biel', 'NoviSad', 'Amsterdam', 'Birmingham']; NAME = {'NoviSad': 'Novi Sad'}
M = {c: json.load(open(os.path.join(src, f'meta_{c}.json'))) for c in CITIES}
def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(os.path.join(out, f'{name}.{ext}'))
    plt.close(fig)

# ---- Figure 1: error against number of sensors, one panel per city
fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.6), sharex=True); ser = [('random_mean', 'No local data (random choice)', ORANGE, 'o'), ('campaign_1', '1-night campaign', AQUA, '^'), ('campaign_7', '7-night campaign', BLUE, 's')]
for ax, c in zip(axes.ravel(), CITIES):
    cu = {n: v[1:] for n, v in M[c]['curves'].items()}; me = M[c]['meta']; k = np.arange(2, len(cu['ceiling']) + 2)   # from two sensors: a single sensor cannot be reconstructed from another chosen site
    ax.axhline(me['full_rmse_idw'], color=MUTED, lw=0.9, ls=':', zorder=1)
    for key, lab, col, mk in ser: ax.plot(k, cu[key], color=col, lw=1.6, marker=mk, ms=3.2, markevery=[i for i in range(len(k)) if k[i] in (1, 2, 4, 8, 16, 32)], mec='white', mew=0.5, zorder=3)
    ax.plot(k, cu['ceiling'], color=INK, lw=1.1, ls='--', zorder=2)
    ax.set_xscale('log', base=2); ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels(['2', '4', '8', '16', '32']); ax.minorticks_off()
    ax.set_title(f"{NAME.get(c, c)}  ({me['n_candidates']} sites, {me['year']})", fontsize=8, loc='left', color=INK)
    lo = min(cu['ceiling']); hi = max(cu['random_mean'][0], cu['campaign_1'][0]); ax.set_ylim(lo - 0.04, hi + 0.04)
for ax in axes[-1]: ax.set_xlabel('Number of sensors kept')
for ax in axes[:, 0]: ax.set_ylabel('Night-time RMSE (K)')
h = [Line2D([], [], color=col, lw=1.6, marker=mk, ms=4, mec='white', mew=0.5, label=lab) for _, lab, col, mk in ser] + \
    [Line2D([], [], color=INK, lw=1.1, ls='--', label='Greedy reference (test period)'), Line2D([], [], color=MUTED, lw=0.9, ls=':', label='Full network')]
fig.legend(handles=h, loc='upper center', ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.965)); save(fig, 'fig1_error_vs_sensors')

# ---- Figure 2: gap to the best possible choice, by rule
G = pd.read_csv(os.path.join(src, 'table_gap_by_city.csv')); G = G[G.city.isin(CITIES)]
import glob
_S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(src, 'secondary_*.csv')) + glob.glob(os.path.join(src, 'medoid_*.csv'))]); _g = _S[_S.city.isin(CITIES)].groupby(['city', 'rule', 'k']).rmse.mean().unstack('rule')
_m = (_g['7-night medoids'] - _g['greedy on test period']).dropna().unstack('k'); _m.columns = [str(int(c)) for c in _m.columns]; G = pd.concat([G, _m.reset_index().assign(rule='7-night medoids')], ignore_index=True)
ROWS = [('random', 'Random', ORANGE), ('maximum spread', 'Maximum spread', ORANGE), ('land-cover strata', 'Land-cover strata', ORANGE), ('edge rule', 'Urban-edge rule', ORANGE),
        ('map clusters', 'Map clusters', ORANGE), ('climate-zone strata', 'Climate-zone strata', ORANGE), ('learned value', 'Learned from other cities', ORANGE),
        ('same-season history', 'Earlier summers', AQUA), ('1-night campaign', '1-night campaign', BLUE), ('7-night campaign', '7-night campaign', BLUE), ('30-night campaign', '30-night campaign', BLUE), ('7-night medoids', '7-night temperature medoids', BLUE)]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.8), sharey=True, sharex=True)
for ax, k in zip(axes, ['4', '8', '16']):
    for i, (r, lab, col) in enumerate(ROWS):
        v = G[G.rule == r][k].dropna().values; y = len(ROWS) - 1 - i
        ax.scatter(v, np.full(len(v), y), s=9, color=col, alpha=0.35, lw=0, zorder=2)
        ax.scatter([v.mean()], [y], s=46, marker='D', color=col, edgecolor='white', lw=0.8, zorder=3)
    ax.axvline(0, color=INK, lw=0.8); ax.set_title(f'{k} sensors', fontsize=8, loc='left'); ax.set_xlabel('Gap to greedy reference (K)'); ax.grid(axis='y', visible=False)
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([lab for _, lab, _ in ROWS][::-1]); ax.set_xlim(-0.03, 0.62)
    for yy in (4.5, 3.5): ax.axhline(yy, color=GRID, lw=0.8)
h = [Line2D([], [], marker='D', ls='', color=ORANGE, mec='white', ms=6, label='No local data'), Line2D([], [], marker='D', ls='', color=AQUA, mec='white', ms=6, label='Earlier summers of record'),
     Line2D([], [], marker='D', ls='', color=BLUE, mec='white', ms=6, label='Campaign before the season'), Line2D([], [], marker='o', ls='', color=MUTED, alpha=0.5, ms=3.5, label='One city'), Line2D([], [], marker='D', ls='', color=MUTED, mec='white', ms=6, label='Mean of cities')]
fig.legend(handles=h, loc='upper center', ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, 1.02), columnspacing=1.2, handletextpad=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, 'fig2_gap_by_rule')

# ---- Figure 3: sensors needed
fig, ax = plt.subplots(figsize=(4.8, 3.5)); S = [('ceiling', 'Greedy reference', INK, 'o'), ('campaign_7', '7-night campaign', BLUE, 's'), ('random_mean', 'No local data (random)', ORANGE, 'o')]
for i, c in enumerate(CITIES[::-1]):
    n = {key: next((kk for kk, v in enumerate(M[c]['curves'][key], 1) if kk >= 2 and v <= 1.2 * M[c]['meta']['full_rmse_idw']), None) for key, *_ in S}; xs = [n[k] for k, *_ in S]; ax.plot([min(xs), max(xs)], [i, i], color=GRID, lw=2.2, zorder=1, solid_capstyle='round')
    for (key, lab, col, mk), dy in zip(S, (0.14, -0.14, 0)):
        ax.scatter([n[key]], [i + (dy if n['ceiling'] == n['campaign_7'] and key != 'random_mean' else 0)], s=40, marker=mk, color='white' if key == 'ceiling' else col, edgecolor=col, lw=1.2, zorder=3)
    ax.text(max(xs) * 1.14, i, str(n['random_mean']), va='center', fontsize=7.5, color=MUTED)
ax.set_xscale('log', base=2); ax.set_xticks([2, 4, 8, 16, 32]); ax.set_xticklabels(['2', '4', '8', '16', '32']); ax.minorticks_off(); ax.set_xlim(1.6, 40)
ax.set_yticks(range(len(CITIES))); ax.set_yticklabels([NAME.get(c, c) for c in CITIES[::-1]]); ax.grid(axis='y', visible=False)
ax.set_xlabel("Sensors needed to come within 20% of\nthe full network's night-time error")
ax.legend(handles=[Line2D([], [], marker=mk, ls='', color=col, mfc='white' if key == 'ceiling' else col, mew=1.2, ms=6, label=lab) for key, lab, col, mk in S], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5, columnspacing=1.2, handletextpad=0.3)
fig.tight_layout(); save(fig, 'fig3_sensors_needed')
print('saved', sorted(os.listdir(out)))

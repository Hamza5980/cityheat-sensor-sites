"""19_fig_wins.py - heatmap of the number of cities won, replacing the wins table (settings v11 results; no new runs).
  python3 19_fig_wins.py <multicity_v11_dir> <fig_dir>
A cell shows in how many cities the first choice had lower night-time RMSE than the second, out of the cities compared;
colour is the share of cities won (orange below one half, grey at one half, blue above); * marks a two-sided sign test p < 0.05."""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.stats import binomtest
R, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
BLUE, ORANGE, INK, MUTED, NEUTRAL = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#efeeea'
plt.rcParams.update({'font.size': 7.5, 'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK, 'savefig.dpi': 300, 'figure.facecolor': 'white'})
P = ['Zurich', 'Basel', 'Turku', 'Bern', 'Freiburg', 'Biel', 'NoviSad', 'Amsterdam', 'Birmingham']; KS = [2, 4, 8, 16, 32]
T = pd.read_csv(os.path.join(R, 'table_tests.csv'))
S = pd.concat([pd.read_csv(os.path.join(R, f'scores_{c}.csv')) for c in P]); MD = pd.concat([pd.read_csv(os.path.join(R, f'medoid_{c}.csv')) for c in P])
camp = S[S.rule == '7-night campaign'].groupby(['city', 'k']).rmse_idw.mean(); rand = S[S.rule == 'random'].groupby(['city', 'k']).rmse_idw.mean()
med = MD[MD.rule == '7-night medoids'].groupby(['city', 'k']).rmse.mean()
def pair(a, b):
    o = {}
    for k in KS:
        d = (a.xs(k, level='k') - b.xs(k, level='k')).dropna(); n = int((d != 0).sum()); w = int((d < 0).sum())
        if len(d): o[k] = (w, len(d), binomtest(w, n).pvalue if n else 1.0)
    return o
def tab(a, b):
    x = T[(T.a == a) & (T.b == b)].set_index('k'); return {k: (int(x.a_wins[k]), int(x.n_cities[k]), float(x.sign_p[k])) for k in KS if k in x.index}
G = [('Without local data, against random choice', [('Maximum spread', tab('maximum spread', 'random')), ('Land-cover strata', tab('land-cover strata', 'random')),
       ('Urban-edge rule', tab('edge rule', 'random')), ('Map clusters', tab('map clusters', 'random')), ('Climate-zone strata', tab('climate-zone strata', 'random')),
       ('Learned from other cities', tab('learned value', 'random'))]),
     ('With local data, against random choice', [('1-night campaign', tab('1-night campaign', 'random')), ('7-night campaign', tab('7-night campaign', 'random')),
       ('30-night campaign', tab('30-night campaign', 'random')), ('Earlier summers', tab('same-season history', 'random')), ('7-night temperature medoids', pair(med, rand))]),
     ('Head to head', [('7 nights vs maximum spread', tab('7-night campaign', 'maximum spread')), ('7 nights vs 7-night medoids', pair(camp, med)),
       ('7 nights vs 1 night', tab('7-night campaign', '1-night campaign')), ('30 nights vs 7 nights', tab('30-night campaign', '7-night campaign'))])]
cmap = LinearSegmentedColormap.from_list('wins', [ORANGE, NEUTRAL, BLUE])
def ink_for(rgb):
    lum = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    L = 0.2126 * lum(rgb[0]) + 0.7152 * lum(rgb[1]) + 0.0722 * lum(rgb[2]); return 'white' if L < 0.30 else INK
U, HH, W = 0.158, 0.8, 3.5                      # inches per row, header height in rows, figure width (one IEEE column)
nrow = sum(len(r) for _, r in G); H = nrow + len(G) * HH; top, bottom = 0.34, 0.42
fig = plt.figure(figsize=(W, H * U + top + bottom)); fh = H * U + top + bottom
ax = fig.add_axes([0.505, bottom / fh, 0.485, H * U / fh]); xl = -0.505 * W / (0.485 * W / len(KS))   # left edge of the figure in data units
y = 0
for title, rr in G:
    ax.text(xl + 0.05, y + HH * 0.58, title, ha='left', va='center', fontsize=7, fontweight='bold', color=INK, clip_on=False); y += HH
    for lab, d in rr:
        ax.text(-0.12, y + 0.5, lab, ha='right', va='center', fontsize=7, color=INK, clip_on=False)
        for j, k in enumerate(KS):
            if k not in d: continue
            w, n, p = d[k]; col = cmap(w / n)
            ax.add_patch(plt.Rectangle((j + 0.04, y + 0.06), 0.92, 0.88, facecolor=col, edgecolor='none'))
            ax.text(j + 0.5, y + 0.52, f'{w}/{n}' + ('*' if p < 0.05 else ''), ha='center', va='center', fontsize=6.5, color=ink_for(to_rgb(col)), fontweight='bold' if p < 0.05 else 'normal')
        y += 1
ax.set_xlim(0, len(KS)); ax.set_ylim(H, 0); ax.set_xticks([j + 0.5 for j in range(len(KS))]); ax.set_xticklabels([str(k) for k in KS], fontsize=7)
ax.xaxis.tick_top(); ax.xaxis.set_label_position('top'); ax.set_xlabel('Number of sensors', fontsize=7, labelpad=3); ax.set_yticks([]); ax.tick_params(axis='x', length=0, colors=INK, pad=1.5)
for s_ in ax.spines.values(): s_.set_visible(False)
cb = fig.add_axes([0.505 + 0.04 * 0.485, 0.13 / fh, 0.42 * 0.485, 0.075 / fh]); cb.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto', cmap=cmap, extent=(0, 1, 0, 1))
cb.set_yticks([]); cb.set_xticks([0, 0.5, 1]); cb.set_xticklabels(['0', '½', 'all'], fontsize=6.3); cb.tick_params(length=1.5, pad=1, colors=MUTED)
for s_ in cb.spines.values(): s_.set_visible(False)
fig.text(0.505 + 0.48 * 0.485, 0.165 / fh, 'Share of cities won', ha='left', va='center', fontsize=6.3, color=MUTED)
fig.text(0.02, 0.165 / fh, 'Cells: cities won / compared\n* two-sided sign test, p < 0.05', ha='left', va='center', fontsize=6.3, color=MUTED, linespacing=1.3)
fig.savefig(os.path.join(out, 'fig_wins_heatmap.png'), dpi=300); fig.savefig(os.path.join(out, 'fig_wins_heatmap.pdf')); plt.close(fig)
for title, rr in G:
    print(title)
    for lab, d in rr: print('  ', f'{lab:38s}', '  '.join(f'{d[k][0]}/{d[k][1]}{"*" if d[k][2] < 0.05 else " "}' if k in d else '  -  ' for k in KS))

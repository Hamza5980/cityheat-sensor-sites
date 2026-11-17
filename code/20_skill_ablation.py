"""20_skill_ablation.py - skill relative to random choice, and the ablation table (settings v11 results; no new runs).
  python3 20_skill_ablation.py <multicity_v11_dir> <multicity_single_start_dir>
Reads per-city result files only and writes table_skill.csv and table_ablation.csv into <multicity_v11_dir>.
Skill of a rule = 100 * (1 - error of the rule / mean error of 200 random draws), per city, then averaged over cities.
Ablation: one element of the full design changed at a time, 8 sensors, compared city by city with the full design."""
import sys, os, numpy as np, pandas as pd
R, OLD = sys.argv[1:3]
P = ['Zurich', 'Basel', 'Turku', 'Bern', 'Freiburg', 'Biel', 'NoviSad', 'Amsterdam', 'Birmingham']; KS = [2, 4, 8, 16, 32]; K = 8
rd = lambda d, f: pd.concat([pd.read_csv(os.path.join(d, f.format(c))) for c in P], ignore_index=True)
S, MD, SE, PA = rd(R, 'scores_{}.csv'), rd(R, 'medoid_{}.csv'), rd(R, 'secondary_{}.csv'), rd(R, 'review_partial_{}.csv')
L = pd.read_csv(os.path.join(R, 'scores_learned.csv')); L = L[L.city.isin(P)]
OS = rd(OLD, 'scores_{}.csv')
SN = pd.read_csv(os.path.join(R, 'season_campaign_scores.csv')); SN = SN[SN.city.isin(P) & (SN.days == 7) & (SN.k == K)]

# ---- skill relative to random choice (IDW, night-time RMSE)
E = pd.concat([S[['city', 'rule', 'k', 'rmse_idw']], L[['city', 'rule', 'k', 'rmse_idw']],
               MD.rename(columns={'rmse': 'rmse_idw'})[['city', 'rule', 'k', 'rmse_idw']]]).groupby(['rule', 'city', 'k']).rmse_idw.mean()   # mean over the eight campaigns where a rule has several
rand = E['random']; rows = []
for rule in E.index.get_level_values('rule').unique():
    if rule == 'random': continue
    sk = (100 * (1 - E[rule] / rand.reindex(E[rule].index))).dropna()
    for k in KS:
        if k not in sk.index.get_level_values('k'): continue
        v = sk.xs(k, level='k')
        rows.append(dict(rule=rule, k=k, skill_pct=float(v.mean()), n_cities=len(v), min_pct=float(v.min()), max_pct=float(v.max())))
SK = pd.DataFrame(rows); SK.to_csv(os.path.join(R, 'table_skill.csv'), index=False)

# ---- ablation at 8 sensors
def pc(df, rule, col): x = df[(df.rule == rule) & (df.k == K)]; return x.groupby('city')[col].mean()
full_off, full_idw = pc(S, '7-night campaign', 'rmse_offset_own'), pc(S, '7-night campaign', 'rmse_idw')
def row(block, variant, v, ref, compared):
    v = v.dropna(); r = ref.reindex(v.index); d = v - r
    return dict(block=block, variant=variant, n_cities=len(v), rmse=float(v.mean()), delta_K=float(d.mean()), delta_pct=float((100 * (v / r - 1)).mean()),
                worse_in=int((d > 0).sum()), better_in=int((d < 0).sum()), compared_with=compared)
A = [dict(block='Full design', variant='7-night late-spring campaign at all candidate sites; error-minimising choice from the best pair; site offsets', n_cities=len(full_off),
          rmse=float(full_off.mean()), delta_K=0.0, delta_pct=0.0, worse_in=np.nan, better_in=np.nan, compared_with='-'),
     row('Use of the campaign', 'Without site offsets', full_idw, full_off, 'full design'),
     row('Use of the campaign', 'Random sites, with site offsets', pc(SE, 'random', 'rmse_off'), full_off, 'full design'),
     row('Use of the campaign', 'Random sites, without site offsets', pc(SE, 'random', 'rmse'), full_off, 'full design'),
     row('Use of the campaign', 'Temperature medoids instead of error minimisation', pc(MD, '7-night medoids', 'rmse_off'), full_off, 'full design'),
     row('Campaign length', '1 night', pc(S, '1-night campaign', 'rmse_offset_own'), full_off, 'full design'),
     row('Campaign length', '30 nights', pc(S, '30-night campaign', 'rmse_offset_own'), full_off, 'full design')]
for m in (20, 10):
    A.append(row('Campaign coverage', f'Temporary sensors at {m} sites', PA[(PA.m == m) & (PA.k == K)].groupby('city').rmse.mean(), full_idw, 'full design without offsets'))
late = SN[SN.window == 'late spring'].groupby('city').rmse_offset.mean()
for w in ['previous summer', 'early spring', 'previous autumn', 'winter']:
    A.append(row('Campaign season', w, SN[SN.window == w].groupby('city').rmse_offset.mean(), late, 'late spring in the same cities'))
A.append(row('Start of the selection', 'Single best site instead of best pair', pc(OS, '7-night campaign', 'rmse_offset_own'), full_off, 'full design'))
T = pd.DataFrame(A); T.to_csv(os.path.join(R, 'table_ablation.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print('check: late spring (season runs) minus main 7-night campaign, max abs per city:', float((late - full_off.reindex(late.index)).abs().max()))
print(T.round(3).to_string(index=False))
print(SK[SK.k == 8].round(1).to_string(index=False))

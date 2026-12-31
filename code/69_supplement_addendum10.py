#!/usr/bin/env python3
"""69_supplement_addendum10.py - Supplementary Tables S21 to S25 from results/v13/addendum10 (settings addendum 10).
Run from the 'City Heat' folder after 68_addendum10.py (E1 per city, E2 per city, E3, E4, summary):
  python3 code/69_supplement_addendum10.py
Writes Paper - Building and Environment/supplement/tab_S21.tex ... tab_S25.tex"""
import os, json, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, 'results', 'v13', 'addendum10'); OUT = os.path.join(ROOT, 'Paper - Building and Environment', 'supplement')
EU = ['Amsterdam', 'Basel', 'Bern', 'Biel', 'Birmingham', 'Freiburg', 'NoviSad', 'Turku', 'Zurich']; US = ['Madison', 'TwinCities']
NAME = dict(NoviSad='Novi Sad', TwinCities='Twin Cities'); nm = lambda c: NAME.get(c, c)
f2 = lambda v: '--' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.2f}'
def fp(p): return '--' if not np.isfinite(p) else (f'{p:.3f}' if p < 0.01 else f'{p:.2f}')
def kk(v): return '--' if v is None or (isinstance(v, float) and np.isnan(v)) else str(int(v))
def write(name, s): open(os.path.join(OUT, name), 'w').write(s); print('wrote', name)

# ---------------------------------------------------------------- S21 climate-zone strata
E1 = pd.concat([pd.read_csv(os.path.join(A, f'E1_{c}.csv')) for c in EU + US]); S1 = pd.read_csv(os.path.join(A, 'E1_summary.csv'))
L = [r'\begin{table}[!htbp]', r'\caption{Climate-zone strata (settings addendum 10): error minus the error of the comparator (K) at $k = 2, 4, 8, 16$ sensors. Negative: climate-zone strata better; $^{*}$: the day-block bootstrap 95\% interval excludes zero.}',
     r'\label{tab:S21}', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}l' + 'rrrr' * 3 + '@{}}', r'\toprule',
     r' & \multicolumn{4}{c}{Z1: vs random sites, plain IDW} & \multicolumn{4}{c}{Z2: vs free-map design} & \multicolumn{4}{c}{Z3: vs campaign design} \\',
     r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}', 'City' + ' & 2 & 4 & 8 & 16' * 3 + r' \\', r'\midrule']
for c in EU + US:
    if c == 'Madison': L.append(r'\midrule')
    cells = []
    for con in ('Z1', 'Z2', 'Z3'):
        for k in (2, 4, 8, 16):
            j = E1[(E1.city == c) & (E1.contrast == con) & (E1.k == k)]
            cells.append('--' if j.empty else f"{j['diff'].iloc[0]:.2f}".replace('-0.00', '0.00') + ('$^{*}$' if bool(j.excludes_zero.iloc[0]) else ''))
    L.append(nm(c) + ' & ' + ' & '.join(cells) + r' \\')
L.append(r'\midrule')
row = []
for con in ('Z1', 'Z2', 'Z3'):
    for k in (2, 4, 8, 16):
        r = S1[(S1.set == 'Europe') & (S1.contrast == con) & (S1.k == k)].iloc[0]; row.append(f'{int(r.n_better)}/{int(r.n_worse)}')
L.append(r'Europe: better/worse & ' + ' & '.join(row) + r' \\')
row = []
for con in ('Z1', 'Z2', 'Z3'):
    for k in (2, 4, 8, 16):
        r = S1[(S1.set == 'Europe') & (S1.contrast == con) & (S1.k == k)].iloc[0]; row.append(fp(r.p_sign))
L.append(r'\quad sign-test $p$ & ' + ' & '.join(row) + r' \\')
row = []
for con in ('Z1', 'Z2', 'Z3'):
    for k in (2, 4, 8, 16):
        r = S1[(S1.set == 'Europe') & (S1.contrast == con) & (S1.k == k)].iloc[0]; row.append(f'{r.median_ratio:.2f}')
L.append(r'\quad median error ratio & ' + ' & '.join(row) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', '',
      r'\smallskip\parbox{\textwidth}{\footnotesize Climate-zone strata: $k$ sites shared across the candidates\textquotesingle{} local climate zones (Global LCZ map v3 at each site) in proportion to the number of candidates in each zone; zones are filled in order of their quota; the first site of all is the most central candidate of the first zone, and every later site is the candidate of its zone farthest from the sites already chosen. Z1 uses plain IDW for both designs; Z2 and Z3 map the climate-zone sites with the map-based reconstruction and the free source of the free-map design at that size. The rule was run in an earlier stage of the study with plain IDW and was rerun unchanged here; the sign tests are unadjusted and descriptive.}',
      r'\end{table}', '']
write('tab_S21.tex', '\n'.join(L))

# ---------------------------------------------------------------- S22 without Zurich and Turku
E3 = pd.read_csv(os.path.join(A, 'E3_summary.csv'))
LAB = dict(P1='P1: free maps vs random', P2='P2: free maps vs campaign', P3='P3: calibrated vs not', P4='P4: free maps vs campaign, block')
L = [r'\begin{table}[!htbp]', r'\caption{Primary contrasts over the nine European cities and over the seven without Zurich and Turku (settings addendum 10): cities in which the first design has the lower / higher error, with the sign-test and Wilcoxon $p$ (unadjusted).}',
     r'\label{tab:S22}', r'\centering\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}llcccc@{}}', r'\toprule', r'Contrast & Cities & $k = 2$ & $k = 4$ & $k = 8$ & $k = 16$ \\', r'\midrule']
for con in ('P1', 'P2', 'P3', 'P4'):
    for i, (st, lab) in enumerate((('nine', 'nine'), ('seven', 'seven'))):
        cells = []
        for k in (2, 4, 8, 16):
            j = E3[(E3.set == st) & (E3.contrast == con) & (E3.k == k)]
            if j.empty: cells.append('--'); continue
            r = j.iloc[0]; cells.append(f'{int(r.n_better)}/{int(r.n_worse)} ({fp(r.p_sign)}; {fp(r.p_wilcoxon)})')
        L.append((LAB[con] if i == 0 else '') + f' & {lab} & ' + ' & '.join(cells) + r' \\')
    if con != 'P4': L.append(r'\addlinespace')
L += [r'\bottomrule', r'\end{tabular}', '', r'\smallskip\parbox{\textwidth}{\footnotesize From the per-city results of the main analysis, unchanged. P4 at $k = 16$: the cities with all five blocks feasible (six of nine; four of seven). In Zurich no free source agreed with the night pattern, and Turku\textquotesingle s coordinates are rounded to about 100\,m.}', r'\end{table}', '']
write('tab_S22.tex', '\n'.join(L))

# ---------------------------------------------------------------- S23 calibrated full-network benchmark
L = [r'\begin{table}[!htbp]', r'\caption{Sensors needed to stay within a tolerance of the full network\textquotesingle s error, against the full network mapped by plain IDW (main text, Table 2) and against the full network calibrated with the same 7-night campaign (settings addendum 10). (a) Both benchmarks at 20\%; (b) the calibrated network at 10\% and 30\%.}',
     r'\label{tab:S23}', r'\centering\footnotesize\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{@{}lcc' + 'cccc' * 2 + '@{}}', r'\toprule',
     r'\multicolumn{11}{@{}l}{(a) At a tolerance of 20\%} \\', r' & \multicolumn{2}{c}{Full network (K)} & \multicolumn{4}{c}{Against plain IDW} & \multicolumn{4}{c}{Against calibrated network} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-11}',
     r'City & IDW & Calibrated & Random & Campaign & \hd{Campaign\\+ offsets} & \hd{Free\\maps} & Random & Campaign & \hd{Campaign\\+ offsets} & \hd{Free\\maps} \\', r'\midrule']
C = ['random', 'campaign7_idw', 'campaign7_offsets', 'free_fused_mapbased']
for c in EU + US:
    if c == 'Madison': L.append(r'\midrule')
    r = json.load(open(os.path.join(A, f'E2_{c}.json')))
    L.append(f"{nm(c)} & {r['full_idw']:.2f} & {r['full_cal']:.2f} & " + ' & '.join(kk(r['need_idw'][x]['0.2']) for x in C) + ' & ' + ' & '.join(kk(r['need_cal'][x]['0.2']) for x in C) + r' \\')
L += [r'\midrule', r'\multicolumn{11}{@{}l}{(b) Against the calibrated network at a tolerance of 10\% and 30\%} \\', r' & \multicolumn{2}{c}{} & \multicolumn{4}{c}{10\%} & \multicolumn{4}{c}{30\%} \\', r'\cmidrule(lr){4-7}\cmidrule(l){8-11}', r'City & & & Random & Campaign & \hd{Campaign\\+ offsets} & \hd{Free\\maps} & Random & Campaign & \hd{Campaign\\+ offsets} & \hd{Free\\maps} \\', r'\midrule']
for c in EU + US:
    if c == 'Madison': L.append(r'\midrule')
    r = json.load(open(os.path.join(A, f'E2_{c}.json')))
    L.append(f"{nm(c)} & & & " + ' & '.join(kk(r['need_cal'][x]['0.1']) for x in C) + ' & ' + ' & '.join(kk(r['need_cal'][x]['0.3']) for x in C) + r' \\')
T2 = pd.read_csv(os.path.join(A, 'E2_summary.csv'))
med = {t: T2[T2.tol == t].cal_k_campaign7_offsets for t in (0.1, 0.2, 0.3)}
L.append(r'\midrule'); L.append(r'\multicolumn{11}{@{}l}{Campaign + offsets, median (range) over the 11 cities: ' + '; '.join(f"{int(100 * t)}\\%: {med[t].median():.0f} ({med[t].min():.0f}--{med[t].max():.0f})" for t in (0.1, 0.2, 0.3)) + r'} \\')
L += [r'\bottomrule', r'\end{tabular}', '', r'\smallskip\parbox{\textwidth}{\footnotesize (a) At a tolerance of 20\%. Calibrated network: every candidate reconstructed from all others by IDW plus the offsets learned with the same full network on each 7-night campaign, mean over the eight campaigns. --: not reached within the networks tested (up to 32 sensors, or $N - 1$). The design curves are those of Table 2. In Birmingham, where early-summer offsets did not carry over, the calibrated network has the higher error.}', r'\end{table}', '']
write('tab_S23.tex', '\n'.join(L))

# ---------------------------------------------------------------- S24 Zurich sensor types
Z = json.load(open(os.path.join(A, 'E4_zurich.json'))); pr = Z['pairs']; by = Z['pattern_by_type']; t0, t1 = Z['types_order']
SRC = dict(lc_regression='Land-cover regression', free_regression='Satellite regression', landsat_day='Landsat day', modis_night='MODIS night', ecostress_night='ECOSTRESS night', fused='Combined map')
L = [r'\begin{table}[!htbp]', r'\caption{Zurich: the two sensor types of the network (settings addendum 10). (a) Co-located pairs at identical coordinates; (b) the test-period night pattern by sensor type; (c) Spearman correlation of each free map with the pattern.}',
     r'\label{tab:S24}', r'\centering\footnotesize', r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', r'\multicolumn{5}{@{}l}{(a) Co-located pairs} \\', r'Pairs & $n$ & \hd{Night RMSD (K)\\median (range)} & \hd{$|$Mean difference$|$ (K)\\median (range)} & \hd{$|$Mean difference$|$\\$\ge$ 1.5\,K} \\', r'\midrule']
for lab, key in (('Same type', 'same'), ('Mixed types', 'mixed')):
    p = pr[key]; L.append(f"{lab} & {p['n']} & {p['rmsd_median']:.2f} ({p['rmsd_range'][0]:.2f}--{p['rmsd_range'][1]:.2f}) & {p['absdiff_median']:.2f} ({p['absdiff_range'][0]:.2f}--{p['absdiff_range'][1]:.2f}) & {p['n_absdiff_ge_1_5K']}" + r' \\')
L += [r'\midrule', r'\multicolumn{5}{@{}l}{(b) Test-period night pattern (K) by sensor type} \\', r'Type & Candidates & Mean & Median & \\', r'\midrule']
for t in (t0, t1): L.append(f"{t} & {by[t]['n']} & {by[t]['mean']:.2f} & {by[t]['median']:.2f} & " + r' \\')
L.append(r'\multicolumn{5}{@{}l}{Difference of means ' + f"{Z['mean_difference_K']:.2f}" + r'\,K; Mann--Whitney $p = ' + f"{Z['mannwhitney_p']:.2f}" + r'$; share of the pattern\textquotesingle s variance carried by the type means ' + f"{100 * Z['type_share_of_pattern_variance']:.0f}" + r'\%} \\')
L += [r'\midrule', r'\multicolumn{5}{@{}l}{(c) Spearman correlation with the test-period pattern} \\', f'Free map & All candidates & Type means removed & Within {t0} & Within {t1}' + r' \\', r'\midrule']
for s, v in Z['agreement'].items():
    L.append(f"{SRC.get(s, s)} & {v['all']['spearman']:.2f} & {v['type_centred']['spearman']:.2f} & {v['within_' + t0]['spearman']:.2f} & {v['within_' + t1]['spearman']:.2f}" + r' \\')
big = [q for q in Z['colocated_pairs'] if abs(q['mean_diff_K']) >= 1.5]; shared = pd.Series([s for q in big for s in q['pair'].split('|')]).value_counts()
L += [r'\bottomrule', r'\end{tabular}', '', r'\smallskip\parbox{\textwidth}{\footnotesize Sensor types from the FAIRUrbTemp measurement metadata; all Zurich stations are listed at 3\,m. Of the ' + str(len(big)) + r' pairs differing by at least 1.5\,K in mean, ' + str(int(shared.iloc[0])) + r' share one station, which differs from the other three stations of its type at the same coordinates. The pattern is used for diagnosis only.}', r'\end{table}', '']
write('tab_S24.tex', '\n'.join(L))

# ---------------------------------------------------------------- S25 weather
W = pd.read_csv(os.path.join(A, 'E4_weather.csv')).set_index('city'); R = pd.read_csv(os.path.join(A, 'E4_weather_corr.csv'))
L = [r'\begin{table}[!htbp]', r'\caption{Night weather of the campaign window and test period (ERA5, medians of night means), the static share of the night pattern and the gain from offsets at 8 sensors (settings addendum 10).}',
     r'\label{tab:S25}', r'\centering\footnotesize', r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
     r' & \multicolumn{2}{c}{Wind (m\,s$^{-1}$)} & \multicolumn{2}{c}{Cloud (\%)} & & \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
     r'City & Campaign & Test & Campaign & Test & \hd{Static\\share} & \hd{Offset gain\\at $k = 8$} \\', r'\midrule']
for c in EU + US:
    if c == 'Madison': L.append(r'\midrule')
    r = W.loc[c]; L.append(f'{nm(c)} & {r.wind_campaign:.1f} & {r.wind_test:.1f} & {r.cloud_campaign:.0f} & {r.cloud_test:.0f} & {r.static_share:.2f} & {r.offset_gain_k8:.2f}' + r' \\')
def rr(y, x): q = R[(R.y == y) & (R.x == x)].iloc[0]; return f'{q.spearman:.2f} ($p = {fp(q.p)}$)'
corr = ('Spearman correlation over the 11 cities (unadjusted): static share with test-period wind ' + rr('static_share', 'wind_test') + ' and cloud ' + rr('static_share', 'cloud_test') +
        '; offset gain with test-period wind ' + rr('offset_gain_k8', 'wind_test') + ' and cloud ' + rr('offset_gain_k8', 'cloud_test') + r'; either with the change from campaign window to test period, $|\rho| \le ' +
        f"{R[(R.x.isin(['wind_change', 'cloud_change'])) & R.y.isin(['static_share', 'offset_gain_k8'])].spearman.abs().max():.2f}" + '$. ')
L += [r'\bottomrule', r'\end{tabular}', '', r'\smallskip\parbox{\textwidth}{\footnotesize ' + corr + r'Night: 22:00--05:00 local. Weather from ERA5 through Open-Meteo at the mean of the public station coordinates. Static share: share of the variance of the hourly night anomalies carried by the test-period static pattern. Offset gain: 1 minus the ratio of the 7-night campaign design\textquotesingle s error with and without offsets at 8 sensors. Descriptive; 11 cities.}', r'\end{table}', '']
write('tab_S25.tex', '\n'.join(L))

# ---------------------------------------------------------------- S26 climate-zone strata with offsets (addendum 10 errors; counts post hoc, addendum 11)
A11 = os.path.join(ROOT, 'results', 'v13', 'addendum11'); H = pd.read_csv(os.path.join(A11, 'H1_lcz_calibrated.csv')); HS = pd.read_csv(os.path.join(A11, 'H1_summary.csv'))
L = [r'\begin{table}[!htbp]', r'\caption{Climate-zone strata and campaign-chosen sites under the same calibration: night-time error (K) with IDW plus the 7-night campaign offsets, climate-zone strata / campaign design (settings addendum 10; the counts are a post hoc summary, addendum 11).}',
     r'\label{tab:S26}', r'\centering\footnotesize', r'\begin{tabular}{@{}lcccc@{}}', r'\toprule', r'City & $k = 2$ & $k = 4$ & $k = 8$ & $k = 16$ \\', r'\midrule']
for c in EU + US:
    if c == 'Madison': L.append(r'\midrule')
    h = H[H.city == c].set_index('k')
    L.append(nm(c) + ' & ' + ' & '.join(f'{h.lcz_offsets[k]:.3f} / {h.campaign_design[k]:.3f}' if k in h.index else '--' for k in (2, 4, 8, 16)) + r' \\')
L.append(r'\midrule')
for g, lab, n in (('Europe', 'Europe: campaign sites better', 9), ('US', 'US: campaign sites better', 2)):
    L.append(lab + ' & ' + ' & '.join(f"{int(HS[(HS.group == g) & (HS.k == k)].campaign_better.iloc[0])} of {n}" for k in (2, 4, 8, 16)) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', '', r'\smallskip\parbox{\textwidth}{\footnotesize Both designs use the same reconstruction (IDW plus offsets from the same 7-night campaigns, mean over the eight), so the comparison isolates the choice of sites. The campaign design chooses its sites by greedy selection on the same campaign. Counts use unrounded errors. Descriptive; no test.}', r'\end{table}', '']
write('tab_S26.tex', '\n'.join(L))

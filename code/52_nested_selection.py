#!/usr/bin/env python3
"""52_nested_selection.py - settings v13 addendum 7, A02: nested leave-one-city-out selection.
For held-out city H and validation city V (both European test cities, V != H), refit lc_regression and free_regression
on the FAIRUrbTemp cities excluding H and V, rebuild V's fused map, and recompute V's errors for the designs the
selectors use (A3 map-based: spread, extremes, strata; A1 plain IDW: strata, spread, greedy on the pattern).
Modes:
  python3 code/52_nested_selection.py check V        reproduce V's single-level errors (training excludes V only) and compare with designs_V.csv
  python3 code/52_nested_selection.py pairs V [H..]  compute and cache results/v13/nested/pairs/V_<V>__H_<H>.csv
  python3 code/52_nested_selection.py summary        nested selection for P1/P2/P4 and C4 -> results/v13/nested/*.csv
"""
import os, sys, glob, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L
R = os.path.join(L.ROOT, 'results', 'v13'); OUT = os.path.join(R, 'nested'); PAIRS = os.path.join(OUT, 'pairs'); os.makedirs(PAIRS, exist_ok=True)
KT = [2, 4, 8, 16]; REG = ['lc_regression', 'free_regression', 'fused']
def T_all():
    f = os.path.join(OUT, 'training_table.pkl')
    if not os.path.exists(f): pickle.dump(L.training_table(L.EU_ALL), open(f, 'wb'))
    return pickle.load(open(f, 'rb'))
def errors(d, S, tag):
    Xt, w, nid = d['Xt'], d['w'], d['nid_t']; rows = []
    for src in REG:
        P = S[src]
        for k in [k for k in KT if k in d['KS']]:
            for rule in ('pattern_spread', 'pattern_extremes', 'pattern_strata'):
                st = L.rule_pattern_spread(P, k) if rule == 'pattern_spread' else (L.rule_pattern_extremes(P, d['D'], k, d['area']) if rule == 'pattern_extremes' else L.rule_pattern_strata(P, k))
                rows.append(dict(family='A3', source=src, siting=rule, recon='pattern', k=k, rmse=ch.score(L.pattern_resid(Xt, nid, P, st)), **tag))
            for rule in ('pattern_strata', 'pattern_spread', 'pattern_greedy_idw'):
                st = L.rule_pattern_strata(P, k) if rule == 'pattern_strata' else (L.rule_pattern_spread(P, k) if rule == 'pattern_spread' else L.rule_pattern_greedy_idw(P, w, k))
                rows.append(dict(family='A1', source=src, siting=rule, recon='idw', k=k, rmse=ch.score(ch.idw_resid(Xt, w, st)), **tag))
    return pd.DataFrame(rows)
mode = sys.argv[1]
if mode in ('check', 'pairs'):
    V = sys.argv[2]; T = T_all(); d = L.design(V); t0 = time.time()
    if mode == 'check':
        e = errors(d, L.nodata_sources(d, T[T.city != V]), dict(V=V, H='none'))
        D = pd.read_csv(os.path.join(R, 'designs', f'designs_{V}.csv'))
        m = e.merge(D[['family', 'source', 'siting', 'recon', 'k', 'rmse']], on=['family', 'source', 'siting', 'recon', 'k'], suffixes=('', '_orig'))
        print(V, len(m), 'designs; max |difference| from designs file:', float((m.rmse - m.rmse_orig).abs().max()), f'({time.time() - t0:.0f} s)')
    else:
        for H in (sys.argv[3:] or [c for c in L.EU_TEST if c != V]):
            f = os.path.join(PAIRS, f'V_{V}__H_{H}.csv')
            if os.path.exists(f): continue
            e = errors(d, L.nodata_sources(d, T[~T.city.isin([H, V])]), dict(V=V, H=H)); e.to_csv(f, index=False)
            print(V, H, len(e), f'{time.time() - t0:.0f} s', flush=True)
elif mode == 'summary':
    from scipy.stats import binomtest, wilcoxon
    NP = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(PAIRS, 'V_*.csv'))]); NP.to_csv(os.path.join(OUT, 'nested_V_errors.csv'), index=False)
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'designs', 'designs_*.csv'))]); D = D[D.city.isin(L.EU_TEST)]
    NOD = ['lc_regression', 'free_regression', 'landsat_day', 'modis_night', 'ecostress_night', 'urbclim', 'fused']
    def test(a, b):
        j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna(); dl = j.a - j.b; nz = dl[dl != 0]; bt = int((nz < 0).sum())
        try: pw = wilcoxon(dl).pvalue
        except ValueError: pw = np.nan
        return dict(n_cities=len(j), n_better=bt, n_worse=int((nz > 0).sum()), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()), mean_diff_K=float(dl.mean()),
                    median_ratio=float((j.a / j.b).median()), p_sign=binomtest(bt, len(nz), 0.5).pvalue if len(nz) else np.nan, p_wilcoxon=pw)
    def v_errors(H, fam_filter):
        """error table city x combo as seen by the selector for H: nested errors for regression sources at V != H, original errors otherwise"""
        base = D[fam_filter(D) & D.source.isin(NOD) & (D.city != H)].copy()
        nest = NP[(NP.H == H) & fam_filter(NP)].rename(columns={'V': 'city'})
        base = base[~base.source.isin(REG)]
        return pd.concat([base[['city', 'family', 'source', 'siting', 'recon', 'k', 'rmse']], nest[['city', 'family', 'source', 'siting', 'recon', 'k', 'rmse']]])
    p1f = lambda X: (X.family == 'A3') & (X.siting == 'pattern_spread') & (X.recon == 'pattern')
    c4f = lambda X: ((X.family == 'A3') & (X.recon == 'pattern') & X.siting.isin(['pattern_spread', 'pattern_extremes', 'pattern_strata'])) | ((X.family == 'A1') & (X.recon == 'idw'))
    own = D[p1f(D) & D.source.isin(NOD)].pivot_table(index=['city', 'k'], columns='source', values='rmse')
    old = pd.read_csv(os.path.join(R, 'stats', 'P1_choices.csv')).set_index(['city', 'k']).chosen
    choice, p1 = [], {}
    for H in L.EU_TEST:
        Ve = v_errors(H, p1f)
        for k in KT:
            means = Ve[Ve.k == k].pivot_table(index='city', columns='source', values='rmse').mean()
            order = sorted([s for s in NOD if s in means.index and np.isfinite(means[s])], key=lambda s: (means[s], NOD.index(s)))
            pick = next(s for s in order if np.isfinite(own.loc[(H, k)].get(s, np.nan)))
            choice.append(dict(k=k, city=H, chosen=pick, original_choice=old[(H, k)], changed=pick != old[(H, k)], other_city_mean_rmse=float(means[pick]), rmse=float(own.loc[(H, k), pick])))
            p1[(H, k)] = float(own.loc[(H, k), pick])
    C = pd.DataFrame(choice); C.to_csv(os.path.join(OUT, 'P1_choices_nested.csv'), index=False)
    sel = lambda f, s, si, r: D[(D.family == f) & (D.source == s) & (D.siting == si) & (D.recon == r)].set_index(['city', 'k']).rmse
    RAND = sel('comparator', 'none', 'random', 'idw'); CAMP = sel('comparator', 'campaign_7', 'campaign_greedy_idw', 'idw_offset_own')
    P = pd.Series(p1); P.index.names = ['city', 'k']
    PP = pd.DataFrame([dict(contrast=c, k=k, **test(P.xs(k, level='k'), (RAND if c == 'P1' else CAMP).xs(k, level='k'))) for k in KT for c in ('P1', 'P2')])
    PP.to_csv(os.path.join(OUT, 'P1_P2_nested.csv'), index=False)
    # P4 at the left-out block with the nested choice
    LD = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'ldo', 'ldo_*.csv'))]).groupby(['city', 'design', 'source', 'k']).rmse.mean()
    p4 = {}; camp4 = {}
    for _, r in C.iterrows():
        key = [i for i in LD.index if i[0] == r.city and i[2] == r.chosen and i[3] == r.k and 'campaign' not in i[1] and i[1] != 'random']
        if key: p4[(r.city, r.k)] = float(LD[key[0]])
        kc = [i for i in LD.index if i[0] == r.city and i[1] == 'campaign_greedy_idw' and i[3] == r.k]
        if kc: camp4[(r.city, r.k)] = float(LD[kc[0]])
    A = pd.Series(p4); A.index.names = ['city', 'k']; B = pd.Series(camp4); B.index.names = ['city', 'k']
    P4 = pd.DataFrame([dict(contrast='P4', k=k, **test(A.xs(k, level='k'), B.xs(k, level='k'))) for k in KT]); P4.to_csv(os.path.join(OUT, 'P4_nested.csv'), index=False)
    # C4 with nested selection over source x rule x mapping
    full = D[D.family == 'reference'].set_index('city').rmse; ownc = D[c4f(D) & D.source.isin(NOD)].copy(); ownc['combo'] = ownc.family + '|' + ownc.source + '|' + ownc.siting + '|' + ownc.recon
    ownv = ownc.pivot_table(index=['city', 'k'], columns='combo', values='rmse'); oldc4 = pd.read_csv(os.path.join(R, 'stats', 'C4.csv')).set_index(['city', 'k']).free_design; rows = []
    for H in L.EU_TEST:
        Ve = v_errors(H, c4f); Ve['combo'] = Ve.family + '|' + Ve.source + '|' + Ve.siting + '|' + Ve.recon
        for k in KT:
            means = Ve[Ve.k == k].pivot_table(index='city', columns='combo', values='rmse').mean()
            pick = [x for x in means.sort_values().index if np.isfinite(ownv.loc[(H, k)].get(x, np.nan))][0]
            fe = float(ownv.loc[(H, k), pick]); ce = float(CAMP[(H, k)])
            rows.append(dict(city=H, k=k, free_design=pick, original=oldc4[(H, k)], changed=pick != oldc4[(H, k)], free_error=fe, campaign_error=ce, diff_K=fe - ce,
                             diff_rel_full=(fe - ce) / float(full[H]), tol10=(fe - ce) / float(full[H]) <= 0.1, tol20=(fe - ce) / float(full[H]) <= 0.2, tol30=(fe - ce) / float(full[H]) <= 0.3))
    C4 = pd.DataFrame(rows); C4.to_csv(os.path.join(OUT, 'C4_nested.csv'), index=False)
    pd.set_option('display.width', 200)
    print('choices changed (P1/P2/P4):', int(C.changed.sum()), 'of', len(C)); print(C[C.changed].to_string(index=False))
    print(PP.round(3).to_string(index=False)); print(P4.round(3).to_string(index=False))
    print('C4 choices changed:', int(C4.changed.sum()), 'of', len(C4), '; within 20% per k:', C4.groupby('k').tol20.sum().to_dict())

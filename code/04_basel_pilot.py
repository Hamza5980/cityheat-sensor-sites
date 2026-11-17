"""04_basel_pilot.py - Gate 2 pilot in Basel (night-time, test period June-August 2022).

Scenarios (no test-period reading enters any selection or calibration):
  A  no local data .......... random (200 draws) and maximum spread. Map-based rules are NOT in this run (map features not built yet).
  B  short campaign ......... greedy on 1, 7 or 30 nights at every candidate site; 8 replicate campaigns ending
                              between 1 April and 31 May 2022 (results averaged over replicates)
  C  full record ............ greedy on all night hours before 1 June 2022 (reference), and on previous summers only
Reconstructions: IDW (power 2) and IDW + station offset (offset = mean IDW residual on the local data used for selection).
Candidates: stations with >= 80% valid night hours in the test period AND in April-May 2022 AND >= 50% before that.
Usage: python3 04_basel_pilot.py <interim_dir> <results_dir>
"""
import sys, os, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
interim, res = sys.argv[1:3]; CITY = 'Basel'; KS = [2, 4, 8, 16, 32]; KMAX = 32; T0 = time.time()
W, inv = ch.load_city(interim, CITY); nm = ch.night_mask(W, CITY); nid = ch.night_id(W, CITY)
t = W.index; test = nm & (nid >= '2022-06-01') & (nid <= '2022-08-31'); camp = nm & (nid >= '2022-04-01') & (nid <= '2022-05-31')
pre = nm & (nid < '2022-06-01'); early = nm & (nid < '2022-04-01')
summers = nm & (((nid >= '2020-06-01') & (nid <= '2020-08-31')) | ((nid >= '2021-06-01') & (nid <= '2021-08-31')))
v = lambda m: W[m].notna().mean()
keep = (v(test) >= 0.8) & (v(camp) >= 0.8) & (v(early) >= 0.5)
W = W.loc[:, keep]; inv = inv.loc[W.columns]; X = W.values.astype(float); N = X.shape[1]
D = ch.dist_km(inv.lat, inv.lon); w = ch.idw_weights(D); Xt = X[test]; gt = np.asarray(nid[test])
print('candidates', N, 'of 215 | test night hours', test.sum(), '| pre-test night hours', pre.sum(), flush=True)

rows = []; RES = {}
def evaluate(scen, rule, order, calib=None, rep=0):
    """score a selection order on the test period for each k; calib = local data used for offsets (None = IDW only)"""
    for k in KS:
        S = order[:k]; R = ch.idw_resid(Xt, w, S)
        rec = dict(scenario=scen, rule=rule, rep=rep, k=k, rmse_idw=ch.score(R), mae_idw=float(np.nanmean(np.nanmean(np.abs(R), 0))))
        if calib is not None:
            Ro = R + ch.offsets(ch.idw_resid(calib, w, S))[None, :]
            rec.update(rmse_offset=ch.score(Ro), mae_offset=float(np.nanmean(np.nanmean(np.abs(Ro), 0))))
            RES[(scen, rule, rep, k, 'offset')] = Ro
        RES[(scen, rule, rep, k, 'idw')] = R; rows.append(rec)

# full network (leave-one-out) reference
Rf = ch.idw_resid(Xt, w, range(N)); Rfo = Rf + ch.offsets(ch.idw_resid(X[pre], w, range(N)))[None, :]
full = dict(rmse_idw=ch.score(Rf), rmse_offset=ch.score(Rfo))
# ---- C: full record
for name, m in [('all prior record', pre), ('prior summers', summers)]:
    for obj, lab in [(ch.score, 'greedy for IDW'), (ch.score_centered, 'greedy for IDW+offset')]:
        o = ch.greedy(X[m], w, KMAX, obj); evaluate(f'C {name}', lab, o, calib=X[m]); print('C', name, lab, round(time.time() - T0), 's', flush=True)
        if name == 'all prior record': RES[('order', lab)] = o
# ---- A: no local data
oms = ch.max_spread(D, KMAX, inv.lat.values, inv.lon.values); evaluate('A no local data', 'maximum spread', oms)
rng = np.random.default_rng(ch.SEED); rnd = {k: [] for k in KS}
for d in range(200):
    p = list(rng.permutation(N)[:KMAX])
    for k in KS: rnd[k].append(ch.score(ch.idw_resid(Xt, w, p[:k])))
for k in KS: rows.append(dict(scenario='A no local data', rule='random (200 draws)', rep=0, k=k, rmse_idw=np.mean(rnd[k]),
                              rmse_idw_p05=np.percentile(rnd[k], 5), rmse_idw_p95=np.percentile(rnd[k], 95)))
print('A done', round(time.time() - T0), 's', flush=True)
# ---- B: short campaigns
nights = pd.DatetimeIndex(sorted(set(nid[camp]))); ends = nights[np.linspace(29, len(nights) - 1, 8).round().astype(int)]
for days in [1, 7, 30]:
    for r, end in enumerate(ends):
        m = nm & (nid > end - pd.Timedelta(days=days)) & (nid <= end); Xc = X[m]
        for obj, lab in [(ch.score, 'greedy for IDW'), (ch.score_centered, 'greedy for IDW+offset')]:
            evaluate(f'B campaign {days:>2} d', lab, ch.greedy(Xc, w, KMAX, obj), calib=Xc, rep=r)
        # same campaign used only to calibrate offsets for sites chosen without data
        evaluate(f'B campaign {days:>2} d', 'maximum spread + offsets', oms, calib=Xc, rep=r)
    print('B', days, 'd', round(time.time() - T0), 's', flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(res, 'basel_pilot_long.csv'), index=False)
# ---- summary tables and gaps vs scenario C (all prior record)
g = df.groupby(['scenario', 'rule', 'k'])[['rmse_idw', 'rmse_offset']].mean().reset_index()
out = {}
for col in ['rmse_idw', 'rmse_offset']:
    out[col] = g.pivot_table(index=['scenario', 'rule'], columns='k', values=col).round(3)
gaps = []
for k in KS:
    refI = RES[('C all prior record', 'greedy for IDW', 0, k, 'idw')]; refO = RES[('C all prior record', 'greedy for IDW+offset', 0, k, 'offset')]
    a = RES[('A no local data', 'maximum spread', 0, k, 'idw')]; lo, hi = ch.boot_diff(a, refI, gt)
    gaps.append(dict(k=k, comparison='IDW: maximum spread minus C greedy', gap=ch.score(a) - ch.score(refI), lo=lo, hi=hi))
    lo, hi = ch.boot_diff(a, refO, gt)
    gaps.append(dict(k=k, comparison='uncalibrated maximum spread (IDW) minus C greedy (IDW+offset)', gap=ch.score(a) - ch.score(refO), lo=lo, hi=hi))
    for days in [1, 7, 30]:
        for lab, kind, ref in [('greedy for IDW', 'idw', refI), ('greedy for IDW+offset', 'offset', refO)]:
            reps = [RES[(f'B campaign {days:>2} d', lab, r, k, kind)] for r in range(8)]
            ci = np.array([ch.boot_diff(x, ref, gt, B=300) for x in reps])
            gaps.append(dict(k=k, comparison=f'{kind}: {days} d campaign minus C greedy', gap=np.mean([ch.score(x) for x in reps]) - ch.score(ref),
                             lo=ci[:, 0].mean(), hi=ci[:, 1].mean(), rep_min=min(ch.score(x) for x in reps) - ch.score(ref), rep_max=max(ch.score(x) for x in reps) - ch.score(ref)))
G = pd.DataFrame(gaps); G.to_csv(os.path.join(res, 'basel_pilot_gaps.csv'), index=False)
with pd.ExcelWriter(os.path.join(res, 'basel_pilot_summary.xlsx')) as xw:
    out['rmse_idw'].to_excel(xw, sheet_name='night RMSE IDW'); out['rmse_offset'].to_excel(xw, sheet_name='night RMSE IDW+offset'); G.round(3).to_excel(xw, sheet_name='gaps vs C', index=False)
json.dump(dict(n_candidates=N, full_network=full, test_hours=int(test.sum()), stations=list(W.columns),
               order_C_idw=[W.columns[i] for i in RES[('order', 'greedy for IDW')]], order_max_spread=[W.columns[i] for i in oms]),
          open(os.path.join(res, 'basel_pilot_meta.json'), 'w'), indent=1)
pd.set_option('display.width', 220)
print('full network', full); print(out['rmse_idw'].to_string()); print(out['rmse_offset'].dropna(how='all').to_string()); print(G.round(3).to_string(index=False))
print('DONE', round(time.time() - T0), 's')

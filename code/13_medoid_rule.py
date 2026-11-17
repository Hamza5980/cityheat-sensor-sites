"""13_medoid_rule.py - added rule with local data: greedy temperature medoids on campaign data
(definition fixed before running in config/settings_v8_medoid_2026-11-15.json). Scored like every other rule.
  python3 13_medoid_rule.py <interim> <multicity_dir> <City>
Writes <multicity_dir>/medoid_<City>.csv with the same measures as 11_secondary_measures.py."""
import sys, os, json, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
interim, out, city = sys.argv[1:4]; KALL = [2, 4, 8, 16, 32]; T0 = time.time()
d = ch.summer_design(interim, city)
if d is None or d['X'].shape[1] < 6: print(city, 'no usable summer'); sys.exit(0)
X = d['X']; w = ch.idw_weights(d['D']); Xt = X[d['test']]; gt = np.asarray(d['nid'][d['test']]); N = X.shape[1]
KS = [k for k in KALL if k <= N - 2]; kmax = min(32, N - 1); camps7 = [X[m] for m in ch.campaign_masks(d, 7)]
nights = np.unique(gt); cm = []
for n in nights:
    o = Xt[gt == n]; c = (~np.isnan(o)).sum(0); cm.append(np.nanmean(np.where(c >= 4, np.nansum(o, 0) / np.maximum(c, 1), np.nan)))
cm = np.array(cm); warm = nights[cm > np.percentile(cm, 90)]; wr = np.isin(gt, warm); gw = gt[wr]; Xw = Xt[wr]
def measures(R):
    Rw = R[wr]; Pw = Rw + Xw; ov = []
    for n in warm:
        r = gw == n; o, p = Xw[r], Pw[r]; ok = ~np.isnan(o) & ~np.isnan(p); c = ok.sum(0); use = c >= 4
        if use.sum() < 8: continue
        om = np.where(ok, o, 0).sum(0)[use] / c[use]; pm = np.where(ok, p, 0).sum(0)[use] / c[use]; q = int(np.ceil(use.sum() / 4))
        ov.append(len(set(np.argsort(-om, kind='stable')[:q]) & set(np.argsort(-pm, kind='stable')[:q])) / q)
    return dict(rmse=ch.score(R), mae=float(np.nanmean(np.nanmean(np.abs(R), 0))), overlap=float(np.mean(ov)) if ov else np.nan,
                tail95=float(np.nanpercentile(np.abs(Rw), 95)))
def both(S, camps):
    R = ch.idw_resid(Xt, w, S); r = measures(R)
    mo = [measures(R + ch.offsets(ch.idw_resid(Xc, w, S))[None, :]) for Xc in camps]
    r.update({k + '_off': float(np.mean([m[k] for m in mo])) for k in mo[0]}); return r
def dissimilarity(Xc):
    M = ~np.isnan(Xc); X0 = np.where(M, Xc - np.nanmean(Xc), 0.0); Mf = M.astype(float); n = Mf.T @ Mf
    s2 = (X0 ** 2).T @ Mf + Mf.T @ (X0 ** 2) - 2 * X0.T @ X0
    return np.where(n >= 3, np.sqrt(np.maximum(s2, 0) / np.maximum(n, 1)), np.nan)
def medoids(Xc, kmax):
    DT = dissimilarity(Xc); alive = [c for c in range(N) if (~np.isnan(Xc[:, c])).any()]; S = []; best = np.full(N, np.inf)
    for _ in range(kmax):
        cand = [c for c in alive if c not in S]
        if not cand: S.append(next(c for c in range(N) if c not in S)); continue   # same fallback as ch.greedy: stations without campaign data come last, in index order
        if not S: val = [np.nansum(DT[:, c]) for c in cand]
        else: val = [np.nansum(np.where(np.isnan(DT[:, c]), best, np.minimum(best, DT[:, c]))[np.isfinite(best) | ~np.isnan(DT[:, c])]) for c in cand]
        c = cand[int(np.argmin(val))]; S.append(c); best = np.where(np.isnan(DT[:, c]), best, np.minimum(best, DT[:, c]))
    return S
rows = []
for days in [1, 7, 30]:
    for rep, mk in enumerate(ch.campaign_masks(d, days)):
        Xc = X[mk]; o = medoids(Xc, kmax)
        for k in KS: rows.append(dict(city=city, scenario='B', rule=f'{days}-night medoids', rep=rep, k=k, **both(o[:k], [Xc] if days == 7 else camps7)))
pd.DataFrame(rows).to_csv(os.path.join(out, f'medoid_{city}.csv'), index=False)
print(json.dumps(dict(city=city, n=N, rows=len(rows), seconds=round(time.time() - T0))))

"""17_ridge_selection.py - site selection matched to the ridge reconstruction, and the greedy-start check
(definitions fixed before running in config/settings_v10_ridge_selection_2026-11-15.json).
  python3 17_ridge_selection.py ref  <interim> <multicity_dir> <City>          ridge greedy reference on the test period
  python3 17_ridge_selection.py camp <interim> <multicity_dir> <City> <rep>    ridge greedy on 7-night campaign <rep> (0..7), cross-validated
  python3 17_ridge_selection.py eval <interim> <multicity_dir> <City>          score the saved selections  -> ridgesel_<City>.csv
  python3 17_ridge_selection.py pair <interim> <multicity_dir> <City>          IDW greedy restarted from the best pair -> pairstart_<City>.csv
  python3 17_ridge_selection.py check <interim> <multicity_dir> <City> <old_cache>   settings v12 check against the single-start selections -> ridgestart_check_<City>.csv
Selections are cached in <multicity_dir>/ridgesel_cache/ so that interrupted runs can resume.
Settings v12 (17 Nov 2026): both ridge selections start from the best pair under their own objective (files *_pair.json);
CITYHEAT_RIDGE_START=single reproduces settings v10/v11. CITYHEAT_DEADLINE (epoch seconds) saves the state and exits with code 3; a rerun resumes."""
import sys, os, json, time, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch
mode, interim, out, city = sys.argv[1:5]; T0 = time.time(); LAM = 1.0; KS0 = [2, 4, 8, 16]
d = ch.summer_design(interim, city)
if d is None or d['X'].shape[1] < 6: print(city, 'no usable summer'); sys.exit(0)
X = d['X']; w = ch.idw_weights(d['D']); Xt = X[d['test']]; N = X.shape[1]; KS = [k for k in KS0 if k <= N - 2]; kmax = min(16, N - 1)
masks = ch.campaign_masks(d, 7); cache = os.path.join(out, 'ridgesel_cache'); os.makedirs(cache, exist_ok=True)
RSTART = os.environ.get('CITYHEAT_RIDGE_START', 'pair')   # settings v12: both ridge selections start from the best pair; 'single' reproduces settings v10/v11
SUF = '' if RSTART == 'single' else '_pair'; DEADLINE = float(os.environ.get('CITYHEAT_DEADLINE', 'inf'))
def design(Z):
    m = np.nanmean(Z, 1); return m, np.where(np.isnan(Z), 0.0, Z - m[:, None])
def fit_predict(Xtr, Xev, cols, targets):
    mc, Dc = design(Xtr[:, cols]); mt, Dt = design(Xev[:, cols]); A = np.column_stack([np.ones(len(mc)), Dc]); At = np.column_stack([np.ones(len(mt)), Dt])
    pen = LAM * np.eye(A.shape[1]); pen[0, 0] = 0.0; ok = ~np.isnan(mc); P = np.full((Xev.shape[0], len(targets)), np.nan)
    Y = Xtr[:, targets] - mc[:, None]; comp = ~np.isnan(Y[ok]).any(0) if ok.any() else np.zeros(len(targets), bool)
    if comp.any():
        Ao = A[ok]; B = np.linalg.solve(Ao.T @ Ao + pen, Ao.T @ Y[ok][:, comp]); P[:, comp] = mt[:, None] + At @ B
    for i in np.where(~comp)[0]:
        r = ok & ~np.isnan(Y[:, i])
        if r.sum() < 5: P[:, i] = mt; continue
        b = np.linalg.solve(A[r].T @ A[r] + pen, A[r].T @ Y[r, i]); P[:, i] = mt + At @ b
    return P
def ridge_resid(Xtr, Xev, S):
    S = [int(s) for s in S]; R = np.full(Xev.shape, np.nan); others = [j for j in range(N) if j not in S]
    if others: R[:, others] = fit_predict(Xtr, Xev, S, others) - Xev[:, others]
    for j in S:
        Sj = [c for c in S if c != j]
        if Sj: R[:, j] = fit_predict(Xtr, Xev, Sj, [j])[:, 0] - Xev[:, j]
    return R
def greedy(objective, alive, start=()):
    S = list(start)
    while len(S) < kmax:
        vals = [(objective(S + [c]), c) for c in alive if c not in S]; vals = [v for v in vals if np.isfinite(v[0])]
        S.append(min(vals)[1] if vals else next(c for c in range(N) if c not in S))
    return S
def select(objective, alive, f):
    """greedy selection saved to f. Settings v12: start from the best pair (exhaustive search under the same objective; first pair in index order on ties).
    Settings v10: start from the best single site. With CITYHEAT_DEADLINE the state is saved in <cache>/partial/ and a rerun resumes."""
    if os.path.exists(f): return
    if RSTART == 'single': S = greedy(objective, alive)
    else:
        pf = os.path.join(cache, 'partial', os.path.basename(f)); os.makedirs(os.path.dirname(pf), exist_ok=True)
        st = json.load(open(pf)) if os.path.exists(pf) else dict(i=0, best=None, S=None)
        def save(): json.dump(st, open(pf + '.tmp', 'w')); os.replace(pf + '.tmp', pf)
        if st['S'] is None:
            for i in range(st['i'], len(alive) - 1):
                a = alive[i]
                for b in alive[i + 1:]:
                    v = objective([a, b])
                    if np.isfinite(v) and (st['best'] is None or v < st['best'][0]): st['best'] = [float(v), int(a), int(b)]
                st['i'] = i + 1
                if time.time() > DEADLINE: save(); sys.exit(3)
            st['S'] = st['best'][1:] if st['best'] else []; save()
        S = list(st['S'])
        while len(S) < kmax:
            vals = [(objective(S + [c]), c) for c in alive if c not in S]; vals = [v for v in vals if np.isfinite(v[0])]
            S.append(int(min(vals)[1]) if vals else next(c for c in range(N) if c not in S)); st['S'] = S
            if len(S) < kmax and time.time() > DEADLINE: save(); sys.exit(3)
    json.dump([int(c) for c in S], open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)

if mode == 'ref':
    Xc = X[masks[-1]]; alive = [c for c in range(N) if (~np.isnan(Xc[:, c])).any()]
    select(lambda S: ch.score(ridge_resid(Xc, Xt, S)), alive, os.path.join(cache, f'ref_{city}{SUF}.json'))
if mode == 'camp':
    rep = int(sys.argv[5]); f = os.path.join(cache, f'camp_{city}_{rep}{SUF}.json')
    if not os.path.exists(f):
        mk = masks[rep]; Xc = X[mk]; g = np.asarray(d['nid'][mk]); folds = [(g != n, g == n) for n in np.unique(g)]; alive = [c for c in range(N) if (~np.isnan(Xc[:, c])).any()]
        obj = lambda S: ch.score(np.vstack([ridge_resid(Xc[tr], Xc[ev], S) for tr, ev in folds]))
        select(obj, alive, f)
if mode == 'eval':
    camps = [X[m] for m in masks]; rows = []
    def ev(S, cs): return dict(rmse_ridge=float(np.mean([ch.score(ridge_resid(Xc, Xt, S)) for Xc in cs])), rmse_idw=ch.score(ch.idw_resid(Xt, w, S)))
    o = json.load(open(os.path.join(cache, f'ref_{city}{SUF}.json')))
    for k in KS: rows.append(dict(city=city, rule='ridge greedy reference', rep=0, k=k, **ev(o[:k], camps)))
    for rep in range(len(masks)):
        f = os.path.join(cache, f'camp_{city}_{rep}{SUF}.json')
        if not os.path.exists(f): continue
        o = json.load(open(f))
        for k in KS: rows.append(dict(city=city, rule='7-night campaign, ridge-matched', rep=rep, k=k, **ev(o[:k], [camps[rep]])))
    pd.DataFrame(rows).to_csv(os.path.join(out, f'ridgesel_{city}.csv'), index=False)
if mode == 'pair':
    rows = []; KP = [k for k in [2, 4, 8, 16, 32] if k <= N - 2]; kmax = min(32, N - 1)
    def run(Xsel, label, rep):
        alive = [c for c in range(N) if (~np.isnan(Xsel[:, c])).any()]
        std = ch.greedy(Xsel, w, kmax, ch.score)
        best = min(((ch.score(ch.idw_resid(Xsel, w, [a, b])), (a, b)) for a, b in itertools.combinations(alive, 2)), key=lambda t: (t[0] if np.isfinite(t[0]) else np.inf))[1]
        m = ch.IDW(Xsel, w); [m.add(c) for c in best]
        while len(m.S) < kmax:
            vals = [(ch.score(m.resid(c)), c) for c in alive if c not in m.S]; vals = [v for v in vals if np.isfinite(v[0])]
            m.add(min(vals)[1] if vals else next(c for c in range(N) if c not in m.S))
        for k in KP: rows.append(dict(city=city, selection=label, rep=rep, k=k, rmse_standard=ch.score(ch.idw_resid(Xt, w, std[:k])), rmse_pairstart=ch.score(ch.idw_resid(Xt, w, m.S[:k])), same_first_two=set(std[:2]) == set(best)))
    run(Xt, 'greedy reference', 0)
    for rep, mk in enumerate(masks): run(X[mk], '7-night campaign', rep)
    pd.DataFrame(rows).to_csv(os.path.join(out, f'pairstart_{city}.csv'), index=False)
if mode == 'check':
    old = sys.argv[5]; rows = []      # folder holding the settings v10 single-start selections
    Xr = X[masks[-1]]; obj = lambda S: ch.score(ridge_resid(Xr, Xt, S))
    a, b = json.load(open(os.path.join(cache, f'ref_{city}{SUF}.json'))), json.load(open(os.path.join(old, f'ref_{city}.json')))
    rows.append(dict(city=city, selection='ridge greedy reference', rep=0, obj_new_2=obj(a[:2]), obj_old_2=obj(b[:2]), same_first_two=set(a[:2]) == set(b[:2]), same_first_16=a == b))
    for rep, mk in enumerate(masks):
        Xc = X[mk]; g = np.asarray(d['nid'][mk]); folds = [(g != n, g == n) for n in np.unique(g)]
        obj = lambda S: ch.score(np.vstack([ridge_resid(Xc[tr], Xc[ev], S) for tr, ev in folds]))
        a, b = json.load(open(os.path.join(cache, f'camp_{city}_{rep}{SUF}.json'))), json.load(open(os.path.join(old, f'camp_{city}_{rep}.json')))
        rows.append(dict(city=city, selection='7-night campaign, ridge-matched', rep=rep, obj_new_2=obj(a[:2]), obj_old_2=obj(b[:2]), same_first_two=set(a[:2]) == set(b[:2]), same_first_16=a == b))
    pd.DataFrame(rows).to_csv(os.path.join(out, f'ridgestart_check_{city}.csv'), index=False)
print(json.dumps(dict(city=city, mode=mode, n=N, seconds=round(time.time() - T0))))

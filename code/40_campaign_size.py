#!/usr/bin/env python3
"""40_campaign_size.py - settings v13 campaign_size (B5). Addendum 4 fixes details.
Campaigns of n = 1, 3, 7, 14, 30 nights (the eight campaigns of cityheat.campaign_masks for each n) with temporary
loggers at m = 10, 20, 40 random candidates (the settings v9 subsets: subset (m, rep, s) is used with the rep-th
campaign of every n) or at all candidates. k sites are chosen among the measured ones by greedy IDW (best-pair start,
error on campaign data at the measured sites only, k <= m - 2); scored on the test period at all candidates:
site_choice = plain IDW; calibrated = plus offsets from the campaign (measured sites only; others get no offset).
Output: results/v13/campaign_size/size_<City>.csv
Run from the 'City Heat' folder:  python3 code/40_campaign_size.py <City>
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cityheat as ch, v13lib as L

city = sys.argv[1]; T0 = time.time(); OUT = os.path.join(L.ROOT, 'results', 'v13', 'campaign_size'); os.makedirs(OUT, exist_ok=True)
d = L.design(city); X, Xt, w, N = d['X'], d['Xt'], d['w'], d['N']; KS = [k for k in d['KS'] if k <= 16]
subs = L.partial_subsets(N, len(ch.campaign_masks(d, 7))); rows = []
for n in (1, 3, 7, 14, 30):
    masks = ch.campaign_masks(d, n)
    for rep, mk in enumerate(masks):
        Xc = X[mk]
        sets = [('all', None, np.arange(N))] + [(m, s, subs[(m, rep, s)]) for (m, r2, s) in subs if r2 == rep]
        for m, s, sub in sets:
            kmx = min(max(KS), len(sub) - 2)
            if kmx < 2: continue
            S = [int(sub[i]) for i in ch.greedy(Xc[:, sub], w[np.ix_(sub, sub)], kmx, ch.score)]
            off_all = np.zeros(N)
            for k in [k for k in KS if k <= kmx]:
                R = ch.idw_resid(Xt, w, S[:k]); Rc = ch.idw_resid(Xc, w, S[:k]); off = ch.offsets(Rc)
                off = np.where(np.isin(np.arange(N), sub), off, 0.0)
                rows.append(dict(city=city, nights=n, loggers=m if m == 'all' else int(m), loggers_n=len(sub), campaign=rep, subset=s, k=k,
                                 logger_nights=len(sub) * n, site_choice=ch.score(R), calibrated=ch.score(R + off[None, :])))
    print(f'{city} {time.time() - T0:6.0f}s  {n}-night campaigns done', flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, f'size_{city}.csv'), index=False); print(f'{city} done, {len(rows)} rows')

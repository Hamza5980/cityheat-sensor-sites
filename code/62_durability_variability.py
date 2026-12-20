#!/usr/bin/env python3
"""62_durability_variability.py - settings v13 addendum 9, C2: campaign-level variability and 95% intervals for the
calibration-durability results of addendum 8 (code 58; no new runs). Interval: retained share = mean transferred gain /
mean same-year gain over the eight campaigns, 2000 bootstrap resamples of campaigns, seed 20261220.
Output: results/v13/durability/dur_variability.csv.   Run:  python3 code/62_durability_variability.py"""
import os, glob, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'v13', 'durability')
A = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'dur_*_L*.csv'))]); rng = np.random.default_rng(20261220); rows = []
for (c, lag, u, nu, k), g in A.groupby(['city', 'lag', 'universe', 'n_universe', 'k']):
    gs, gt = g.G_same.values, g.G_transfer.values; n = len(g); boot = []
    for _ in range(2000):
        i = rng.integers(0, n, n); boot.append(100 * gt[i].mean() / gs[i].mean())
    pc = 100 * gt / gs
    rows.append(dict(city=c, lag=lag, universe=u, n_universe=nu, k=k, campaigns=n, G_same_mean=gs.mean(), G_same_sd=gs.std(ddof=1), G_transfer_mean=gt.mean(), G_transfer_sd=gt.std(ddof=1),
                     G_transfer_min=gt.min(), G_transfer_max=gt.max(), retained_pct=100 * gt.mean() / gs.mean(), retained_lo=np.percentile(boot, 2.5), retained_hi=np.percentile(boot, 97.5),
                     retained_campaign_min=pc.min(), retained_campaign_max=pc.max(), transfer_positive_campaigns=int((gt > 0).sum())))
V = pd.DataFrame(rows); V.to_csv(os.path.join(R, 'dur_variability.csv'), index=False)
pd.set_option('display.width', 220)
print(V[(V.universe == 'per lag')][['city', 'lag', 'k', 'G_same_mean', 'G_transfer_mean', 'G_transfer_sd', 'retained_pct', 'retained_lo', 'retained_hi', 'retained_campaign_min', 'retained_campaign_max', 'transfer_positive_campaigns']].round(2).to_string(index=False))
EU = ['Amsterdam', 'Basel', 'Bern', 'Freiburg', 'Turku', 'Zurich']
e = V[(V.universe == 'per lag') & (V.lag == 1) & V.city.isin(EU)]
print('\nEurope lag 1: intervals including 100% (city x k):', int(((e.retained_lo <= 100) & (e.retained_hi >= 100)).sum()), 'of', len(e), '| lower bound > 50%:', int((e.retained_lo > 50).sum()), '| all campaigns positive:', bool((e.transfer_positive_campaigns == e.campaigns).all()))
m = V[(V.city == 'Madison')]; print('Madison: interval range', round(m.retained_lo.min(), 1), '-', round(m.retained_hi.max(), 1), '| lower bound min', round(m.retained_lo.min(), 1), '| all campaigns positive:', bool((m.transfer_positive_campaigns == m.campaigns).all()))
print('All: campaigns with positive transfer:', int(V.transfer_positive_campaigns.sum()), 'of', int(V.campaigns.sum()))

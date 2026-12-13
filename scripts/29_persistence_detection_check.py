#!/usr/bin/env python3
"""Probability that a fish present at every valid site of a region passes a site-persistence threshold.

Per-replicate detection probability p of each screening unit is estimated at the sites where it was detected
(positive replicates / valid replicates). A unit present at every site is detected at site i with probability
1 - (1 - p)^r_i, where r_i is the number of valid replicates of that site. The number of sites with detection is
then a Poisson-binomial variable, and the probability of reaching ceil(threshold x number of valid sites) is
reported at the regional median p and as the mean over all detected units.
Input: results/12_robustness/site_replicate_detection.tsv (from 12_key_taxa_robustness.py).
Output: results/12_robustness/persistence_pass_probability.tsv
"""
import os
import numpy as np
import pandas as pd

FA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(FA)
d = pd.read_csv("results/12_robustness/site_replicate_detection.tsv", sep="\t", index_col=0)
units = d.columns[2:]


def p_pass(p, reps, frac):
    n = len(reps)
    k = int(np.ceil(frac * n - 1e-9))
    dist = np.zeros(n + 1)
    dist[0] = 1.0
    for r in reps:
        q = 1 - (1 - p) ** r
        nd = dist * (1 - q)
        nd[1:] += dist[:-1] * q
        dist = nd
    return float(dist[k:].sum())


rows = []
for reg, sub in d.groupby("region", sort=False):
    reps = sub.valid_replicates.astype(int).values
    det = [u for u in units if (sub[u] > 0).any()]
    p = pd.Series({u: sub.loc[sub[u] > 0, u].sum() / sub.loc[sub[u] > 0, "valid_replicates"].sum() for u in det})
    for frac in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        rows.append(dict(region=reg, n_valid_sites=len(reps), valid_replicates_per_site=",".join(map(str, reps)),
                         persistence_threshold=frac, sites_required=int(np.ceil(frac * len(reps) - 1e-9)),
                         n_units_detected=len(det), per_replicate_detection_median=round(float(p.median()), 3),
                         p_pass_at_median_detection=round(p_pass(float(p.median()), reps, frac), 3),
                         p_pass_mean_over_units=round(float(np.mean([p_pass(x, reps, frac) for x in p])), 3)))
out = pd.DataFrame(rows)
out.to_csv("results/12_robustness/persistence_pass_probability.tsv", sep="\t", index=False)
print(out[out.persistence_threshold.isin([0.5, 0.8])].to_string(index=False))

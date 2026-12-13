#!/usr/bin/env python3
"""Alpha diversity with the site as the unit of inference (revision analysis).

Replicate values of Shannon diversity, Pielou evenness and ASV richness (03_community_tables.py) are averaged
within sites; regions are compared by Kruskal-Wallis tests and BH-corrected pairwise Mann-Whitney tests.
"""
import os
from itertools import combinations
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

FA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(FA)
OUT = "results/19_site_alpha"
os.makedirs(OUT, exist_ok=True)
a = pd.read_csv("results/03_community/alpha_diversity.tsv", sep="\t", index_col=0)
site = a.groupby(["region", "site"])[["shannon", "pielou", "richness"]].mean().reset_index()
site.to_csv(f"{OUT}/site_alpha.tsv", sep="\t", index=False)
regions = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
rows = []
for m in ["shannon", "pielou", "richness"]:
    g = {r: site.loc[site.region == r, m].dropna().values for r in regions}
    h, p = stats.kruskal(*g.values())
    rows.append(dict(metric=m, comparison="overall (Kruskal-Wallis)", n_sites=len(site), statistic=h, p=p))
    pair = []
    for x, y in combinations(regions, 2):
        u, pp = stats.mannwhitneyu(g[x], g[y], alternative="two-sided")
        pair.append(dict(metric=m, comparison=f"{x} vs {y}", n_sites=len(g[x]) + len(g[y]), statistic=u, p=pp))
    adj = multipletests([d["p"] for d in pair], method="fdr_bh")[1]
    for d, q in zip(pair, adj):
        d["p_BH"] = q
    rows += pair
t = pd.DataFrame(rows)
t.to_csv(f"{OUT}/site_alpha_tests.tsv", sep="\t", index=False)
summ = site.groupby("region")[["shannon", "pielou", "richness"]].agg(["mean", "std", "count"]).round(3)
summ.to_csv(f"{OUT}/site_alpha_summary.tsv", sep="\t")
print(summ.to_string()); print(t.round(4).to_string(index=False))

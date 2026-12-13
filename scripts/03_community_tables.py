#!/usr/bin/env python3
"""Regional fish community description: alpha diversity, taxonomic composition and inputs for 04_vegan_stats.R.

Outputs (results/03_community/):
  sample_meta.tsv, asv_matrix.tsv, env_matrix.tsv     inputs for 04_vegan_stats.R
  alpha_diversity.tsv, alpha_tests.tsv                Shannon / Pielou + Kruskal-Wallis + pairwise tests
  order_composition.tsv, family_by_region.tsv         taxonomic composition
  upset_asv_pools.tsv                                 regional ASV-pool intersections
"""
import os
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from wqc_common import NON_RESIDENT, MIN_FISH_READS

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
OUT = "results/03_community"
os.makedirs(OUT, exist_ok=True)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]

ss = pd.read_csv("data/sample_sheet_MiFish.tsv", sep="\t").set_index("sample")
cnt = pd.read_csv("results/02_annotation/fish_asv_counts.tsv", sep="\t", index_col=0)
tax = pd.read_csv("results/02_annotation/asv_taxonomy.tsv", sep="\t", index_col=0)

# Yinchuan fish sample codes -> site codes of the zooplankton study / water-quality table.
# Fish site B5 has no counterpart among the seven published sites and is dropped.
ymap = pd.read_csv("data/yinchuan_site_map.tsv", sep="\t", dtype=str)
ymap = dict(zip(ymap["fish_site"], ymap["wq_site"].fillna("")))
ss = ss[~((ss.region == "Yinchuan") & (ss.site.map(ymap) == ""))].copy()
rename = {smp: f"{ymap[st]}_{smp.rsplit('_', 1)[1]}"
          for smp, st in zip(ss.index, ss.site) if st in ymap and ymap[st]}
ss.loc[ss.region == "Yinchuan", "site"] = ss.loc[ss.region == "Yinchuan", "site"].map(ymap)
ss = ss.rename(index=rename)
cnt = cnt.rename(columns=rename)[[c for c in cnt.rename(columns=rename).columns if c in ss.index]]

X = cnt.T                                                  # samples x ASVs
# reads of non-resident taxa (marine, ornamental, imported food fish) are removed before any analysis;
# a sample is valid if it retains at least MIN_FISH_READS resident fish reads
nonres = tax.loc[X.columns, "taxon"].isin(NON_RESIDENT)
NR = X.loc[:, nonres.values].T.groupby(tax.loc[X.columns[nonres.values], "taxon"]).sum().T
NR = NR.assign(all_fish_reads=X.sum(axis=1), resident_fish_reads=X.loc[:, ~nonres.values].sum(axis=1))
NR.join(ss[["region", "site"]]).to_csv(f"{OUT}/non_resident_reads_by_sample.tsv", sep="\t")
X = X.loc[:, ~nonres.values]
X = X.loc[X.sum(axis=1) >= MIN_FISH_READS]
X = X.loc[:, X.sum(axis=0) > 0]
meta = ss.loc[X.index, ["site", "region", "batch"]]
meta["region"] = pd.Categorical(meta["region"], REGIONS, ordered=True)
meta = meta.sort_values(["region", "site"])
X = X.loc[meta.index]
meta.to_csv(f"{OUT}/sample_meta.tsv", sep="\t")
X.to_csv(f"{OUT}/asv_matrix.tsv", sep="\t")

# ---- environmental variables (replicate rows share site-level values, as in the zooplankton study)
env = pd.read_excel("data/water_quality.xlsx", sheet_name="Sheet1")
env = env.rename(columns={env.columns[0]: "region_cn", "#SampleID": "site"})
env["site"] = env["site"].astype(str).str.replace(r"_8$", "_8", regex=True)
envvars = ["T", "EC", "DO", "pH", "TN", "NH3-N", "TP", "COD"]
env = env.set_index("site")[envvars].astype(float)
E = env.reindex(meta["site"]).set_axis(meta.index)
E = E.dropna()
E.to_csv(f"{OUT}/env_matrix.tsv", sep="\t")

# ---- alpha diversity
def shannon(v):
    p = v[v > 0] / v.sum()
    return -(p * np.log(p)).sum()

alpha = pd.DataFrame({
    "region": meta["region"],
    "site": meta["site"],
    "richness": (X > 0).sum(axis=1),
    "shannon": X.apply(shannon, axis=1),
})
alpha["pielou"] = alpha["shannon"] / np.log(alpha["richness"].where(alpha["richness"] > 1))
alpha.to_csv(f"{OUT}/alpha_diversity.tsv", sep="\t")

rows = []
for idx in ["shannon", "pielou", "richness"]:
    groups = [alpha.loc[alpha.region == r, idx].dropna() for r in REGIONS]
    h, p = stats.kruskal(*groups)
    rows.append(dict(index=idx, comparison="overall (Kruskal-Wallis)", statistic=h, p=p))
    pw = []
    for a, b in itertools.combinations(REGIONS, 2):
        u, pp = stats.mannwhitneyu(alpha.loc[alpha.region == a, idx].dropna(),
                                   alpha.loc[alpha.region == b, idx].dropna())
        pw.append(dict(index=idx, comparison=f"{a} vs {b}", statistic=u, p=pp))
    praw = np.array([d["p"] for d in pw])
    order = np.argsort(praw)
    adj = np.minimum.accumulate((praw[order] * len(praw) / np.arange(1, len(praw) + 1))[::-1])[::-1]
    for i, o in enumerate(order):
        pw[o]["p_BH"] = min(adj[i], 1)
    rows += pw
pd.DataFrame(rows).to_csv(f"{OUT}/alpha_tests.tsv", sep="\t", index=False)
summ = alpha.groupby("region", observed=True)[["shannon", "pielou", "richness"]].agg(["mean", "std"])
summ.to_csv(f"{OUT}/alpha_summary.tsv", sep="\t")

# ---- composition (mean of per-sample relative abundance within region)
rel = X.div(X.sum(axis=1), axis=0)
for rank in ["order", "family"]:
    lab = tax.loc[X.columns, rank].fillna("Unassigned")
    comp = rel.T.groupby(lab).sum().T.groupby(meta["region"], observed=True).mean().T * 100
    comp.to_csv(f"{OUT}/{rank}_composition.tsv", sep="\t")

# ---- taxon-level tables used downstream (lowest assigned taxon)
lab = tax.loc[X.columns, "taxon"]
T = X.T.groupby(lab).sum().T
T.to_csv(f"{OUT}/taxon_matrix.tsv", sep="\t")

# ---- UpSet: regional ASV pools
pools = {r: set(X.columns[(X.loc[meta.region == r] > 0).any(axis=0)]) for r in REGIONS}
up = []
for k in range(1, 5):
    for combo in itertools.combinations(REGIONS, k):
        inside = set.intersection(*[pools[r] for r in combo])
        outside = set.union(*[pools[r] for r in REGIONS if r not in combo]) if k < 4 else set()
        up.append(dict(regions="&".join(combo), n_regions=k, n_exclusive=len(inside - outside)))
up = pd.DataFrame(up)
up.to_csv(f"{OUT}/upset_asv_pools.tsv", sep="\t", index=False)
pd.Series({r: len(v) for r, v in pools.items()}, name="pool_size").to_csv(f"{OUT}/asv_pool_sizes.tsv", sep="\t")

print("samples retained:", len(X), dict(meta.region.value_counts()))
print("ASVs:", X.shape[1], "taxa:", T.shape[1])
print(summ.round(3))
print(pd.read_csv(f"{OUT}/alpha_tests.tsv", sep="\t").query("comparison.str.startswith('overall')"))
print({r: len(v) for r, v in pools.items()}, "shared by all:", len(set.intersection(*pools.values())))
print("env rows:", len(E))

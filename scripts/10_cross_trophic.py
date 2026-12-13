#!/usr/bin/env python3
"""Cross-trophic comparison of regional WQC (fish vs zooplankton) and comparison with GB 3838-2002.

Inputs
  results/06_wqc/regional_wqc_primary.tsv            fish-based regional WQC (this study)
  ZOO_WQC below                                      zooplankton-based regional WQC, primary analysis
                                                     (Table S22 of the companion study, Ding et al., Water Res. 2027)
Outputs (results/10_cross_trophic/)
  cross_trophic_wqc.tsv        per region x pollutant: fish, zooplankton, limiting group, fold difference,
                               community protective value (CPV = lower of the two), risk modification factors
  direction_concordance.tsv    refinement directions with the same +/-5% rule applied to both groups
  gb3838_comparison.tsv        CPV and fish WQC against GB 3838-2002 class limits
  ammonia_gb3838.tsv           site long-term ammonia criteria against GB 3838 class limits for NH3-N
  ningbo_without_gambusia.tsv  Ningbo fish WQC recalculated without the invasive Gambusia affinis
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
OUT = "results/10_cross_trophic"
os.makedirs(OUT, exist_ok=True)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
CHEMS = ["Cu", "Zn", "Cd", "Pb", "Cr(VI)", "Carbaryl", "PCP", "Chlorpyrifos"]
NATIONAL_REF = {"Cu": 1.77, "Zn": 99.1, "Cd": 0.345, "Pb": 7.21, "Cr(VI)": 49.7,
                "Carbaryl": 3.41, "PCP": 15.44, "Chlorpyrifos": 0.041}
ZOO_WQC = {  # ug/L, Kunming, Beijing, Ningbo, Yinchuan
    "Cu": [3.893, 6.778, 5.183, 6.689], "Zn": [71.515, 63.267, 86.658, 90.664],
    "Cd": [1.781, 5.811, 4.244, 5.489], "Pb": [5.991, 7.616, 6.644, 7.205],
    "Cr(VI)": [44.124, 480.177, 267.807, 194.056], "Carbaryl": [23.058, 511.355, 190.832, 167.686],
    "PCP": [15.126, 5.393, 6.812, 16.230], "Chlorpyrifos": [0.053, 0.039, 0.022, 0.036],
}
# GB 3838-2002 limits (ug/L). Basic items, classes I-V; carbaryl and PCP only among the specific items for
# centralized drinking-water sources (single limit); chlorpyrifos is not regulated.
GB = {"Cu": [10, 1000, 1000, 1000, 1000], "Zn": [50, 1000, 1000, 2000, 2000], "Cd": [1, 5, 5, 5, 10],
      "Pb": [10, 10, 50, 50, 100], "Cr(VI)": [10, 50, 50, 50, 100]}
GB_T3 = {"Carbaryl": 50, "PCP": 9}
GB_NH3N = [150, 500, 1000, 1500, 2000]  # ug/L, classes I-V

fish = pd.read_csv("results/06_wqc/regional_wqc_primary.tsv", sep="\t", index_col=0).loc[CHEMS, REGIONS]
zoo = pd.DataFrame(ZOO_WQC, index=REGIONS).T.loc[CHEMS]


def direction(ratio):
    return np.select([ratio > 1.05, ratio < 0.95], ["higher", "lower"], "unchanged")


rows = []
for c in CHEMS:
    for r in REGIONS:
        f, z, n = fish.loc[c, r], zoo.loc[c, r], NATIONAL_REF[c]
        rows.append(dict(chem=c, region=r, national=n, fish=f, zooplankton=z,
                         limiting="fish" if f < z else "zooplankton", fold=max(f, z) / min(f, z),
                         CPV=min(f, z), CPV_vs_national=min(f, z) / n,
                         zoo_only_overestimate_for_fish=max(z / f, 1.0),
                         RMF_fish=n / f, RMF_zoo=n / z, RMF_CPV=n / min(f, z),
                         dir_fish=str(direction(f / n)), dir_zoo_5pct=str(direction(z / n))))
x = pd.DataFrame(rows)
x["concordant_5pct"] = x.dir_fish == x.dir_zoo_5pct
x.to_csv(f"{OUT}/cross_trophic_wqc.tsv", sep="\t", index=False)

conc = (x.groupby("chem")[["concordant_5pct"]].sum().loc[CHEMS]
        .assign(n=4))
conc.loc["Total"] = conc.sum()
conc.to_csv(f"{OUT}/direction_concordance.tsv", sep="\t")

gb = []
for c in CHEMS:
    for r in REGIONS:
        row = x[(x.chem == c) & (x.region == r)].iloc[0]
        d = dict(chem=c, region=r, fish=row.fish, CPV=row.CPV)
        if c in GB:
            for k, lim in zip(["I", "II", "III"], GB[c][:3]):
                d[f"class_{k}"] = lim
                d[f"class_{k}_exceeds_CPV"] = lim > row.CPV
            d["classIII_over_CPV"] = GB[c][2] / row.CPV
        elif c in GB_T3:
            d["table3"] = GB_T3[c]
            d["table3_exceeds_CPV"] = GB_T3[c] > row.CPV
            d["table3_over_CPV"] = GB_T3[c] / row.CPV
        gb.append(d)
gb = pd.DataFrame(gb)
gb.to_csv(f"{OUT}/gb3838_comparison.tsv", sep="\t", index=False)

amm = pd.read_csv("results/09_ammonia/ammonia_site_rq.tsv", sep="\t")
a = amm[["region", "site", "T", "pH", "TAN", "WQC_long_national", "WQC_long_regional"]].copy()
for k, lim in zip(["I", "II", "III"], GB_NH3N[:3]):
    a[f"class_{k}_exceeds_regional_long"] = lim / 1000 > a.WQC_long_regional
a.to_csv(f"{OUT}/ammonia_gb3838.tsv", sep="\t", index=False)

# Ningbo fish WQC without the invasive Gambusia affinis (HJ 831-2022 excludes invasive species as test organisms)
asg = pd.read_csv("results/06_wqc/taxon_toxicity_assignment.tsv", sep="\t")
nb = asg[(asg.scenario == "primary") & (asg.region == "Ningbo")]
gm = lambda v: float(np.exp(np.log(np.asarray(v, float)).mean()))
gam = pd.DataFrame([dict(chem=c, n_taxa=len(s), ratio_without_gambusia=gm(s[s.taxon != "Gambusia affinis"].value) / gm(s.value),
                         fish_WQC=fish.loc[c, "Ningbo"])
                    for c, s in nb.groupby("chem") if c in CHEMS]).set_index("chem").loc[CHEMS]
gam["fish_WQC_without_gambusia"] = gam.fish_WQC * gam.ratio_without_gambusia
gam.to_csv(f"{OUT}/ningbo_without_gambusia.tsv", sep="\t")

pd.set_option("display.width", 220)
print(gam.round(3))
print(x.pivot(index="chem", columns="region", values="limiting").loc[CHEMS, REGIONS])
print(x.pivot(index="chem", columns="region", values="fold").loc[CHEMS, REGIONS].round(2))
print(x.limiting.value_counts().to_dict())
print(conc)
print(gb.round(3).to_string(index=False))
print(a.round(3).to_string(index=False))

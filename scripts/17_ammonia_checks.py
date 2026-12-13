#!/usr/bin/env python3
"""Ammonia: incremental contribution of the fish factor and sensitivity of the site results (revision analysis).

1. Three bases compared at every site: fixed GB 3838-2002 Class III limit (1.0 mg/L), national long-term
   criterion at site pH and temperature (MEE, 2020), and the same criterion multiplied by the regional fish factor.
2. Number of sites whose long-term value is below the Class I-III limits before and after the fish factor.
3. Sensitivity of the long-term factor to the assumption of a common acute-to-chronic ratio (ACR): each key taxon
   receives an independent ACR drawn log-uniformly from the range reported for fish (3.4-36.5; USEPA, 2013).
4. Sensitivity of site classes (RQ >= 1) to the factor (range over evidence choices and ACR draws), to the
   analytical precision of TAN (+/- 10 %) and to the treatment of values at the detection limit (DL, DL/2, 0).
5. Measured water temperature and pH by region.
"""
import os
import numpy as np
import pandas as pd
from wqc_common import FA, REGIONS

os.chdir(FA)
OUT = "results/17_ammonia_checks"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
GB = {"I": 0.15, "II": 0.5, "III": 1.0}
s = pd.read_csv("results/09_ammonia/ammonia_site_rq.tsv", sep="\t")
fac = pd.read_csv("results/09_ammonia/ammonia_regional_factor.tsv", sep="\t")
fp = fac[fac.scenario == "primary"]
F = fp[fp.analysis == "primary"].set_index("region").factor
n_taxa = fp[fp.analysis == "primary"].set_index("region").n_taxa

t = s[["region", "site", "T", "pH", "TAN", "at_DL", "eDNA_retained", "WQC_long_national", "WQC_long_regional"]].copy()
t["ClassIII_limit"] = GB["III"]
t["RQ_ClassIII"] = t.TAN / GB["III"]
t["RQ_national_pH_T"] = t.TAN / t.WQC_long_national
t["RQ_fish_adjusted"] = t.TAN / t.WQC_long_regional
for k, lim in GB.items():
    t[f"national_below_Class{k}"] = t.WQC_long_national < lim
    t[f"fish_adjusted_below_Class{k}"] = t.WQC_long_regional < lim
t.to_csv(f"{OUT}/ammonia_three_bases.tsv", sep="\t", index=False)
cnt = []
for r in REGIONS + ["All"]:
    g = t if r == "All" else t[t.region == r]
    row = dict(region=r, n_sites=len(g))
    for k in GB:
        row[f"national_below_Class{k}"] = int(g[f"national_below_Class{k}"].sum())
        row[f"fish_adjusted_below_Class{k}"] = int(g[f"fish_adjusted_below_Class{k}"].sum())
    for b in ("ClassIII", "national_pH_T", "fish_adjusted"):
        row[f"sites_RQ>=1_{b}"] = int((g[f"RQ_{b}"] >= 1).sum())
        row[f"median_RQ_{b}"] = float(g[f"RQ_{b}"].median())
    cnt.append(row)
cnt = pd.DataFrame(cnt)
cnt.to_csv(f"{OUT}/ammonia_counts_before_after.tsv", sep="\t", index=False)

# ACR sensitivity of the long-term factor
lo, hi = np.log10(3.4), np.log10(36.5)
acr = []
for r in REGIONS:
    n = int(n_taxa[r])
    d = rng.uniform(lo, hi, (20000, n)).mean(axis=1) - (lo + hi) / 2      # log10 GM(ACR key taxa) / central ACR
    f_long = F[r] / 10 ** d                                               # chronic = acute / ACR
    ev = fp[fp.region == r].factor
    acr.append(dict(region=r, n_key_taxa=n, acute_factor=F[r], factor_min_evidence_choices=ev.min(),
                    factor_max_evidence_choices=ev.max(), long_term_factor_p5=np.percentile(f_long, 5),
                    long_term_factor_p95=np.percentile(f_long, 95), prob_factor_below_1=float(np.mean(f_long < 1))))
acr = pd.DataFrame(acr)
acr.to_csv(f"{OUT}/ammonia_acr_sensitivity.tsv", sep="\t", index=False)

# site classes under alternative inputs
A = acr.set_index("region")
rows = []
for x in t.itertuples():
    base = x.TAN / x.WQC_long_national
    rq = lambda f, k=1.0: base * k / f
    rows.append(dict(region=x.region, site=x.site, TAN=x.TAN, at_DL=x.at_DL, RQ_national=base, RQ_fish_adjusted=rq(F[x.region]),
                     RQ_factor_min_evidence=rq(A.loc[x.region, "factor_max_evidence_choices"]),
                     RQ_factor_max_evidence=rq(A.loc[x.region, "factor_min_evidence_choices"]),
                     RQ_ACR_p5=rq(A.loc[x.region, "long_term_factor_p95"]), RQ_ACR_p95=rq(A.loc[x.region, "long_term_factor_p5"]),
                     RQ_national_TAN_minus10=base * 0.9, RQ_national_TAN_plus10=base * 1.1,
                     RQ_fish_TAN_minus10=rq(F[x.region], 0.9), RQ_fish_TAN_plus10=rq(F[x.region], 1.1),
                     RQ_fish_DL_half=rq(F[x.region], 0.5) if x.at_DL else np.nan))
sens = pd.DataFrame(rows)
sens["class_changes_with_fish_factor"] = (sens.RQ_national >= 1) != (sens.RQ_fish_adjusted >= 1)
sens["national_class_within_TAN_precision"] = (sens.RQ_national_TAN_minus10 >= 1) != (sens.RQ_national_TAN_plus10 >= 1)
sens.to_csv(f"{OUT}/ammonia_site_sensitivity.tsv", sep="\t", index=False)

env = t.groupby("region").agg(n_sites=("site", "size"), T_min=("T", "min"), T_max=("T", "max"), T_median=("T", "median"),
                              pH_min=("pH", "min"), pH_max=("pH", "max"), TAN_min=("TAN", "min"), TAN_max=("TAN", "max"),
                              n_at_DL=("at_DL", "sum"), n_T_above_30=("T", lambda v: (v > 30).sum())).loc[REGIONS]
env.to_csv(f"{OUT}/temperature_pH_by_region.tsv", sep="\t")
pd.set_option("display.width", 250, "display.max_columns", 40)
print(cnt.round(3).T.to_string()); print(acr.round(3).to_string()); print(env.round(2).to_string())
print(sens[(sens.RQ_ACR_p95 >= 1) | (sens.RQ_national_TAN_plus10 >= 1) | (sens.RQ_fish_TAN_plus10 >= 1)].round(3).T.to_string())

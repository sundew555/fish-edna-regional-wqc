#!/usr/bin/env python3
"""Site-level ammonia risk quotients with national and fish-refined regional criteria.

Ammonia toxicity depends on pH and temperature, which were measured together with NH3-N in the same
water samples, so site-specific criteria and exposure-matched RQs are calculated for each site.

National criteria   MEE (2020) freshwater aquatic-life criteria for total ammonia nitrogen: short-term (1-h)
                    and long-term (4-d) values tabulated for 6 temperatures x 12 pH levels
                    (data/ammonia_wqc/mee2020_criteria.tsv). Site criteria are bilinearly interpolated on
                    log10(criterion) at the measured T and pH (clamped to 5-30 degC and pH 6-9, the
                    range for which the criteria were derived).
Regional factor     GM(regional key taxa) / GM(all fish), using the fish species mean acute values
                    at baseline (pH 7.0) from Table 17 of the MEE technical report and the same evidence
                    hierarchy as 06_toxicity_wqc.py (species -> congeneric -> family -> order -> all fish).
                    Vertebrate pH corrections are species-independent, so the factor holds at any pH/T.
                    The factor is applied to the short-term criteria (primary); applying it to the long-term
                    criteria assumes a common acute-to-chronic ratio among fish (sensitivity).
RQ = measured TAN / criterion.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
OUT = "results/09_ammonia"
os.makedirs(OUT, exist_ok=True)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
DL = 0.025  # mg/L, detection limit of HJ 535-2009 (Nessler); values at the DL give upper-bound RQs

# ------------------------------------------------------------------ 1. fish toxicity and regional factors
smav = pd.read_csv("data/ammonia_wqc/fish_smav_baseline.tsv", sep="\t")
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))
smav = smav.groupby("species_name", as_index=False)["SMAV_mgN_L"].agg(gm)
smav["genus"] = smav.species_name.str.split().str[0]
ref = pd.read_csv("data/reference/reference_taxonomy.tsv", sep="\t")
g2f = ref.dropna(subset=["genus", "family"]).groupby("genus")["family"].agg(lambda x: x.mode().iloc[0])
g2o = ref.dropna(subset=["genus", "order"]).groupby("genus")["order"].agg(lambda x: x.mode().iloc[0])
smav["family"] = smav.genus.map(g2f)
smav["order"] = smav.genus.map(g2o).fillna("incertae sedis (" + smav.family + ")")  # e.g. Moronidae has no NCBI order
assert smav.family.notna().all(), smav[smav.family.isna()]
smav.to_csv(f"{OUT}/fish_smav_ammonia.tsv", sep="\t", index=False)
tox_nat = gm(smav.SMAV_mgN_L)


def assign(row):
    if row.level == "species":
        hit = smav[smav.species_name == row.taxon]
        if len(hit):
            return "direct", gm(hit.SMAV_mgN_L), list(hit.species_name)
    for lvl, col in (("congeneric", "genus"), ("same-family", "family"), ("same-order", "order")):
        hit = smav[smav[col] == row[col]]
        if len(hit):
            return lvl, gm(hit.SMAV_mgN_L), list(hit.species_name)
    return "all-fish", tox_nat, list(smav.species_name)


rep = pd.read_csv("results/05_representative/representative_taxa_scenarios.tsv", sep="\t")
rows = []
for _, row in rep.iterrows():
    lvl, val, src = assign(row)
    rows.append(dict(scenario=row.scenario, region=row.region, taxon=row.taxon, evidence=lvl, value=val,
                     source_species="; ".join(src[:6]) + (" ..." if len(src) > 6 else "")))
asg = pd.DataFrame(rows)
asg.to_csv(f"{OUT}/ammonia_taxon_assignment.tsv", sep="\t", index=False)

fac = []
for (scen, region), a in asg.groupby(["scenario", "region"]):
    analyses = {"primary": a.value}
    if scen == "primary":
        analyses["direct_congeneric"] = a.loc[a.evidence.isin(["direct", "congeneric"]), "value"]
        analyses["unique_source"] = a.drop_duplicates("source_species").value
    for how, v in analyses.items():
        fac.append(dict(scenario=scen, analysis=how, region=region, n_taxa=len(v),
                        tox_region=gm(v) if len(v) else np.nan, tox_national_fish=tox_nat,
                        factor=gm(v) / tox_nat if len(v) else np.nan))
fac = pd.DataFrame(fac)
fac.to_csv(f"{OUT}/ammonia_regional_factor.tsv", sep="\t", index=False)
F = fac[(fac.scenario == "primary") & (fac.analysis == "primary")].set_index("region").factor

# ------------------------------------------------------------------ 2. site criteria and RQ
crit = pd.read_csv("data/ammonia_wqc/mee2020_criteria.tsv", sep="\t")
PH = np.array([float(c) for c in crit.columns[2:]])
TT = np.array(sorted(crit["T"].unique()), float)


def criterion(kind, t, ph):
    g = np.log10(crit[crit.type == kind].set_index("T").loc[TT, crit.columns[2:]].to_numpy(float))
    t, ph = np.clip(t, TT[0], TT[-1]), np.clip(ph, PH[0], PH[-1])
    i = min(np.searchsorted(TT, t, side="right") - 1, len(TT) - 2)
    j = min(np.searchsorted(PH, ph, side="right") - 1, len(PH) - 2)
    u, w = (t - TT[i]) / (TT[i + 1] - TT[i]), (ph - PH[j]) / (PH[j + 1] - PH[j])
    v = (1 - u) * (1 - w) * g[i, j] + u * (1 - w) * g[i + 1, j] + (1 - u) * w * g[i, j + 1] + u * w * g[i + 1, j + 1]
    return 10 ** v


env = pd.read_excel("data/water_quality.xlsx", sheet_name="Sheet1")
env = env.rename(columns={env.columns[0]: "region", "#SampleID": "site"})
env["site"] = env.site.astype(str).str.replace(r"_8$", "", regex=True)
meta = pd.read_csv("results/03_community/sample_meta.tsv", sep="\t")
site = env[["region", "site", "T", "pH", "NH3-N"]].rename(columns={"NH3-N": "TAN"}).copy()
site["eDNA_retained"] = site.site.isin(meta.site.str.replace(r"_8$", "", regex=True))
site["at_DL"] = np.isclose(site.TAN, DL)
site["T_clamped"] = ~site["T"].between(5, 30)
for kind in ("short", "long"):
    site[f"WQC_{kind}_national"] = [criterion(kind, t, p) for t, p in zip(site["T"], site.pH)]
    site[f"WQC_{kind}_regional"] = site[f"WQC_{kind}_national"] * site.region.map(F)
    for basis in ("national", "regional"):
        site[f"RQ_{kind}_{basis}"] = site.TAN / site[f"WQC_{kind}_{basis}"]
site.to_csv(f"{OUT}/ammonia_site_rq.tsv", sep="\t", index=False)


def cat(rq):
    return pd.cut(rq, [0, 0.1, 1, np.inf], right=False, labels=["RQ<0.1", "0.1<=RQ<1", "RQ>=1"])


summ = []
for region, s in site.groupby("region"):
    for kind in ("short", "long"):
        for basis in ("national", "regional"):
            rq = s[f"RQ_{kind}_{basis}"]
            c = cat(rq).value_counts()
            summ.append(dict(region=region, criterion=kind, basis=basis, n_sites=len(s), median_RQ=rq.median(),
                             max_RQ=rq.max(), **{k: int(c.get(k, 0)) for k in ["RQ<0.1", "0.1<=RQ<1", "RQ>=1"]}))
summ = pd.DataFrame(summ)
summ["region"] = pd.Categorical(summ.region, REGIONS, ordered=True)
summ = summ.sort_values(["region", "criterion", "basis"])
summ.to_csv(f"{OUT}/ammonia_rq_summary.tsv", sep="\t", index=False)

pd.set_option("display.width", 220)
print("fish species:", len(smav), "national fish GM SMAV (mg N/L):", round(tox_nat, 2))
print(asg[asg.scenario == "primary"][["region", "taxon", "evidence", "value"]].round(2).to_string(index=False))
print(fac.round(3).to_string(index=False))
print(site.round(3).to_string(index=False))
print(summ.round(3).to_string(index=False))

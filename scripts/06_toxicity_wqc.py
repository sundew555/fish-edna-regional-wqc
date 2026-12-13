#!/usr/bin/env python3
"""Toxicity evidence, national SSD and regional fish-based WQC refinement.

Toxicity records come from US EPA ECOTOX (ASCII release 09/15/2026), independently of the eDNA data.
Endpoint rules follow the companion zooplankton study: chronic (NOEC/LOEC/MATC) for Cd, Pb and
chlorpyrifos; acute (LC50/EC50) for Cu, Zn, Cr(VI), carbaryl and pentachlorophenol.

National WQC
  * primary: the common national WQC reference reported in the companion zooplankton study
    (identical reference values make the fish- and zooplankton-based refinements directly comparable);
  * check: re-derived here by SSD on all freshwater species in the compiled dataset
    (normal, log-normal, logistic, log-logistic; lowest RMSE; HC5 / AF with AF = 2).
Regional WQC = National WQC x GM(regional key taxa) / GM(all fish species in the dataset)
Evidence hierarchy per taxon: species -> congeneric -> same family -> same order -> all-fish proxy.
"""
import os
import re
import numpy as np
import pandas as pd
from scipy import stats, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
ECO = "data/ecotox/ecotox_ascii_09_15_2026"
OUT = "results/06_wqc"
os.makedirs(OUT, exist_ok=True)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]

CHEMS = {  # name: (CAS list, metal symbol or None, molecular/atomic weight, mode)
    "Cu": ([7440508, 7758987, 7758998, 7447394, 10125130, 3251238, 142712], "Cu", 63.546, "acute"),
    "Zn": ([7440666, 7733020, 7446200, 7646857, 10196186, 7779886, 557346, 5970456], "Zn", 65.38, "acute"),
    "Cd": ([7440439, 10108642, 10124364, 7790785, 10022681, 10325947, 543908], "Cd", 112.41, "chronic"),
    "Pb": ([7439921, 10099748, 301042, 6080564, 7758954], "Pb", 207.2, "chronic"),
    "Cr(VI)": ([18540299, 7778509, 7789006, 10588019, 7775113, 1333820, 7789095, 7789120], "Cr", 51.996, "acute"),
    "Carbaryl": ([63252], None, 201.22, "acute"),
    "PCP": ([87865, 131522], None, 266.34, "acute"),
    "Chlorpyrifos": ([2921882], None, 350.59, "chronic"),
}
# common national WQC reference (ug/L) reported in the companion zooplankton study (Ding et al., Water Res. 2027)
NATIONAL_REF = {"Cu": 1.77, "Zn": 99.1, "Cd": 0.345, "Pb": 7.21, "Cr(VI)": 49.7,
                "Carbaryl": 3.41, "PCP": 15.44, "Chlorpyrifos": 0.041}
CR_ION = {"Cr": 1.0, "CrVI": 1.0, "Cr2O7": 2 * 51.996 / 215.99, "CrO4": 51.996 / 115.99, "CrO3": 51.996 / 99.99}
MASS = {"ug/l": 1.0, "ppb": 1.0, "ug/dm3": 1.0, "mg/l": 1e3, "ppm": 1e3, "mg/dm3": 1e3, "ng/l": 1e-3,
        "ppt": 1e-3, "ug/ml": 1e3, "g/l": 1e6, "mg/ml": 1e6, "ng/ml": 1.0}
MOLAR = {"um": 1.0, "umol/l": 1.0, "mm": 1e3, "mmol/l": 1e3, "nm": 1e-3, "nmol/l": 1e-3, "mol/l": 1e6, "m": 1e6}
ACUTE_EP, CHRONIC_EP = {"LC50", "EC50"}, {"NOEC", "LOEC", "MATC"}
ACUTE_EFF = {"MOR", "ITX", "IMM", "POP", "GRO"}
CHRONIC_EFF = {"MOR", "GRO", "REP", "DVP", "POP"}

# ------------------------------------------------------------------ 1. clean records
t = pd.read_csv(f"{ECO}/../tests_subset.tsv", sep="\t", dtype=str)
r = pd.read_csv(f"{ECO}/../results_subset.tsv", sep="\t", dtype=str)
sp = pd.read_csv(f"{ECO}/validation/species.txt", sep="|", dtype=str)
d = r.merge(t, on="test_id").merge(sp, on="species_number", how="left")
cas2chem = {c: k for k, v in CHEMS.items() for c in v[0]}
d["chem"] = pd.to_numeric(d["test_cas"]).map(cas2chem)
d = d[d["media_type"].str.startswith("FW", na=False)]
d["endpoint"] = d["endpoint"].str.replace(r"[*/]", "", regex=True).str.strip()
d["effect"] = d["effect"].str.replace(r"[~*/]", "", regex=True).str.strip()
d = d[d["conc1_mean_op"].isna() | d["conc1_mean_op"].isin(["=", "~"])]
d["val"] = pd.to_numeric(d["conc1_mean"].str.replace(r"[*~ ,]", "", regex=True), errors="coerce")
d = d[d["val"] > 0]
unit = d["conc1_unit"].str.lower().str.replace(r"^(ai|ae)\s+", "", regex=True).str.strip()


def to_ugl(row, u):
    chem = row.chem
    _, metal, mw, _ = CHEMS[chem]
    factor = 1.0
    if metal:
        ion = str(row.ion1)
        if chem == "Cr(VI)":
            if ion not in CR_ION:
                return np.nan
            factor = CR_ION[ion]
            mw_basis = {"Cr": 51.996, "CrVI": 51.996, "Cr2O7": 215.99, "CrO4": 115.99, "CrO3": 99.99}[ion]
        else:
            element = int(row.test_cas) == CHEMS[chem][0][0]
            if not (ion == metal or (element and ion in ("NR", "--", "nan"))):
                return np.nan
            mw_basis = mw
    else:
        mw_basis = mw
    if u in MASS:
        return row.val * MASS[u] * factor
    if u in MOLAR:
        return row.val * MOLAR[u] * mw_basis * factor
    return np.nan


d["ugL"] = [to_ugl(row, u) for row, u in zip(d.itertuples(), unit)]
d = d[d["ugL"].notna()]
dur = pd.to_numeric(d["obs_duration_mean"], errors="coerce")
dunit = d["obs_duration_unit"].fillna("")
d["dur_h"] = np.where(dunit == "d", dur * 24, np.where(dunit == "h", dur, np.where(dunit == "wk", dur * 168, np.nan)))
d["is_fish"] = d["ecotox_group"].str.contains("Fish", na=False) & (d["class"] == "Actinopterygii")
grp = d["ecotox_group"].fillna("")
d["group"] = np.select([d.is_fish, grp.str.contains("Crustaceans"), grp.str.contains("Algae"),
                        grp.str.contains("Insects"), grp.str.contains("Amphibians")],
                       ["Fish", "Crustacean", "Algae", "Insect", "Amphibian"], "Other")

keep = []
for chem, (_, _, _, mode) in CHEMS.items():
    s = d[d.chem == chem]
    if mode == "acute":
        s = s[s.endpoint.isin(ACUTE_EP) & s.effect.isin(ACUTE_EFF)]
        ok = np.select([s.group == "Fish", s.group == "Crustacean", s.group == "Algae"],
                       [s.dur_h.between(48, 96), s.dur_h.between(24, 96), s.dur_h.between(48, 96)],
                       s.dur_h.between(24, 96))
        # fish acute endpoints are mortality-based LC50 only
        ok &= ~((s.group == "Fish") & ((s.endpoint != "LC50") | (s.effect != "MOR")))
    else:
        s = s[s.endpoint.isin(CHRONIC_EP) & s.effect.isin(CHRONIC_EFF)]
        ok = np.where(s.group == "Fish", s.dur_h >= 21 * 24,
                      np.where(s.group == "Algae", s.dur_h >= 72, s.dur_h >= 7 * 24))
    keep.append(s[ok])
rec = pd.concat(keep)
rec = rec.rename(columns={"latin_name": "species_name", "tax_order": "order"})
# Only records identified to species enter the dataset (revision): ECOTOX also holds results for genera ("sp."),
# higher taxa ("Insecta", "Cyprinidae"), whole communities ("Plankton", "Aquatic Community") and hybrids, which are
# not species and cannot enter an SSD or serve as a surrogate. Varieties and subspecies are merged into their species.
n_all = len(rec)
rec["species_name"] = rec["species_name"].astype(str).str.replace(r"\s+(var\.|ssp\.|subsp\.)\s+.*$", "", regex=True)
# Synonyms: ECOTOX names that differ from the NCBI names used in the eDNA annotation are mapped to the NCBI name,
# so that a tested species is matched to the same taxon in the eDNA data (genus is updated with the name).
SYNONYMS = {"Pelteobagrus fulvidraco": "Tachysurus fulvidraco", "Ophiocephalus punctatus": "Channa punctata"}
_syn = rec["species_name"].isin(SYNONYMS)
print("records renamed (synonyms):", rec[_syn].groupby(["chem", "species_name"]).size().to_dict())
rec.loc[_syn, "species_name"] = rec.loc[_syn, "species_name"].map(SYNONYMS)
rec.loc[_syn, "genus"] = rec.loc[_syn, "species_name"].str.split().str[0]
is_species = rec["species_name"].str.match(r"^[A-Z][a-z]+ [a-z][a-z\-]+$")
rec[~is_species].groupby(["chem", "species_name", "group"]).size().rename("n_records").reset_index() \
    .to_csv(f"{OUT}/excluded_non_species_entries.tsv", sep="\t", index=False)
rec = rec[is_species].copy()
print(f"records identified to species: {len(rec)} of {n_all}")
rec = rec[["chem", "species_name", "genus", "family", "order", "class", "group", "is_fish",
           "endpoint", "effect", "dur_h", "ugL", "reference_number" if "reference_number" in rec else "test_id"]]
rec.to_csv(f"{OUT}/toxicity_records_clean.tsv", sep="\t", index=False)

# species mean values (geometric mean of eligible records)
smv = (rec.groupby(["chem", "species_name", "genus", "family", "order", "group", "is_fish"], dropna=False)["ugL"]
       .agg(lambda x: float(np.exp(np.log(x).mean()))).rename("SMV").reset_index())
smv["n_records"] = rec.groupby(["chem", "species_name"])["ugL"].size().reindex(
    pd.MultiIndex.from_frame(smv[["chem", "species_name"]])).values

# harmonize fish families/orders with the NCBI taxonomy used for eDNA annotation (Cyprinidae split etc.)
ref = pd.read_csv("data/reference/reference_taxonomy.tsv", sep="\t")
g2f = ref.dropna(subset=["genus", "family"]).groupby("genus")["family"].agg(lambda x: x.mode().iloc[0])
g2o = ref.dropna(subset=["genus", "order"]).groupby("genus")["order"].agg(lambda x: x.mode().iloc[0])
fish = smv["is_fish"]
smv.loc[fish, "family"] = smv.loc[fish, "genus"].map(g2f).fillna(smv.loc[fish, "family"])
smv.loc[fish, "order"] = smv.loc[fish, "genus"].map(g2o).fillna(smv.loc[fish, "order"])
smv.to_csv(f"{OUT}/species_mean_values.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ 2. national SSD (check)
def hazen(n):
    return (np.arange(1, n + 1) - 0.5) / n


DISTS = {
    "normal": lambda x, m, s: stats.norm.cdf(x, m, s),
    "log-normal": lambda x, m, s: stats.norm.cdf(np.log10(x), m, s),
    "logistic": lambda x, m, s: stats.logistic.cdf(x, m, s),
    "log-logistic": lambda x, m, s: stats.logistic.cdf(np.log10(x), m, s),
}
PPF = {
    "normal": lambda p, m, s: stats.norm.ppf(p, m, s),
    "log-normal": lambda p, m, s: 10 ** stats.norm.ppf(p, m, s),
    "logistic": lambda p, m, s: stats.logistic.ppf(p, m, s),
    "log-logistic": lambda p, m, s: 10 ** stats.logistic.ppf(p, m, s),
}


def fit_ssd(vals):
    x = np.sort(vals)
    y = hazen(len(x))
    lx = np.log10(x)
    out = []
    for name, f in DISTS.items():
        p0 = (lx.mean(), lx.std()) if name.startswith("log") else (x.mean(), x.std())
        try:
            popt, _ = optimize.curve_fit(lambda xx, m, s: f(xx, m, abs(s)), x, y, p0=p0, maxfev=20000)
            m, s = popt[0], abs(popt[1])
            rmse = float(np.sqrt(np.mean((f(x, m, s) - y) ** 2)))
            hc5 = float(PPF[name](0.05, m, s))
            out.append(dict(model=name, mu=m, sigma=s, RMSE=rmse, HC5=hc5))
        except RuntimeError:
            pass
    res = pd.DataFrame(out)
    res["valid"] = res["HC5"] > 0
    return res


ssd_rows, ssd_fits = [], []
for chem in CHEMS:
    v = smv.loc[smv.chem == chem, "SMV"].values
    fits = fit_ssd(v)
    fits["chem"] = chem
    ssd_fits.append(fits)
    best = fits[fits.valid].sort_values("RMSE").iloc[0]
    sub = smv[smv.chem == chem]
    ssd_rows.append(dict(chem=chem, mode=CHEMS[chem][3], n_species=len(v),
                         n_fish=int(sub.is_fish.sum()), n_groups=sub.group.nunique(),
                         best_model=best.model, RMSE=best.RMSE, HC5=best.HC5, WQC_rederived=best.HC5 / 2,
                         WQC_common_reference=NATIONAL_REF[chem]))
ssd = pd.DataFrame(ssd_rows)
ssd.to_csv(f"{OUT}/national_ssd.tsv", sep="\t", index=False)
pd.concat(ssd_fits).to_csv(f"{OUT}/national_ssd_all_fits.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ 3. regional refinement
fsmv = smv[smv.is_fish].copy()
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))
tox_nat = fsmv.groupby("chem")["SMV"].agg(gm)
rep = pd.read_csv("results/05_representative/representative_taxa_scenarios.tsv", sep="\t")
LEVELS = ["direct", "congeneric", "same-family", "same-order", "all-fish"]


def assign(row, chem):
    s = fsmv[fsmv.chem == chem]
    if row.level == "species":
        hit = s[s.species_name == row.taxon]
        if len(hit):
            return "direct", gm(hit.SMV), list(hit.species_name)
    for lvl, col in (("congeneric", "genus"), ("same-family", "family"), ("same-order", "order")):
        hit = s[s[col] == row[col]]
        if len(hit):
            return lvl, gm(hit.SMV), list(hit.species_name)
    return "all-fish", tox_nat[chem], list(s.species_name)


assign_rows = []
for (scen, region), g in rep.groupby(["scenario", "region"]):
    for _, row in g.iterrows():
        for chem in CHEMS:
            lvl, val, src = assign(row, chem)
            assign_rows.append(dict(scenario=scen, region=region, taxon=row.taxon, chem=chem, evidence=lvl,
                                    value=val, n_source_species=len(src),
                                    source_species="; ".join(src[:8]) + (" ..." if len(src) > 8 else "")))
asg = pd.DataFrame(assign_rows)
asg.to_csv(f"{OUT}/taxon_toxicity_assignment.tsv", sep="\t", index=False)


def regional(a, how):
    if how == "primary":
        v = a["value"]
    elif how == "unique_source":       # each distinct underlying source-species set counted once
        v = a.drop_duplicates("source_species")["value"]
    elif how == "direct_only":
        v = a.loc[a.evidence == "direct", "value"]
    elif how == "direct_congeneric":
        v = a.loc[a.evidence.isin(["direct", "congeneric"]), "value"]
    return (gm(v), len(v)) if len(v) else (np.nan, 0)


wqc_rows = []
for (scen, region, chem), a in asg.groupby(["scenario", "region", "chem"]):
    for how in ["primary", "unique_source", "direct_only", "direct_congeneric"]:
        if scen != "primary" and how != "primary":
            continue
        treg, n = regional(a, how)
        ratio = treg / tox_nat[chem]
        wqc_rows.append(dict(scenario=scen, analysis=how, region=region, chem=chem, n_taxa_used=n,
                             tox_region=treg, tox_national_fish=tox_nat[chem], ratio=ratio,
                             national_ref=NATIONAL_REF[chem], regional_wqc=NATIONAL_REF[chem] * ratio,
                             national_rederived=float(ssd.set_index("chem").loc[chem, "WQC_rederived"]),
                             regional_wqc_rederived=float(ssd.set_index("chem").loc[chem, "WQC_rederived"]) * ratio))
wqc = pd.DataFrame(wqc_rows)
wqc["direction"] = np.select([wqc.ratio > 1.05, wqc.ratio < 0.95], ["higher", "lower"], "unchanged")
wqc.to_csv(f"{OUT}/regional_wqc_all.tsv", sep="\t", index=False)
prim = wqc[(wqc.scenario == "primary") & (wqc.analysis == "primary")]
prim.pivot(index="chem", columns="region", values="regional_wqc")[REGIONS].to_csv(f"{OUT}/regional_wqc_primary.tsv", sep="\t")

ev = asg[asg.scenario == "primary"].evidence.value_counts().reindex(LEVELS).fillna(0).astype(int)
ev.to_frame("n").assign(pct=lambda x: 100 * x.n / x.n.sum()).to_csv(f"{OUT}/evidence_levels_primary.tsv", sep="\t")

pd.set_option("display.width", 200)
print(ssd.round(4).to_string())
print("\nFish national GM (ug/L):", tox_nat.round(3).to_dict())
print("\nPrimary regional WQC (ug/L):")
print(prim.pivot(index="chem", columns="region", values="regional_wqc")[REGIONS].round(3))
print("\nEvidence:", ev.to_dict())

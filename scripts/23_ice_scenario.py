#!/usr/bin/env python3
"""Interspecies correlation estimation (ICE) as an alternative to taxonomic surrogates (sensitivity analysis).

ICE models (Raimondo et al., 2010; Web-ICE methodology) are log-linear regressions between the acute toxicity
of a predicted taxon and that of a surrogate species across many chemicals. Here they are fitted to all fish
48-96 h LC50 (mortality) records in the ECOTOX release used by 06_toxicity_wqc.py, excluding the CAS numbers of
the pollutant being predicted, so that no model is fitted with the value it predicts.

Model acceptance (Web-ICE guidance): n >= 5 shared chemicals, slope P < 0.05, R2 >= 0.6, MSE <= 0.22, and the
surrogate value inside the range of surrogate values used to fit the model.

The estimate for a taxon is the geometric mean of the predictions of all accepted models (ICE_COMBINE=best
uses only the model with the lowest MSE).

1. Validation: (a) every tested genus or family is withheld in turn for each acute pollutant and its mean is
   predicted by ICE and by the next taxonomic level (same family for a genus, same order for a family) and by
   the all-fish mean; (b) single species withheld, ICE vs the congeneric and same-family means.
2. Scenario: on the primary assignments and on those with the literature values of script 22 added,
   assignments of the acute pollutants at the same-family, same-order or all-fish level are replaced by the
   ICE estimate for the most specific level (species, genus, family) with an accepted model; direct and
   congeneric assignments are kept. Cd, Pb and chlorpyrifos are left unchanged because the models are acute.
Run after 06 and 22. Environment: ICE_MIN_N (default 5), ICE_COMBINE (mean), ICE_TAG (output suffix).
Outputs: results/23_ice/*.tsv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
ECO = "data/ecotox/ecotox_ascii_09_15_2026"
OUT = "results/23_ice"
os.makedirs(OUT, exist_ok=True)
ACUTE = ["Cu", "Zn", "Cr(VI)", "Carbaryl", "PCP"]
REF = {"Cu": 1.77, "Zn": 99.1, "Cr(VI)": 49.7, "Carbaryl": 3.41, "PCP": 15.44}
MIN_N = int(os.environ.get("ICE_MIN_N", 5)); MAX_P, MIN_R2, MAX_MSE = 0.05, 0.6, 0.22
COMBINE = os.environ.get("ICE_COMBINE", "mean")      # mean: geometric mean of accepted models (default); best: lowest-MSE model
OUT = OUT + os.environ.get("ICE_TAG", "")
os.makedirs(OUT, exist_ok=True)
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))

# CAS numbers of each pollutant, as in 06_toxicity_wqc.py
src = open(os.path.join(HERE, "06_toxicity_wqc.py"), encoding="utf-8").read()
CHEMS = eval(src[src.index("CHEMS = {") + len("CHEMS = "): src.index("}\n", src.index("CHEMS = {")) + 1])
CAS = {c: {str(x) for x in v[0]} for c, v in CHEMS.items()}

# ------------------------------------------------------------------ 1. all-chemical fish LC50 matrix
sp = pd.read_csv(f"{ECO}/validation/species.txt", sep="|", dtype=str,
                 usecols=["species_number", "latin_name", "class", "tax_order", "family", "genus"])
t = pd.read_csv(f"{ECO}/tests.txt", sep="|", dtype=str,
                usecols=["test_id", "test_cas", "species_number", "media_type"])
fishsp = sp[sp["class"].isin(["Actinopterygii", "Teleostei"])].species_number
t = t[t.species_number.isin(fishsp) & t.media_type.str.startswith("FW", na=False)]
r = pd.read_csv(f"{ECO}/results.txt", sep="|", dtype=str,
                usecols=["test_id", "obs_duration_mean", "obs_duration_unit", "endpoint", "effect",
                         "conc1_type", "conc1_mean", "conc1_unit"])
r = r[r.test_id.isin(t.test_id)]
r = r[(r.endpoint.str.replace(r"[/*]", "", regex=True) == "LC50") & (r.effect.str.replace(r"[/~*]", "", regex=True) == "MOR")]
r["dur"] = pd.to_numeric(r.obs_duration_mean, errors="coerce")
r = r[(r.obs_duration_unit == "h") & r.dur.between(48, 96) & (r.conc1_type != "F")]
UNIT = {"ug/L": 1, "mg/L": 1e3, "ng/L": 1e-3, "g/L": 1e6, "ppm": 1e3, "ppb": 1,
        "AI ug/L": 1, "AI mg/L": 1e3, "ai ug/L": 1, "ai mg/L": 1e3, "ug/l": 1, "mg/l": 1e3}
v = pd.to_numeric(r.conc1_mean.str.replace(r"[^0-9.eE+-]", "", regex=True), errors="coerce")
r["ugL"] = v * r.conc1_unit.map(UNIT)
r = r[r.ugL > 0]
d = r.merge(t, on="test_id").merge(sp, on="species_number")
d["species_name"] = d.latin_name.str.replace(r"\s+(var\.|ssp\.|subsp\.)\s+.*$", "", regex=True)
SYN = {"Pelteobagrus fulvidraco": "Tachysurus fulvidraco", "Ophiocephalus punctatus": "Channa punctata",
       "Rhinogobius giurinus": "Rhinogobius similis"}
d["species_name"] = d.species_name.replace(SYN)
d = d[d.species_name.str.match(r"^[A-Z][a-z]+ [a-z][a-z\-]+$")]
d["genus"] = d.species_name.str.split().str[0]
ref = pd.read_csv("data/reference/reference_taxonomy.tsv", sep="\t")
g2f = ref.dropna(subset=["genus", "family"]).groupby("genus")["family"].agg(lambda x: x.mode().iloc[0])
g2o = ref.dropna(subset=["genus", "order"]).groupby("genus")["order"].agg(lambda x: x.mode().iloc[0])
d["family"] = d.genus.map(g2f).fillna(d.family)
d["order"] = d.genus.map(g2o).fillna(d.tax_order)
d["cas"] = d.test_cas.astype(str)
M = d.groupby(["cas", "species_name"]).ugL.agg(gm).unstack()          # chemical x species (ug/L)
L = np.log10(M)
tax = d.drop_duplicates("species_name").set_index("species_name")[["genus", "family", "order"]]
print(f"ICE data: {len(d)} records, {M.shape[0]} chemicals, {M.shape[1]} fish species")
pd.DataFrame({"records": [len(d)], "chemicals": [M.shape[0]], "species": [M.shape[1]]}).to_csv(
    f"{OUT}/ice_dataset_size.tsv", sep="\t", index=False)


def taxon_series(members, exclude_cas):
    """log10 toxicity of a taxon (mean of member species' log values) for every chemical."""
    cols = [m for m in members if m in L.columns]
    if not cols:
        return None
    s = L[cols].mean(axis=1, skipna=True)
    return s[~s.index.isin(exclude_cas)].dropna()


def fit(y, surrogate, exclude_cas):
    if surrogate not in L.columns:
        return None
    x = L[surrogate]
    x = x[~x.index.isin(exclude_cas)].dropna()
    common = y.index.intersection(x.index)
    if len(common) < MIN_N:
        return None
    xx, yy = x[common].values, y[common].values
    if np.ptp(xx) == 0:
        return None
    res = stats.linregress(xx, yy)
    mse = float(np.sum((yy - (res.intercept + res.slope * xx)) ** 2) / (len(xx) - 2))
    return dict(n=len(xx), slope=res.slope, intercept=res.intercept, r2=res.rvalue ** 2, p=res.pvalue,
                mse=mse, xmin=xx.min(), xmax=xx.max())


def accepted(m, xval):
    return (m is not None and m["p"] < MAX_P and m["r2"] >= MIN_R2 and m["mse"] <= MAX_MSE
            and m["xmin"] <= xval <= m["xmax"])


smv = pd.read_csv("results/06_wqc/species_mean_values.tsv", sep="\t")
fsmv = smv[smv.is_fish & smv.chem.isin(ACUTE)].copy()


def ice_predict(members, chem, exclude_species=()):
    """Best accepted ICE prediction (lowest MSE) for a taxon defined by its member species."""
    y = taxon_series([m for m in members if m not in exclude_species], CAS[chem])
    if y is None or len(y) < MIN_N:
        return None
    surr = fsmv[(fsmv.chem == chem) & ~fsmv.species_name.isin(members)]
    ok = []
    for _, s in surr.iterrows():
        xval = np.log10(s.SMV)
        m = fit(y, s.species_name, CAS[chem])
        if accepted(m, xval):
            ok.append(dict(m, surrogate=s.species_name, surrogate_ugL=s.SMV,
                           pred_ugL=10 ** (m["intercept"] + m["slope"] * xval)))
    if not ok:
        return None
    best = min(ok, key=lambda m: m["mse"])
    if COMBINE == "mean":
        best = dict(best, pred_ugL=gm([m["pred_ugL"] for m in ok]), n_models=len(ok),
                    surrogate="; ".join(m["surrogate"] for m in ok[:6]) + (" ..." if len(ok) > 6 else ""))
    return best


# ------------------------------------------------------------------ 2. validation against same-family surrogates
val = []
for chem in ACUTE:
    s = fsmv[fsmv.chem == chem]
    for _, row in s.iterrows():
        conf = s[(s.family == row.family) & (s.species_name != row.species_name)]
        if conf.empty:
            continue
        fam_members = [m for m in tax.index[tax.family == row.family]]
        p = ice_predict(fam_members, chem, exclude_species=(row.species_name,))
        val.append(dict(chem=chem, species=row.species_name, family=row.family, observed=row.SMV,
                        same_family=gm(conf.SMV), ice=p["pred_ugL"] if p else np.nan,
                        ice_surrogate=p["surrogate"] if p else "", ice_n=p["n"] if p else np.nan,
                        ice_r2=p["r2"] if p else np.nan))
val = pd.DataFrame(val)
val.to_csv(f"{OUT}/ice_validation_by_species.tsv", sep="\t", index=False)
both = val.dropna(subset=["ice"])
lerr = lambda a: np.log10(both[a] / both.observed)
# genus level: withheld species predicted by the genus ICE model vs the congeneric mean
gval = []
for chem in ACUTE:
    s = fsmv[fsmv.chem == chem]
    for _, row in s.iterrows():
        cong = s[(s.genus == row.genus) & (s.species_name != row.species_name)]
        if cong.empty:
            continue
        p = ice_predict(list(tax.index[tax.genus == row.genus]), chem, exclude_species=(row.species_name,))
        if p:
            gval.append(dict(chem=chem, species=row.species_name, observed=row.SMV, congeneric=gm(cong.SMV),
                             ice=p["pred_ugL"]))
gval = pd.DataFrame(gval)
gval.to_csv(f"{OUT}/ice_validation_genus_level.tsv", sep="\t", index=False)
ge = lambda a: np.log10(gval[a] / gval.observed)
summ = pd.DataFrame([dict(n_species_values=len(val), n_with_ice_model=len(both),
                          genus_n=len(gval), genus_rmse_ice=float(np.sqrt((ge("ice") ** 2).mean())) if len(gval) else np.nan,
                          genus_rmse_congeneric=float(np.sqrt((ge("congeneric") ** 2).mean())) if len(gval) else np.nan,
                          rmse_ice=float(np.sqrt((lerr("ice") ** 2).mean())),
                          rmse_same_family=float(np.sqrt((lerr("same_family") ** 2).mean())),
                          within5_ice=float((lerr("ice").abs() <= np.log10(5)).mean()),
                          within5_same_family=float((lerr("same_family").abs() <= np.log10(5)).mean()))])
summ.to_csv(f"{OUT}/ice_validation_summary.tsv", sep="\t", index=False)
print(summ.T)

# whole-taxon withheld: every tested species of a genus or family is removed for the pollutant, as for a
# key taxon without any value; the taxon mean is then predicted by ICE and by the coarser surrogate means
# that the evidence hierarchy would use (same family / same order / all fish).
wval = []
for chem in ACUTE:
    s = fsmv[fsmv.chem == chem]
    for level, nxt in (("genus", "family"), ("family", "order")):
        for name, g in s.groupby(level):
            rest = s[s[level] != name]
            p = ice_predict(list(tax.index[tax[level] == name]), chem)
            up = rest[rest[nxt] == g[nxt].iloc[0]]
            row = dict(chem=chem, level=level, taxon=name, n_species=len(g), observed=gm(g.SMV),
                       ice=p["pred_ugL"] if p else np.nan, ice_n=p["n"] if p else np.nan,
                       ice_models=p.get("n_models", 1) if p else 0,
                       next_level=gm(up.SMV) if len(up) else np.nan, all_fish=gm(rest.SMV))
            if level == "genus":
                fam_order = g.order.iloc[0]
                o = rest[(rest.order == fam_order) & (rest.family != g.family.iloc[0])]
                row["same_order"] = gm(o.SMV) if len(o) else np.nan
            else:
                row["same_order"] = row["next_level"]
            wval.append(row)
wval = pd.DataFrame(wval)
wval.to_csv(f"{OUT}/ice_validation_taxon_withheld.tsv", sep="\t", index=False)
summ_rows = []
for level, g in wval.groupby("level"):
    g = g.dropna(subset=["ice"])
    for col in ("ice", "next_level", "same_order", "all_fish"):
        h = g.dropna(subset=[col])
        e = np.log10(h[col] / h.observed)
        summ_rows.append(dict(withheld=level, predictor=col, n=len(h), rmse=float(np.sqrt((e ** 2).mean())),
                              bias=float(e.mean()), within5=float((e.abs() <= np.log10(5)).mean())))
    # paired comparison on the taxa that have both an ICE prediction and the next-level mean
    h = g.dropna(subset=["next_level"])
    if len(h):
        ei, en = np.log10(h.ice / h.observed).abs(), np.log10(h.next_level / h.observed).abs()
        w = stats.wilcoxon(ei, en) if len(h) > 5 else None
        summ_rows.append(dict(withheld=level, predictor="paired ice vs next_level", n=len(h),
                              rmse=float(np.sqrt((np.log10(h.ice / h.observed) ** 2).mean())),
                              bias=float(np.sqrt((np.log10(h.next_level / h.observed) ** 2).mean())),
                              within5=float(w.pvalue) if w else np.nan))
wsum = pd.DataFrame(summ_rows)
wsum.to_csv(f"{OUT}/ice_validation_taxon_withheld_summary.tsv", sep="\t", index=False)
print(wsum.round(3).to_string())

# ------------------------------------------------------------------ 3. scenarios for the key taxa
# Base assignments: (a) primary (06_toxicity_wqc.py); (b) primary plus literature values for Cu, Zn and Cr(VI)
# (22_literature_direct_data_whatif.py). In each, acute assignments at the same-family, same-order or all-fish
# level are replaced by the ICE prediction for the most specific level with an accepted model.
asg = pd.read_csv("results/06_wqc/taxon_toxicity_assignment.tsv", sep="\t")
asg = asg[(asg.scenario == "primary") & asg.chem.isin(ACUTE)][["region", "taxon", "chem", "evidence", "value"]]
nat0 = fsmv.groupby("chem").SMV.agg(gm)
lit_a = pd.read_csv("results/literature_whatif/assignments_by_scenario.tsv", sep="\t")
lit_a = lit_a[lit_a.scenario == "plus_literature"][["region", "taxon", "chem", "evidence", "value"]]
lit_w = pd.read_csv("results/literature_whatif/ratios_by_scenario.tsv", sep="\t")
lit_w = lit_w[lit_w.scenario == "plus_literature"]
nat_lit = nat0.copy()
for chem, g in lit_w.groupby("chem"):
    nat_lit[chem] = float((g.value / g.ratio).iloc[0])
base = {"primary": (asg, nat0),
        "plus_literature": (pd.concat([lit_a, asg[~asg.chem.isin(lit_a.chem.unique())]]), nat_lit)}
rep = pd.read_csv("results/05_representative/representative_taxa_scenarios.tsv", sep="\t")
rep = rep[rep.scenario == "primary"].drop_duplicates("taxon").set_index("taxon")
cache = {}


def ice_for(taxon, chem):
    if (taxon, chem) not in cache:
        k = rep.loc[taxon]
        genus = taxon.split()[0]
        levels = ([("ICE species", [taxon])] if k.level == "species" else []) + [
            ("ICE genus", list(tax.index[tax.genus == genus])),
            ("ICE family", list(tax.index[tax.family == k.family]))]
        cache[(taxon, chem)] = None
        for lvl, members in levels:
            p = ice_predict(members, chem) if members else None
            if p:
                cache[(taxon, chem)] = (lvl, p)
                break
    return cache[(taxon, chem)]


all_a, all_r = [], []
for name, (b, nat) in base.items():
    rows = []
    for _, a in b.iterrows():
        out = dict(base=name, region=a.region, taxon=a.taxon, chem=a.chem, evidence=a.evidence, value=a.value)
        if a.evidence in ("same-family", "same-order", "all-fish"):
            hit = ice_for(a.taxon, a.chem)
            if hit:
                lvl, p = hit
                out.update(evidence=lvl, value=p["pred_ugL"], ice_surrogates=p["surrogate"], ice_n=p["n"],
                           ice_models=p.get("n_models", 1), ice_r2_best=p["r2"], ice_mse_best=p["mse"],
                           replaced_evidence=a.evidence, replaced_value=a.value)
        rows.append(out)
    sc = pd.DataFrame(rows)
    all_a.append(sc)
    for (region, chem), g in sc.groupby(["region", "chem"]):
        p = b[(b.region == region) & (b.chem == chem)]
        all_r.append(dict(base=name, region=region, chem=chem, ratio_without_ice=gm(p.value) / nat[chem],
                          ratio_with_ice=gm(g.value) / nat[chem],
                          n_replaced=int(g.evidence.str.startswith("ICE").sum()), n_taxa=len(g)))
sc = pd.concat(all_a)
sc.to_csv(f"{OUT}/ice_assignments.tsv", sep="\t", index=False)
rat = pd.DataFrame(all_r)
rat["adjusted_without_ice_ugL"] = rat.ratio_without_ice * rat.chem.map(REF)
rat["adjusted_with_ice_ugL"] = rat.ratio_with_ice * rat.chem.map(REF)
rat.to_csv(f"{OUT}/ice_ratios.tsv", sep="\t", index=False)
print(sc.groupby("base").evidence.value_counts().unstack(0).to_string())
pd.set_option("display.width", 200)
print(rat.round(2).to_string())

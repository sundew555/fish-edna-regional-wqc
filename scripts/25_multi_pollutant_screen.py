#!/usr/bin/env python3
"""Equation (1) applied to every pollutant with enough fish data (revision, extension beyond the eight pollutants).

Data: all freshwater (media type FW or FW/) fish 48-96 h LC50 (mortality) records in the ECOTOX release used by 06_toxicity_wqc.py,
cleaned as in 23_ice_scenario.py (species-level names, ug/L). A pollutant (CAS number) enters the screen when at
least MIN_SP fish species have been tested. Durations reported in hours or days are both used. No pollutant is selected by its result.

For each region and pollutant the key taxa (05_key_taxa.py) receive a value through the same hierarchy as in the
main analysis (direct -> congeneric -> same family -> same order -> all-fish mean). The ratio
GM(key taxa) / GM(all tested fish) is the factor of Equation (1); no national reference value is needed.
Uncertainty: Monte Carlo with tier-specific errors from leave-one-species-out cross-validation pooled over all
screened pollutants (as in 14_eq1_validation.py, shared sources share one draw), 90 % interval.

Across pollutants: (a) number of ratios whose 90 % interval excludes 1, against the number expected by chance;
(b) direction consistency: the share of pollutants for which each region's key taxa are more tolerant than the
tested-fish mean, restricted to values with direct or congeneric data for at least half of the key taxa (grade A),
compared with random lists of the same size drawn from the eDNA screening units detected in any region
(one-sided P: share of random lists whose geometric-mean ratio is at least the observed one); robustness in section 5;
resident taxa withheld from calibration in section 6.
Environment: MIN_SP (default 10), NMC (default 4000), MP_TAG (output suffix; MIN_SP=5/15/20 are sensitivity runs).
Outputs: results/25_multi_pollutant/*.tsv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
ECO = "data/ecotox/ecotox_ascii_09_15_2026"
OUT = "results/25_multi_pollutant" + os.environ.get("MP_TAG", "")
os.makedirs(OUT, exist_ok=True)
MIN_SP = int(os.environ.get("MIN_SP", 10))
NMC = int(os.environ.get("NMC", 4000))
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
LEVELS = ["direct", "congeneric", "same-family", "same-order", "all-fish"]
rng = np.random.default_rng(2026)
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))

# ------------------------------------------------------------------ 1. fish LC50 records (as in 23_ice_scenario.py)
sp = pd.read_csv(f"{ECO}/validation/species.txt", sep="|", dtype=str,
                 usecols=["species_number", "latin_name", "class", "tax_order", "family", "genus"])
t = pd.read_csv(f"{ECO}/tests.txt", sep="|", dtype=str, usecols=["test_id", "test_cas", "species_number", "media_type"])
fishsp = sp[sp["class"].isin(["Actinopterygii", "Teleostei"])].species_number
t = t[t.species_number.isin(fishsp) & t.media_type.str.startswith("FW", na=False)]
r = pd.read_csv(f"{ECO}/results.txt", sep="|", dtype=str,
                usecols=["test_id", "obs_duration_mean", "obs_duration_unit", "endpoint", "effect",
                         "conc1_type", "conc1_mean_op", "conc1_mean", "conc1_unit"])
r = r[r.test_id.isin(t.test_id)]
r = r[(r.endpoint.str.replace(r"[/*]", "", regex=True) == "LC50") & (r.effect.str.replace(r"[/~*]", "", regex=True) == "MOR")]
r = r[r.conc1_mean_op.isna() | r.conc1_mean_op.isin(["=", "~"])]
r["dur"] = pd.to_numeric(r.obs_duration_mean, errors="coerce") * r.obs_duration_unit.map({"h": 1, "d": 24})
r = r[r.dur.between(48, 96) & (r.conc1_type != "F")]                 # durations given in hours or days
UNIT = {"ug/L": 1, "mg/L": 1e3, "ng/L": 1e-3, "g/L": 1e6, "ppm": 1e3, "ppb": 1, "mg/dm3": 1e3,
        "AI ug/L": 1, "AI mg/L": 1e3, "AI ng/L": 1e-3, "AI ppm": 1e3, "AI ppb": 1,
        "ai ug/L": 1, "ai mg/L": 1e3, "ae ug/L": 1, "ae mg/L": 1e3, "ug/l": 1, "mg/l": 1e3}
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
chem_names = pd.read_csv(f"{ECO}/validation/chemicals.txt", sep="|", dtype=str).set_index("cas_number").chemical_name

smv = d.groupby(["cas", "species_name"]).agg(SMV=("ugL", gm), n_records=("ugL", "size"),
                                             l_sd=("ugL", lambda x: np.log10(x).std(ddof=1))).reset_index()
nsp = smv.groupby("cas").size()
keep_cas = nsp[nsp >= MIN_SP].index
smv = smv[smv.cas.isin(keep_cas)].copy()
tax = d.drop_duplicates("species_name").set_index("species_name")[["genus", "family", "order"]]
smv = smv.join(tax, on="species_name")
smv["chemical"] = smv.cas.map(chem_names)
print(f"pollutants with >= {MIN_SP} tested fish species: {len(keep_cas)}; species mean values: {len(smv)}")
smv.to_csv(f"{OUT}/fish_species_mean_values.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ 2. cross-validation of the surrogate tiers
cv = []
for cas, s in smv.groupby("cas"):
    lv = np.log10(s.SMV.values)
    for i, row in enumerate(s.itertuples()):
        oth = np.ones(len(s), bool); oth[i] = False
        for tier, col in (("congeneric", "genus"), ("same-family", "family"), ("same-order", "order")):
            k = oth & (s[col].values == getattr(row, col))
            if tier == "same-family":
                k &= s.genus.values != row.genus
            if tier == "same-order":
                k &= s.family.values != row.family
            if k.any():
                cv.append(dict(cas=cas, tier=tier, err=float(lv[k].mean() - lv[i])))
        cv.append(dict(cas=cas, tier="all-fish", err=float(lv[oth].mean() - lv[i])))
cv = pd.DataFrame(cv)
SD = cv.groupby("tier").err.apply(lambda e: float(np.sqrt(np.mean(e ** 2)))).to_dict()
w = smv[smv.n_records >= 3]
SD_WITHIN = float(np.sqrt((w.l_sd ** 2 * (w.n_records - 1)).sum() / (w.n_records - 1).sum()))
cvs = cv.groupby("tier").err.agg(n="size", rmse_log10=lambda e: float(np.sqrt(np.mean(e ** 2))),
                                 bias_log10="mean").reindex(LEVELS[1:])
cvs.loc["direct (between-test SD of one record)"] = [len(w), SD_WITHIN, 0.0]
cvs.to_csv(f"{OUT}/surrogate_cv_summary.tsv", sep="\t")
print(cvs.round(3))

# ------------------------------------------------------------------ 3. key taxa and assignment
rep = pd.read_csv("results/05_representative/representative_taxa.tsv", sep="\t")
KEY = {g: list(x.taxon) for g, x in rep.groupby("region")}
units = pd.read_csv("results/02_annotation/asv_taxonomy.tsv", sep="\t").drop_duplicates("taxon") \
    .set_index("taxon")[["level", "genus", "family", "order"]]
by_cas = {c: s for c, s in smv.groupby("cas")}


def assign(taxon, cas):
    level, genus, family, order = units.loc[taxon]
    s = by_cas[cas]
    if level == "species":
        hit = s[s.species_name == taxon]
        if len(hit):
            return "direct", float(np.log10(hit.SMV.iloc[0])), (taxon,), int(hit.n_records.iloc[0])
    for lvl, col, val in (("congeneric", "genus", genus), ("same-family", "family", family), ("same-order", "order", order)):
        hit = s[s[col] == val]
        if len(hit):
            return lvl, float(np.log10(hit.SMV).mean()), tuple(sorted(hit.species_name)), 0
    return "all-fish", float(np.log10(s.SMV).mean()), ("all",), 0


def sigma(tier, nrec):
    return SD_WITHIN / np.sqrt(max(nrec, 1)) if tier == "direct" else SD[tier]


rows = []
for cas in keep_cas:
    lall = float(np.log10(by_cas[cas].SMV).mean())
    for reg in REGIONS:
        a = [assign(x, cas) for x in KEY[reg]]
        tiers = [x[0] for x in a]
        lv = np.array([x[1] for x in a])
        src = [x[2] for x in a]
        sg = np.array([sigma(x[0], x[3]) for x in a])
        uniq = {s_: i for i, s_ in enumerate(dict.fromkeys(src))}
        idx = np.array([uniq[s_] for s_ in src])
        usg = np.array([sg[np.where(idx == i)[0][0]] for i in range(len(uniq))])
        sim = 10 ** ((lv[None, :] + (rng.normal(0, 1, (NMC, len(uniq))) * usg)[:, idx]).mean(axis=1) - lall)
        lo, hi = np.percentile(sim, [5, 95])
        dc = sum(x in ("direct", "congeneric") for x in tiers) / len(tiers)
        dcl = [l for l, tr in zip(lv, tiers) if tr in ("direct", "congeneric")]
        rows.append(dict(cas=cas, chemical=chem_names.get(cas, ""), n_fish_species=int(nsp[cas]), region=reg,
                         n_key_taxa=len(a), **{f"n_{l}": tiers.count(l) for l in LEVELS},
                         frac_direct_or_congeneric=dc, evidence_grade="A" if dc >= 0.5 else "B" if dc > 0 else "C",
                         ratio=10 ** (lv.mean() - lall), ratio_p5=lo, ratio_p95=hi,
                         excludes_1=bool(lo > 1 or hi < 1),
                         ratio_direct_congeneric_only=10 ** (np.mean(dcl) - lall) if dcl else np.nan))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/ratios_all_pollutants.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ 4. summaries
summ = res.groupby(["region", "evidence_grade"]).agg(n=("ratio", "size"), n_excludes_1=("excludes_1", "sum"),
                                                     n_above_1=("excludes_1", lambda x: int(((res.loc[x.index, "ratio_p5"] > 1)).sum())),
                                                     n_below_1=("excludes_1", lambda x: int(((res.loc[x.index, "ratio_p95"] < 1)).sum())),
                                                     median_ratio=("ratio", "median")).reset_index()
summ.to_csv(f"{OUT}/summary_by_region_grade.tsv", sep="\t", index=False)
print(summ.to_string(index=False))
print(f"\nall values: {res.excludes_1.sum()} of {len(res)} exclude 1 (10 % expected by chance at a 90 % interval: "
      f"{0.1 * len(res):.0f})")

# screening units detected in any region (pool for the random lists)
pool = pd.read_csv("results/12_robustness/site_replicate_detection.tsv", sep="\t", index_col=0).columns[2:]
pool = [u for u in pool if u in units.index]
lpool = {cas: np.array([assign(u, cas)[1] for u in pool]) for cas in keep_cas}

# ------------------------------------------------------------------ 5. robustness of the direction result
# (i) one entry per substance: forms of one metal or metalloid in the same oxidation state, PCP/PCP-Na and
# ammonia/NH4Cl share one entry
# (the CAS with the most tested fish species is kept); (ii) the eight pollutants of the main analysis removed;
# (iii) grade A and B values; (iv) each key taxon left out in turn.
GROUPS = [{"7440508", "7758987", "7447394", "3251238"}, {"7440666", "7646857", "7733020"},
          {"7440439", "10108642", "10124364"}, {"7440020", "7718549", "7786814"}, {"7439976", "7487947"},   # Cu, Zn, Cd, Ni, Hg
          {"7778509", "7789006"}, {"1327533", "7784465"}, {"10102188", "7446084"},       # Cr(VI), As(III), Se(IV)
          {"87865", "131522"}, {"7664417", "12125029"}]
drop_dup = set()
for g_ in GROUPS:
    g_ = [c for c in g_ if c in nsp.index and c in set(keep_cas)]
    if len(g_) > 1:
        drop_dup |= set(sorted(g_, key=lambda c: -nsp[c])[1:])
print(f"entries {len(keep_cas)}; substances after merging forms {len(keep_cas) - len(drop_dup)}")
MAIN8 = {str(c) for c in [7440508, 7758987, 7758998, 7447394, 10125130, 3251238, 142712, 7440666, 7733020, 7446200,
                          7646857, 10196186, 7779886, 557346, 5970456, 7440439, 10108642, 10124364, 7790785, 10022681,
                          10325947, 543908, 7439921, 10099748, 301042, 6080564, 7758954, 18540299, 7778509, 7789006,
                          10588019, 7775113, 1333820, 7789095, 7789120, 63252, 87865, 131522, 2921882]}


def direction_test(sub, key, label, nperm=2000):
    """Geometric-mean ratio over pollutants and the random-list test (equal-sized lists of detected units)."""
    if not len(sub):
        return None
    cs = list(sub.cas)
    lall_ = {c: float(np.log10(by_cas[c].SMV).mean()) for c in cs}
    obs = np.array([np.mean([assign(x, c)[1] for x in key]) - lall_[c] for c in cs])
    null = np.array([[rng.choice(lpool[c], len(key), replace=False).mean() - lall_[c] for c in cs]
                     for _ in range(nperm)]).mean(axis=1)
    return dict(analysis=label, n_pollutants=len(cs), n_ratio_above_1=int((obs > 0).sum()),
                sign_test_p=stats.binomtest(int((obs > 0).sum()), len(obs), 0.5).pvalue,
                geometric_mean_ratio=10 ** obs.mean(), random_list_median=10 ** float(np.median(null)),
                random_list_p2_5=10 ** float(np.percentile(null, 2.5)),
                random_list_p97_5=10 ** float(np.percentile(null, 97.5)),
                random_list_p_one_sided=float(np.mean(null >= obs.mean())))


rob = []
for reg in REGIONS:
    A = res[(res.region == reg) & (res.evidence_grade == "A")]
    AB = res[(res.region == reg) & res.evidence_grade.isin(["A", "B"])]
    for label, sub in (("grade A (main)", A), ("grade A, one entry per substance", A[~A.cas.isin(drop_dup)]),
                       ("grade A, eight main pollutants removed", A[~A.cas.isin(MAIN8)]),
                       ("grade A and B", AB)):
        x = direction_test(sub, KEY[reg], label)
        if x:
            rob.append(dict(region=reg, **x))
    for tx in KEY[reg]:
        x = direction_test(A, [k for k in KEY[reg] if k != tx], f"grade A, without {tx}", nperm=500)
        if x:
            rob.append(dict(region=reg, **x))
for reg in ("Beijing", "Ningbo"):
    AB = res[(res.region == reg) & (res.evidence_grade.isin(["A", "B"]))]
    x = direction_test(AB, [k for k in KEY[reg] if k != "Channa sp."], "grade A and B, without Channa sp.", nperm=2000)
    if x:
        rob.append(dict(region=reg, **x))
rob = pd.DataFrame(rob)
rob.to_csv(f"{OUT}/direction_robustness.tsv", sep="\t", index=False)
print(rob.round(3).to_string(index=False))

# ------------------------------------------------------------------ 6. resident species withheld from calibration
# Taxa detected in a region that are not key taxa, do not share a genus with a key taxon and have direct or
# congeneric data: does their geometric mean deviate from the tested-fish mean in the same direction as the key taxa?
det = pd.read_csv("results/12_robustness/taxon_detection.tsv", sep="\t")
wh = []
for reg in REGIONS:
    kg = {units.loc[k, "genus"] for k in KEY[reg]}
    resident = [u for u in det[(det.region == reg) & ~det.key_taxon].taxon if u in units.index
                and units.loc[u, "genus"] not in kg]
    for cas in keep_cas:
        vals = [(u, assign(u, cas)) for u in resident]
        vals = [(u, a_) for u, a_ in vals if a_[0] in ("direct", "congeneric")]
        if not vals:
            continue
        lall_ = float(np.log10(by_cas[cas].SMV).mean())
        kr = res[(res.region == reg) & (res.cas == cas)].iloc[0]
        wh.append(dict(region=reg, cas=cas, key_ratio=kr.ratio, key_grade=kr.evidence_grade, n_withheld=len(vals),
                       withheld_ratio=10 ** (np.mean([a_[1] for _, a_ in vals]) - lall_),
                       withheld_taxa="; ".join(u for u, _ in vals)))
wh = pd.DataFrame(wh)
wh.to_csv(f"{OUT}/withheld_resident_check.tsv", sep="\t", index=False)
whs = []
for reg, g_ in wh.groupby("region"):
    same = (np.sign(np.log(g_.key_ratio)) == np.sign(np.log(g_.withheld_ratio)))
    above = int((g_.withheld_ratio > 1).sum())
    whs.append(dict(region=reg, n_pollutants=len(g_), withheld_above_1=above,
                    sign_test_p=stats.binomtest(above, len(g_), 0.5).pvalue,
                    withheld_gm_ratio=10 ** float(np.log10(g_.withheld_ratio).mean()),
                    key_gm_ratio=10 ** float(np.log10(g_.key_ratio).mean()),
                    same_direction_as_key=int(same.sum()),
                    spearman_r=stats.spearmanr(g_.key_ratio, g_.withheld_ratio)[0] if len(g_) > 3 else np.nan))
whs = pd.DataFrame(whs)
whs.to_csv(f"{OUT}/withheld_resident_summary.tsv", sep="\t", index=False)
print(whs.round(3).to_string(index=False))

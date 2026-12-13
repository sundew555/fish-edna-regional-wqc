#!/usr/bin/env python3
"""Validation of Equation (1) and uncertainty from toxicity surrogates (revision analyses).

A. Leave-one-species-out cross-validation of the surrogate hierarchy: every tested fish species is predicted from
   its congeners, family, order and from all other fish. Whether a surrogate carries information is judged by rank
   and direction (Spearman correlation of surrogate and measured deviations from the all-fish mean, share of
   species placed on the correct side of it); the log10 error per tier and pollutant is used to propagate
   surrogate error.
B. Evidence tier of every regional value and Monte Carlo propagation of the tier-specific errors (10,000 draws;
   taxa that share the same source species share the same error) -> 90 % uncertainty interval of each regional
   ratio and the probability that the direction of the adjustment is as reported; and a bootstrap interval
   (10,000 resamples of the key taxa and of the tested fish species, assigned values taken as given).
C. Leave-one-taxon-out influence of single key taxa.
D. Random lists: (1) equal-sized random sets of tested fish species (direct data); (2) equal-sized random sets
   of the screening units detected anywhere in the four regions, passed through the same hierarchy.
E. Equation (1) against direct SSD recalculation:
   E1 fish-only SSD (log-normal) of the key taxa vs all tested fish;
   E2 multi-taxon SSD in which the tested fish are replaced by the regional key taxa (recalculation procedure);
   E3 multi-taxon SSD in which every fish value is shifted by the regional ratio.
F. Resident species withheld from calibration: taxa detected in a region that are not key taxa, do not share a
   genus with a key taxon and have direct or congeneric data; their geometric mean is compared with the
   national fish mean (common reference) and with the key-taxa mean (Equation 1).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats, optimize
from wqc_common import FA, REGIONS, CHEMS, NATIONAL_REF, LEVELS, gm, load_smv, load_units, make_assign

os.chdir(FA)
OUT = "results/14_eq1_validation"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
rngb = np.random.default_rng(20261211)   # separate stream for the bootstrap intervals
NMC = 10000
NB = 100000    # bootstrap resamples
MODE = {"Cu": "acute", "Zn": "acute", "Cd": "chronic", "Pb": "chronic", "Cr(VI)": "acute",
        "Carbaryl": "acute", "PCP": "acute", "Chlorpyrifos": "chronic"}
smv, fsmv, tox_nat = load_smv()
units = load_units()
assign = make_assign(fsmv, tox_nat)
rep = pd.read_csv("results/05_representative/representative_taxa.tsv", sep="\t")
KEY = {r: list(rep.loc[rep.region == r, "taxon"]) for r in REGIONS}
rec = pd.read_csv("results/06_wqc/toxicity_records_clean.tsv", sep="\t")
direction = lambda x: "higher" if x > 1.05 else "lower" if x < 0.95 else "unchanged"

# ------------------------------------------------------------------ A. cross-validation of surrogate tiers
cv = []
for chem, s in fsmv.groupby("chem"):
    lv = np.log10(s.SMV.values)
    for i, row in enumerate(s.itertuples()):
        others = np.ones(len(s), bool)
        others[i] = False
        for tier, col in (("congeneric", "genus"), ("same-family", "family"), ("same-order", "order")):
            k = others & (s[col].values == getattr(row, col))
            if tier == "same-family":      # the hierarchy uses the family only when no congener is available
                k &= s["genus"].values != row.genus
            if tier == "same-order":
                k &= s["family"].values != row.family
            if k.any():
                cv.append(dict(chem=chem, mode=MODE[chem], species=row.species_name, tier=tier, n_sources=int(k.sum()),
                               log10_error=float(lv[k].mean() - lv[i])))
        cv.append(dict(chem=chem, mode=MODE[chem], species=row.species_name, tier="all-fish", n_sources=int(others.sum()),
                       log10_error=float(lv[others].mean() - lv[i])))
cv = pd.DataFrame(cv)
cv.to_csv(f"{OUT}/surrogate_cv_errors.tsv", sep="\t", index=False)


def cvsum(g):
    e = g.log10_error.values
    return pd.Series(dict(n_predictions=len(e), rmse_log10=float(np.sqrt(np.mean(e ** 2))),
                          median_fold_error=float(10 ** np.median(np.abs(e))),
                          within_5_fold=float(np.mean(np.abs(e) <= np.log10(5))),
                          within_10_fold=float(np.mean(np.abs(e) <= 1)), bias_log10=float(e.mean())))


cv_chem = cv.groupby(["chem", "tier"]).apply(cvsum, include_groups=False).reset_index()
cv_mode = cv.groupby(["mode", "tier"]).apply(cvsum, include_groups=False).reset_index()
cv_all = cv.groupby("tier").apply(cvsum, include_groups=False).reset_index().assign(mode="all")
cv_tab = pd.concat([cv_chem.assign(scope="pollutant"), cv_mode.assign(scope="endpoint type", chem=cv_mode["mode"]),
                    cv_all.assign(scope="all pollutants", chem="all")])
cv_tab["tier"] = pd.Categorical(cv_tab.tier, LEVELS[1:], ordered=True)
cv_tab = cv_tab.sort_values(["scope", "chem", "tier"])[["scope", "chem", "tier", "n_predictions", "rmse_log10",
                                                         "median_fold_error", "within_5_fold", "within_10_fold", "bias_log10"]]
cv_tab.to_csv(f"{OUT}/surrogate_cv_summary.tsv", sep="\t", index=False)

# information content of the surrogates: rank and direction, paired with the all-fish mean for the same species.
# Deviations from the all-fish (leave-one-out) mean: measured y = -error(all-fish); surrogate x = error(tier) - error(all-fish).
wide = cv.pivot_table(index=["chem", "species"], columns="tier", values="log10_error")
wide["hierarchy"] = wide[["congeneric", "same-family", "same-order"]].bfill(axis=1).iloc[:, 0]


def ranksum(d, t):
    x, y = d[t] - d["all-fish"], -d["all-fish"]
    rho, p = stats.spearmanr(x, y)
    hit = int(np.sum(np.sign(x) == np.sign(y)))
    return dict(n_species=len(d), spearman_rho=float(rho), spearman_P=float(p), direction_correct=hit / len(d),
                direction_binomial_P=float(stats.binomtest(hit, len(d), 0.5, alternative="greater").pvalue))


rk = []
for t in ["congeneric", "same-family", "same-order", "hierarchy"]:
    d = wide[[t, "all-fish"]].dropna()
    rk.append(dict(scope="all pollutants", chem="all", tier=t, **ranksum(d, t)))
    for chem, g in d.groupby(level=0):
        if len(g) >= 8:
            rk.append(dict(scope="pollutant", chem=chem, tier=t, **ranksum(g, t)))
pd.DataFrame(rk).to_csv(f"{OUT}/surrogate_rank_summary.tsv", sep="\t", index=False)

# within-species (between-test) variability -> uncertainty of a direct species mean value
ws = rec[rec.is_fish].assign(l=lambda d: np.log10(d.ugL)).groupby(["chem", "species_name"])["l"].agg(["std", "size"])
ws = ws[ws["size"] >= 3]
sd_within = float(np.sqrt((ws["std"] ** 2 * (ws["size"] - 1)).sum() / (ws["size"] - 1).sum()))
nrec = fsmv.set_index(["chem", "species_name"])["n_records"]


def sigma(chem, tier, sources):
    """SD (log10) of the error of one assigned value."""
    if tier == "direct":
        return sd_within / np.sqrt(max(int(nrec.get((chem, sources[0]), 1)), 1))
    for tab, key in ((cv_chem, ("chem", chem)), (cv_mode, ("mode", MODE[chem])), (cv_all, ("mode", "all"))):
        hit = tab[(tab[key[0]] == key[1]) & (tab.tier == tier)]
        if len(hit) and hit.n_predictions.iloc[0] >= 10:
            return float(hit.rmse_log10.iloc[0])
    return float(cv_all[cv_all.tier == tier].rmse_log10.iloc[0])


# ------------------------------------------------------------------ B. tiers, Monte Carlo, C. jackknife
ev, unc, jack = [], [], []
for r in REGIONS:
    for c in CHEMS:
        a = [assign(t, *units.loc[t], c) for t in KEY[r]]
        tiers = [x[0] for x in a]
        lv = np.log10([x[1] for x in a])
        srcs = [x[2] for x in a]
        sg = np.array([sigma(c, x[0], x[2]) for x in a])
        n = len(a)
        cnt = {l: tiers.count(l) for l in LEVELS}
        dc = (cnt["direct"] + cnt["congeneric"]) / n
        grade = "A" if dc >= 0.5 else "B" if dc > 0 else "C"
        modal = max(LEVELS, key=lambda l: (cnt[l], -LEVELS.index(l)))
        ratio = 10 ** lv.mean() / tox_nat[c]
        # Monte Carlo: one error draw per distinct source set (shared surrogates are perfectly correlated)
        uniq = {s: i for i, s in enumerate(dict.fromkeys(srcs))}
        idx = np.array([uniq[s] for s in srcs])
        usg = np.array([sg[np.where(idx == i)[0][0]] for i in range(len(uniq))])
        draws = rng.normal(0, 1, (NMC, len(uniq))) * usg
        sim = 10 ** (lv[None, :] + draws[:, idx]).mean(axis=1) / tox_nat[c]
        # bootstrap of the key taxa and of the tested fish species (assigned values taken as given)
        allv = np.log10(fsmv.loc[fsmv.chem == c, "SMV"].values)
        bsim = 10 ** (lv[rngb.integers(0, n, (NB, n))].mean(axis=1)
                      - allv[rngb.integers(0, len(allv), (NB, len(allv)))].mean(axis=1))
        blo, bhi = np.percentile(bsim, [5, 95])
        p_boot = float(np.mean(bsim <= 1)) if ratio > 1 else float(np.mean(bsim >= 1))
        d0 = direction(ratio)
        p_dir = float(np.mean(sim > 1)) if ratio > 1 else float(np.mean(sim < 1))
        lo, hi = np.percentile(sim, [5, 95])
        conf = "supported" if (lo > 1 or hi < 1) else "uncertain"
        ev.append(dict(region=r, chem=c, n_key_taxa=n, **{f"n_{l}": cnt[l] for l in LEVELS},
                       frac_direct_or_congeneric=dc, evidence_grade=grade, modal_tier=modal,
                       n_distinct_source_sets=len(uniq)))
        unc.append(dict(region=r, chem=c, ratio=ratio, direction=d0, regional_wqc=NATIONAL_REF[c] * ratio,
                        evidence_grade=grade, ratio_p5=lo, ratio_p95=hi, wqc_p5=NATIONAL_REF[c] * lo,
                        wqc_p95=NATIONAL_REF[c] * hi, fold_uncertainty_90=float(np.sqrt(hi / lo)),
                        prob_same_side_of_1=p_dir, direction_support=conf,
                        boot_p5=blo, boot_p95=bhi, wqc_boot_p5=NATIONAL_REF[c] * blo, wqc_boot_p95=NATIONAL_REF[c] * bhi,
                        fold_boot_90=float(np.sqrt(bhi / blo)), p_boot_one_sided=p_boot,
                        boot_excludes_1=bool(blo > 1 or bhi < 1)))
        jr = [10 ** np.delete(lv, i).mean() / tox_nat[c] for i in range(n)]
        j = int(np.argmax(np.abs(np.log(np.array(jr) / ratio))))
        jack.append(dict(region=r, chem=c, ratio=ratio, jackknife_min=min(jr), jackknife_max=max(jr),
                         most_influential_taxon=KEY[r][j], its_tier=tiers[j], ratio_without_it=jr[j],
                         max_fold_change=float(max(jr[j] / ratio, ratio / jr[j])),
                         direction_stable=all(direction(x) == d0 for x in jr)))
ev, unc, jack = pd.DataFrame(ev), pd.DataFrame(unc), pd.DataFrame(jack)
ev.to_csv(f"{OUT}/evidence_tiers_by_value.tsv", sep="\t", index=False)
# Benjamini-Hochberg correction of the 32 one-sided bootstrap P values (P of 0 set to 1/NB)
_p = np.maximum(unc.p_boot_one_sided.values, 1.0 / NB)
_o = np.argsort(_p)
_q = np.minimum.accumulate((_p[_o] * len(_p) / np.arange(1, len(_p) + 1))[::-1])[::-1]
unc["q_boot_BH"] = np.minimum(_q, 1)[np.argsort(_o)]
unc.to_csv(f"{OUT}/regional_ratio_uncertainty.tsv", sep="\t", index=False)
jack.to_csv(f"{OUT}/leave_one_taxon_out.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ D. random lists
pool_units = [t for t in pd.read_csv("results/12_robustness/site_replicate_detection.tsv", sep="\t", index_col=0).columns[2:]]
rnd = []
for r in REGIONS:
    n = len(KEY[r])
    for c in CHEMS:
        obs = float(unc[(unc.region == r) & (unc.chem == c)].ratio.iloc[0])
        lvf = np.log10(fsmv.loc[fsmv.chem == c, "SMV"].values)
        # with fewer than 2n tested fish species the random lists are not informative (Pb, chlorpyrifos)
        null1 = (np.array([10 ** rng.choice(lvf, n, replace=False).mean() for _ in range(NMC)]) / tox_nat[c]
                 if len(lvf) >= 2 * n else np.full(NMC, np.nan))
        lvu = np.log10([assign(t, *units.loc[t], c)[1] for t in pool_units])
        null2 = np.array([10 ** rng.choice(lvu, n, replace=False).mean() for _ in range(NMC)]) / tox_nat[c]
        row = dict(region=r, chem=c, n_key_taxa=n, observed_ratio=obs)
        for name, nu in (("tested_fish", null1), ("eDNA_pool", null2)):
            if np.isnan(nu).all():
                row.update({f"{name}_null_median": np.nan, f"{name}_null_p2_5": np.nan, f"{name}_null_p97_5": np.nan,
                            f"{name}_percentile": np.nan, f"{name}_two_sided_p": np.nan, f"{name}_outside_95": np.nan})
                continue
            lo, hi = np.percentile(nu, [2.5, 97.5])
            pct = float(np.mean(nu <= obs))
            row.update({f"{name}_null_median": float(np.median(nu)), f"{name}_null_p2_5": lo, f"{name}_null_p97_5": hi,
                        f"{name}_percentile": pct, f"{name}_two_sided_p": float(min(1.0, 2 * min(pct, 1 - pct))),
                        f"{name}_outside_95": bool(obs < lo or obs > hi)})
        rnd.append(row)
rnd = pd.DataFrame(rnd)
rnd.to_csv(f"{OUT}/random_list_null.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ E. Equation (1) vs SSD recalculation
ssd0 = pd.read_csv("results/06_wqc/national_ssd.tsv", sep="\t").set_index("chem")
DIST = {"log-normal": stats.norm, "log-logistic": stats.logistic}


def hc5_ls(x, model):
    d = DIST[model]
    z = np.sort(np.log10(x))
    y = (np.arange(1, len(z) + 1) - 0.5) / len(z)
    popt, _ = optimize.curve_fit(lambda zz, m, s: d.cdf(zz, m, abs(s)), z, y, p0=(z.mean(), z.std()), maxfev=20000)
    return float(10 ** d.ppf(0.05, popt[0], abs(popt[1])))


rows = []
for c in CHEMS:
    s = smv[smv.chem == c]
    model = ssd0.loc[c, "best_model"]
    fish, non = s.loc[s.is_fish, "SMV"].values, s.loc[~s.is_fish, "SMV"].values
    hc5_nat = hc5_ls(s.SMV.values, model)
    assert np.isclose(hc5_nat, ssd0.loc[c, "HC5"], rtol=1e-6)
    lf = np.log10(fish)
    hc5_fish_nat = 10 ** (lf.mean() - 1.645 * lf.std(ddof=1))
    frac_fish_tail = float(np.mean(s.sort_values("SMV").head(max(int(round(0.1 * len(s))), 1)).is_fish))
    for r in REGIONS:
        vals = np.array([assign(t, *units.loc[t], c)[1] for t in KEY[r]])
        ratio = gm(vals) / tox_nat[c]
        lk = np.log10(vals)
        e1 = 10 ** (lk.mean() - 1.645 * lk.std(ddof=1)) / hc5_fish_nat          # fish-only SSD
        e2 = hc5_ls(np.concatenate([non, vals]), model) / hc5_nat                # fish replaced by key taxa
        e3 = hc5_ls(np.concatenate([non, fish * ratio]), model) / hc5_nat        # all fish shifted by the ratio
        rows.append(dict(chem=c, region=r, n_species_national=len(s), n_fish_national=len(fish),
                         fish_share_of_most_sensitive_decile=frac_fish_tail, ssd_model=model,
                         eq1_ratio=ratio, fish_only_ssd_hc5_ratio=e1, recalculated_ssd_hc5_ratio=e2,
                         fish_shifted_ssd_hc5_ratio=e3,
                         eq1_over_fish_only=ratio / e1, eq1_over_recalculated=ratio / e2,
                         same_side_fish_only=(ratio > 1) == (e1 > 1), same_side_recalculated=(ratio > 1) == (e2 > 1),
                         same_side_fish_shifted=(ratio > 1) == (e3 > 1)))
e = pd.DataFrame(rows)
e.to_csv(f"{OUT}/eq1_vs_ssd_recalculation.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ F. resident species withheld from calibration
T = pd.read_csv("results/03_community/taxon_matrix.tsv", sep="\t", index_col=0)
meta = pd.read_csv("results/03_community/sample_meta.tsv", sep="\t", index_col=0)
wh = []
for r in REGIONS:
    sub = T.loc[meta.index[meta.region == r]]
    key_genera = {units.loc[t, "genus"] for t in KEY[r]}
    resident = [t for t in pool_units if (sub[t] > 0).any() and t not in KEY[r] and units.loc[t, "genus"] not in key_genera]
    for c in CHEMS:
        vals, seen, names = [], set(), []
        for t in resident:
            lvl, v, src = assign(t, *units.loc[t], c)
            if lvl in ("direct", "congeneric") and src not in seen:
                seen.add(src)
                vals.append(v)
                names.append(f"{t} ({lvl})")
        if len(vals) < 3:
            continue
        obs = gm(vals)
        key_gm = gm([assign(t, *units.loc[t], c)[1] for t in KEY[r]])
        wh.append(dict(region=r, chem=c, n_withheld_values=len(vals), withheld_gm_ugL=obs, national_fish_gm_ugL=tox_nat[c],
                       key_taxa_gm_ugL=key_gm, fold_error_national=float(10 ** abs(np.log10(tox_nat[c] / obs))),
                       fold_error_key_taxa=float(10 ** abs(np.log10(key_gm / obs))),
                       key_taxa_closer=abs(np.log10(key_gm / obs)) < abs(np.log10(tox_nat[c] / obs)),
                       same_side_of_national=(key_gm > tox_nat[c]) == (obs > tox_nat[c]),
                       withheld_taxa="; ".join(names)))
wh = pd.DataFrame(wh)
wh.to_csv(f"{OUT}/withheld_resident_validation.tsv", sep="\t", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
print("within-species SD (log10):", round(sd_within, 3))
print(cv_tab.round(3).to_string(index=False))
print(ev.to_string(index=False))
print(unc.round(3).to_string(index=False))
print(jack.round(3).to_string(index=False))
print(rnd.round(3).to_string(index=False))
print(e.round(3).to_string(index=False))
print(wh.round(3).to_string(index=False))

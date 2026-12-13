#!/usr/bin/env python3
"""Robustness of the regional key fish taxa (revision analyses).

1. Threshold grid: persistence P = 0.3-1.0 x dominance cut-off (none, 0.5, 1, 2, 5, 10 % of regional fish reads).
2. Site-level bootstrap (1000 resamples of sites within region, replicates kept with their site).
3. Leave-one-site-out.
4. Matched effort: one random replicate per site; four random sites per region (the Beijing design).
5. Detection frequency alone (P >= 0.5 without any read or network criterion) and all detected units.
6. Inventory completeness: incidence-based sample coverage and Chao2 per region; replicate-level detection.
7. Unselected taxa that carry direct or congeneric toxicity evidence more sensitive than the list mean.

LEfSe enrichment calls are taken from the full-data run (05_key_taxa.py) and held fixed in the resampling;
persistence, dominance and network centrality are recomputed for every resample.
Each list is translated into regional/national toxicity ratios with the hierarchy of 06_toxicity_wqc.py.
"""
import os
import itertools
import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from wqc_common import FA, REGIONS, CHEMS, gm, load_smv, load_units, make_assign

os.chdir(FA)
IN, OUT = "results/03_community", "results/12_robustness"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
B = 1000
DEG_CUT, BTW_CUT = 0.2, 0.05
from wqc_common import NON_RESIDENT   # already removed in 03_community_tables.py

meta = pd.read_csv(f"{IN}/sample_meta.tsv", sep="\t", index_col=0)
T = pd.read_csv(f"{IN}/taxon_matrix.tsv", sep="\t", index_col=0)
units = load_units()
T = T[[t for t in T.columns if units.loc[t, "level"] in ("species", "genus") and t not in NON_RESIDENT]]
lef = pd.read_csv("results/05_representative/lefse_enriched.tsv", sep="\t")
ENR = {r: set(lef.loc[(lef.region == r) & (lef.LDA > 4), "taxon"]) for r in REGIONS}
smv, fsmv, tox_nat = load_smv()
assign = make_assign(fsmv, tox_nat)


def ratios(taxa):
    """regional/national toxicity ratio for each pollutant (NaN for an empty list)."""
    out = {}
    for c in CHEMS:
        if not taxa:
            out[c] = np.nan
            continue
        v = [assign(t, *units.loc[t], c)[1] for t in taxa]
        out[c] = gm(v) / tox_nat[c]
    return out


def central(sub):
    sub = sub.loc[:, (sub > 0).sum() >= 3]
    if sub.shape[1] < 2 or sub.shape[0] < 4:
        return set()
    with np.errstate(invalid="ignore"):
        rho, p = stats.spearmanr(sub.values)
    if sub.shape[1] == 2:
        p = np.array([[0.0, p], [p, 0.0]])
    p = np.atleast_2d(p)
    G = nx.Graph()
    cols = list(sub.columns)
    G.add_nodes_from(cols)
    for i, j in itertools.combinations(range(len(cols)), 2):
        if p[i, j] < 0.05:
            G.add_edge(cols[i], cols[j])
    deg, btw = nx.degree_centrality(G), nx.betweenness_centrality(G, normalized=True)
    return {n for n in G.nodes if deg[n] > DEG_CUT and btw[n] > BTW_CUT}


def screen(samples, sites, region, pthr=0.5, dom=0.01, use_lefse=True, use_net=True):
    """samples: list of sample ids (may repeat); sites: site label of each sample (resampled sites get new labels)."""
    sub = T.loc[samples]
    sites = np.asarray(sites)
    pa = (sub.values > 0)
    usite = pd.unique(sites)
    occ = np.vstack([pa[sites == s].any(axis=0) for s in usite]).mean(axis=0)
    persistent = set(sub.columns[occ >= pthr - 1e-9])
    N = sub.div(sub.sum(axis=1), axis=0)
    crit = set()
    if dom is not None:
        crit |= set(sub.columns[N.mean(axis=0).values >= dom])
    if use_lefse:
        crit |= ENR[region]
    if use_net:
        crit |= central(sub.reset_index(drop=True))
    return sorted(persistent & crit), dict(zip(sub.columns, occ))


reg_samples = {r: list(meta.index[meta.region == r]) for r in REGIONS}
reg_sites = {r: list(meta.loc[reg_samples[r], "site"]) for r in REGIONS}
primary = {r: screen(reg_samples[r], reg_sites[r], r)[0] for r in REGIONS}
rep = pd.read_csv("results/05_representative/representative_taxa.tsv", sep="\t")
for r in REGIONS:  # must reproduce the published primary lists
    assert primary[r] == sorted(rep.loc[rep.region == r, "taxon"]), (r, primary[r])
prim_ratio = {r: ratios(primary[r]) for r in REGIONS}
jac = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b)) if (set(a) | set(b)) else 1.0
direction = lambda x: "none" if np.isnan(x) else ("higher" if x > 1.05 else "lower" if x < 0.95 else "unchanged")

# ---------------------------------------------------------------- 1. threshold grid
grid = []
for p, d in itertools.product([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [None, 0.005, 0.01, 0.02, 0.05, 0.10]):
    for r in REGIONS:
        sel = screen(reg_samples[r], reg_sites[r], r, p, d)[0]
        rt = ratios(sel)
        grid.append(dict(region=r, persistence=p, dominance_cut="none" if d is None else d, n_key_taxa=len(sel),
                         jaccard_with_primary=jac(sel, primary[r]), taxa="; ".join(sel),
                         **{f"ratio_{c}": rt[c] for c in CHEMS},
                         **{f"same_direction_{c}": direction(rt[c]) == direction(prim_ratio[r][c]) for c in CHEMS}))
grid = pd.DataFrame(grid)
grid.to_csv(f"{OUT}/threshold_grid.tsv", sep="\t", index=False)
gs = []
for r in REGIONS:
    g = grid[(grid.region == r) & (grid.n_key_taxa > 0)]
    for c in CHEMS:
        gs.append(dict(region=r, chem=c, primary_ratio=prim_ratio[r][c], primary_direction=direction(prim_ratio[r][c]),
                       n_settings_with_taxa=len(g), n_settings=48,
                       ratio_min=g[f"ratio_{c}"].min(), ratio_median=g[f"ratio_{c}"].median(),
                       ratio_max=g[f"ratio_{c}"].max(), frac_same_direction=g[f"same_direction_{c}"].mean()))
gs = pd.DataFrame(gs)
gs.to_csv(f"{OUT}/threshold_grid_summary.tsv", sep="\t", index=False)


# ---------------------------------------------------------------- 2-4. resampling
def resample(kind, r):
    by_site = {}
    for s, st in zip(reg_samples[r], reg_sites[r]):
        by_site.setdefault(st, []).append(s)
    names = list(by_site)
    if kind == "bootstrap_sites":
        pick = rng.choice(len(names), len(names), replace=True)
        samples = [s for k, i in enumerate(pick) for s in by_site[names[i]]]
        sites = [f"b{k}" for k, i in enumerate(pick) for _ in by_site[names[i]]]
    elif kind == "one_replicate_per_site":
        samples = [rng.choice(by_site[n]) for n in names]
        sites = names
    elif kind == "four_sites":
        pick = rng.choice(len(names), 4, replace=False)
        samples = [s for i in pick for s in by_site[names[i]]]
        sites = [names[i] for i in pick for _ in by_site[names[i]]]
    return samples, sites


freq_rows, ratio_rows = [], []
for kind in ["bootstrap_sites", "one_replicate_per_site", "four_sites"]:
    for r in REGIONS:
        cnt = dict.fromkeys(T.columns, 0)
        sizes, jacs, R = [], [], {c: [] for c in CHEMS}
        for _ in range(B):
            sel = screen(*resample(kind, r), r)[0]
            sizes.append(len(sel))
            jacs.append(jac(sel, primary[r]))
            for t in sel:
                cnt[t] += 1
            rt = ratios(sel)
            for c in CHEMS:
                R[c].append(rt[c])
        for t, n in cnt.items():
            if n or t in primary[r]:
                freq_rows.append(dict(analysis=kind, region=r, taxon=t, in_primary_list=t in primary[r],
                                      selection_frequency=n / B))
        for c in CHEMS:
            v = np.array(R[c], float)
            ok = v[~np.isnan(v)]
            d0 = direction(prim_ratio[r][c])
            ratio_rows.append(dict(analysis=kind, region=r, chem=c, primary_ratio=prim_ratio[r][c],
                                   primary_direction=d0, n_resamples=B, frac_empty_list=float(np.isnan(v).mean()),
                                   median_list_size=float(np.median(sizes)), median_jaccard=float(np.median(jacs)),
                                   ratio_p2_5=np.percentile(ok, 2.5), ratio_median=np.median(ok),
                                   ratio_p97_5=np.percentile(ok, 97.5),
                                   frac_same_direction=float(np.mean([direction(x) == d0 for x in ok]))))
pd.DataFrame(freq_rows).sort_values(["analysis", "region", "selection_frequency"], ascending=[True, True, False]) \
    .to_csv(f"{OUT}/resampling_selection_frequency.tsv", sep="\t", index=False)
res = pd.DataFrame(ratio_rows)
res.to_csv(f"{OUT}/resampling_ratio_summary.tsv", sep="\t", index=False)

loso = []
for r in REGIONS:
    for drop in dict.fromkeys(reg_sites[r]):
        keep = [(s, st) for s, st in zip(reg_samples[r], reg_sites[r]) if st != drop]
        sel = screen([k[0] for k in keep], [k[1] for k in keep], r)[0]
        rt = ratios(sel)
        loso.append(dict(region=r, site_removed=drop, n_key_taxa=len(sel), jaccard_with_primary=jac(sel, primary[r]),
                         lost="; ".join(sorted(set(primary[r]) - set(sel))),
                         gained="; ".join(sorted(set(sel) - set(primary[r]))),
                         **{f"ratio_{c}": rt[c] for c in CHEMS},
                         **{f"same_direction_{c}": direction(rt[c]) == direction(prim_ratio[r][c]) for c in CHEMS}))
loso = pd.DataFrame(loso)
loso.to_csv(f"{OUT}/leave_one_site_out.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 5. what the read and network metrics add
alt = []
for r in REGIONS:
    lists = {
        "primary": primary[r],
        "persistence_only_P0.5": screen(reg_samples[r], reg_sites[r], r, 0.5, 0.0, False, False)[0],
        "persistence_only_P0.8": screen(reg_samples[r], reg_sites[r], r, 0.8, 0.0, False, False)[0],
        "persistence+dominance": screen(reg_samples[r], reg_sites[r], r, 0.5, 0.01, False, False)[0],
        "persistence+LEfSe": screen(reg_samples[r], reg_sites[r], r, 0.5, None, True, False)[0],
        "persistence+network": screen(reg_samples[r], reg_sites[r], r, 0.5, None, False, True)[0],
        "all_detected_units": sorted(t for t, o in screen(reg_samples[r], reg_sites[r], r)[1].items() if o > 0),
    }
    for name, sel in lists.items():
        rt = ratios(sel)
        alt.append(dict(region=r, list=name, n_taxa=len(sel), jaccard_with_primary=jac(sel, primary[r]),
                        taxa="; ".join(sel), **{f"ratio_{c}": rt[c] for c in CHEMS},
                        **{f"same_direction_{c}": direction(rt[c]) == direction(prim_ratio[r][c]) for c in CHEMS}))
alt = pd.DataFrame(alt)
alt.to_csv(f"{OUT}/alternative_lists.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 6. completeness and detection
cov, det = [], []
for r in REGIONS:
    sub = T.loc[reg_samples[r]]
    sites = np.asarray(reg_sites[r])
    usite = pd.unique(sites)
    inc = np.vstack([(sub.values[sites == s] > 0).any(axis=0) for s in usite])  # sites x taxa
    y = inc.sum(axis=0)
    y = y[y > 0]
    t, sobs, q1, q2, U = len(usite), len(y), int((y == 1).sum()), int((y == 2).sum()), int(y.sum())
    chao2 = sobs + (t - 1) / t * (q1 * (q1 - 1) / (2 * (q2 + 1)))
    a = ((t - 1) * q1 / ((t - 1) * q1 + 2 * q2)) if (q1 + q2) else 0.0
    coverage = 1 - q1 / U * a                                           # Chao & Jost (2012), incidence data
    yr = (sub.values > 0).sum(axis=0)
    yr = yr[yr > 0]
    n = len(sub)
    r1, r2 = int((yr == 1).sum()), int((yr == 2).sum())
    cov_rep = 1 - r1 / yr.sum() * (((n - 1) * r1 / ((n - 1) * r1 + 2 * r2)) if (r1 + r2) else 0.0)
    cov.append(dict(region=r, valid_sites=t, valid_replicates=n, observed_units=sobs, uniques_Q1=q1, duplicates_Q2=q2,
                    Chao2=chao2, observed_over_Chao2=sobs / chao2, sample_coverage_sites=coverage,
                    sample_coverage_replicates=cov_rep))
    for j, tx in enumerate(sub.columns):
        if inc[:, j].sum() == 0:
            continue
        pos_sites = usite[inc[:, j]]
        k = np.isin(sites, pos_sites)
        nrep, npos = int(k.sum()), int((sub.values[k, j] > 0).sum())
        nper = np.array([(sites == s).sum() for s in pos_sites])
        # replicate-level detection conditional on site-level detection; (p - (1 - (1 - p)^k)) corrected moment estimate
        p_naive = npos / nrep
        det.append(dict(region=r, taxon=tx, key_taxon=tx in primary[r], sites_detected=int(inc[:, j].sum()),
                        site_occupancy=inc[:, j].mean(), replicates_at_positive_sites=nrep,
                        replicates_positive=npos, replicate_detection_naive=p_naive,
                        mean_read_share=float(sub.div(sub.sum(axis=1), axis=0)[tx].mean())))
cov = pd.DataFrame(cov)
cov.to_csv(f"{OUT}/inventory_completeness.tsv", sep="\t", index=False)
det = pd.DataFrame(det)


def p_zero_truncated(npos, nrep, k=3):
    """ML estimate of per-replicate detection p given that sites with zero detections are unobserved."""
    from scipy.optimize import brentq
    m = npos / (nrep / k)                          # mean positives per positive site
    if m <= 1.0001:
        return np.nan
    if m >= k - 1e-9:
        return 1.0
    return brentq(lambda p: k * p / (1 - (1 - p) ** k) - m, 1e-6, 1 - 1e-9)


det["replicate_detection_truncation_corrected"] = [p_zero_truncated(a, b) for a, b in
                                                   zip(det.replicates_positive, det.replicates_at_positive_sites)]
det["prob_missed_at_occupied_site_3_replicates"] = (1 - det.replicate_detection_truncation_corrected) ** 3
det.sort_values(["region", "site_occupancy"], ascending=[True, False]).to_csv(
    f"{OUT}/taxon_detection.tsv", sep="\t", index=False)

# site x taxon detection (number of positive replicates / valid replicates) for all screening units
sd = (T > 0).groupby(meta["site"]).sum().astype(int)
nv = meta.groupby("site").size()
sd.insert(0, "valid_replicates", nv.reindex(sd.index))
sd.insert(0, "region", meta.drop_duplicates("site").set_index("site")["region"].reindex(sd.index))
sd = sd.loc[:, [True, True] + list((sd.iloc[:, 2:] > 0).any())]
sd.to_csv(f"{OUT}/site_replicate_detection.tsv", sep="\t")

# ---------------------------------------------------------------- 7. unselected taxa with sensitive evidence
om = []
for r in REGIONS:
    sub = T.loc[reg_samples[r]]
    present = [t for t in sub.columns if (sub[t] > 0).any() and t not in primary[r]]
    occ = screen(reg_samples[r], reg_sites[r], r)[1]
    for c in CHEMS:
        list_gm = gm([assign(t, *units.loc[t], c)[1] for t in primary[r]])
        for t in present:
            lvl, val, src = assign(t, *units.loc[t], c)
            if lvl in ("direct", "congeneric") and val < list_gm:
                om.append(dict(region=r, chem=c, taxon=t, site_occupancy=occ[t], evidence=lvl, value_ugL=val,
                               key_taxa_gm_ugL=list_gm, fold_more_sensitive=list_gm / val,
                               ratio_if_added=gm([assign(x, *units.loc[x], c)[1] for x in primary[r]] + [val]) / tox_nat[c],
                               primary_ratio=prim_ratio[r][c]))
om = pd.DataFrame(om).sort_values(["region", "chem", "fold_more_sensitive"], ascending=[True, True, False])
om.to_csv(f"{OUT}/unselected_sensitive_taxa.tsv", sep="\t", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40)
print(grid.pivot_table(index=["persistence"], columns=["region", "dominance_cut"], values="n_key_taxa").astype(int))
print(gs.round(3).to_string(index=False))
print(res.drop(columns=["n_resamples"]).round(3).to_string(index=False))
print(loso.iloc[:, :6].to_string(index=False))
print(alt[["region", "list", "n_taxa", "jaccard_with_primary"] + [f"ratio_{c}" for c in CHEMS]].round(2).to_string(index=False))
print(cov.round(3).to_string(index=False))
print(det[det.key_taxon].round(3).to_string(index=False))
print(om.round(3).to_string(index=False))

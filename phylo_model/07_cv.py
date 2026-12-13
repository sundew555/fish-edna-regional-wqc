#!/usr/bin/env python3
"""Cross-validation of interspecies toxicity inference: phylogenetic GP (tree / DNA MiFish / DNA 4-gene / taxonomy /
no relatedness) against the manuscript's taxonomic substitution hierarchy, the all-fish mean and the nearest
phylogenetic neighbour. Held-out units: species, genus, family (all their cells removed at once).
GP hyperparameters fitted once on all data; held-out predictions are exact GP conditionals (block LOO).
Outputs: out/cv/cv_predictions.tsv, cv_metrics.tsv, hyperparameters.tsv"""
import os, sys, time, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from phylo_gp import PhyloGP
torch_threads = int(os.environ.get("THREADS", 24))
import torch; torch.set_num_threads(torch_threads)
CV = os.path.join(OUT, "cv"); os.makedirs(CV, exist_ok=True)
cells = load_cells()
tax = taxonomy()
Dt, Dm, Dc = read_dist("tree"), read_dist("MiFish"), read_dist("concat")
common = sorted(set(cells.species_name) & set(Dt.index) & set(Dm.index) & set(Dc.index) & set(tax.index))
cells = cells[cells.species_name.isin(common)]
nsp = cells.groupby("chem").species_name.nunique(); cells = cells[cells.chem.isin(nsp[nsp >= 2].index)].reset_index(drop=True)
cells = cells.merge(tax, left_on="species_name", right_index=True, how="left")
print(f"cells {len(cells)}, species {cells.species_name.nunique()}, chemicals {cells.chem.nunique()}, "
      f"species dropped for missing DNA {len(set(load_cells().species_name) - set(common))}")
cidx = {c: i for i, c in enumerate(sorted(cells.chem.unique()))}
mcls = {m: i for i, m in enumerate(sorted(cells.moa.dropna().unique()))}
C = cells.chem.map(cidx).values; M = cells.moa.map(mcls).fillna(-1).astype(int).values
Y = cells.l.values; NR = cells.n_ref.fillna(1).clip(lower=1).values; S = cells.species_name.values

# ------------------------------------------------------------------ held-out groups and evaluable cells
schemes = {"species": cells.species_name, "genus": cells.genus, "family": cells.family}
groups, evaluable = {}, {}
for sch, key in schemes.items():
    groups[sch] = [np.where(key.values == k)[0] for k in key.unique()]
    other = cells.groupby("chem")[key.name].agg(set)
    evaluable[sch] = np.array([len(other[c] - {k}) >= 1 for c, k in zip(cells.chem, key)])

# ------------------------------------------------------------------ baselines
def hierarchy(sch):
    lvls = {"species": ["genus", "family", "order"], "genus": ["family", "order"], "family": ["order"]}[sch]
    key = schemes[sch].values
    out = np.full(len(cells), np.nan); lev = np.empty(len(cells), object)
    by = {c: g for c, g in cells.groupby("chem")}
    for i, r in cells.iterrows():
        g = by[r.chem]; g = g[schemes[sch][g.index].values != key[i]]
        for L in lvls + ["all"]:
            h = g if L == "all" else g[g[L] == r[L]]
            if len(h):
                out[i] = h.l.mean(); lev[i] = L; break
    return out, lev

def allfish(sch):
    key = schemes[sch].values; out = np.full(len(cells), np.nan)
    for c, g in cells.groupby("chem"):
        for i in g.index:
            h = g[schemes[sch][g.index].values != key[i]]
            if len(h): out[i] = h.l.mean()
    return out

def nearest(sch, D):
    key = schemes[sch].values; out = np.full(len(cells), np.nan)
    for c, g in cells.groupby("chem"):
        for i in g.index:
            h = g[schemes[sch][g.index].values != key[i]]
            if len(h):
                d = D.loc[S[i], h.species_name].values
                out[i] = h.l.values[d <= d.min() + 1e-9].mean()
    return out

preds = {}
t0 = time.time()
for sch in schemes:
    preds[("hierarchy", sch)], lev = hierarchy(sch)
    preds[("hierarchy", sch, "level")] = lev
    preds[("all-fish mean", sch)] = allfish(sch)
    preds[("nearest (tree)", sch)] = nearest(sch, Dt)
print(f"baselines {time.time() - t0:.0f}s")

# ------------------------------------------------------------------ GP models
hyp = []
MODELS = {"GP tree": (Dt, True), "GP DNA MiFish": (Dm, True), "GP DNA 4-gene": (Dc, True),
          "GP taxonomy": (tax_dist(common, tax), True), "GP no relatedness": (Dt, False)}
for name, (D, use) in MODELS.items():
    t0 = time.time()
    D = D.loc[common, common]
    gp = PhyloGP(D.values, common, use_phylo=use)
    gp.set_data(S, C, M, Y, NR)
    fixed = () if use else ("log_lg", "log_lv")
    gp.fit(fixed=fixed)
    h = gp.hyper(); h["model"] = name; hyp.append(h)
    for sch in schemes:
        mu, sd = gp.block_loo(groups[sch])
        preds[(name, sch)] = mu; preds[(name, sch, "sd")] = sd
    print(f"{name}: {time.time() - t0:.0f}s", {k: round(v, 3) for k, v in h.items() if k != "model"})
pd.DataFrame(hyp).to_csv(f"{CV}/hyperparameters.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ metrics
rows = []; P = cells[["chem", "chemical_name", "species_name", "genus", "family", "order", "l", "n_ref"]].copy()
names = ["hierarchy", "all-fish mean", "nearest (tree)"] + list(MODELS)
z90 = stats.norm.ppf(0.95)
for sch in schemes:
    ev = evaluable[sch]
    ref_err = None
    for nm in names:
        p = preds[(nm, sch)]; e = p[ev] - Y[ev]
        P[f"{sch}|{nm}"] = p
        r = dict(scheme=sch, model=nm, n=int(ev.sum()), RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                 within_3x=np.mean(np.abs(e) <= np.log10(3)), within_10x=np.mean(np.abs(e) <= 1),
                 bias=np.mean(e), spearman=stats.spearmanr(p[ev], Y[ev])[0])
        if (nm, sch, "sd") in preds:
            sd = preds[(nm, sch, "sd")][ev]; r["cover90"] = np.mean(np.abs(e) <= z90 * sd); r["median_PI90_fold"] = float(np.median(10 ** (2 * z90 * sd)))
            P[f"{sch}|{nm}|sd"] = preds[(nm, sch, "sd")]
        # paired test vs hierarchy, clustered by held-out unit (mean squared error per unit)
        if nm != "hierarchy":
            k = schemes[sch].values[ev]
            d = pd.DataFrame(dict(k=k, a=e ** 2, b=(preds[("hierarchy", sch)][ev] - Y[ev]) ** 2)).groupby("k").mean()
            r["P_vs_hierarchy"] = stats.wilcoxon(d.a, d.b).pvalue
            r["units_better"] = float(np.mean(d.a < d.b))
        rows.append(r)
P["evaluable_species"], P["evaluable_genus"], P["evaluable_family"] = evaluable["species"], evaluable["genus"], evaluable["family"]
for sch in schemes: P[f"{sch}|hierarchy_level"] = preds[("hierarchy", sch, "level")]
P.to_csv(f"{CV}/cv_predictions.tsv", sep="\t", index=False)
m = pd.DataFrame(rows); m.to_csv(f"{CV}/cv_metrics.tsv", sep="\t", index=False)
pd.set_option("display.width", 220)
print(m.round(3).to_string(index=False))

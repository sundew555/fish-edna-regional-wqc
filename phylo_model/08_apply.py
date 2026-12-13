#!/usr/bin/env python3
"""Fit the phylogenetic GP on all data and (1) test it on the 23 literature LC50 values for Chinese species
(Table S9a of the manuscript; independent of ECOTOX), (2) predict the eight pollutants for every key taxon and
(3) recompute the Equation (1) ratio GM(key taxa) / GM(all tested fish) with its posterior 90 % interval.
Predictive sd are multiplied by the calibration factor from 07_cv.py (genus-level held out) so that nominal
90 % intervals cover 90 % of held-out cells.
Outputs: out/apply/*.tsv"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from phylo_gp import PhyloGP
import torch; torch.set_num_threads(int(os.environ.get("THREADS", 24)))
AP = os.path.join(OUT, "apply"); os.makedirs(AP, exist_ok=True)
Z = stats.norm.ppf(0.95)
POLL = ["Cu", "Zn", "Cd", "Pb", "Cr(VI)", "Carbaryl", "PCP", "Chlorpyrifos"]
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
cells0 = load_cells(); tax = taxonomy()
key = pd.read_csv(f"{OUT}/key_taxa.tsv", sep="\t")
rep = pd.read_csv(os.path.join(FA, "results", "05_representative", "representative_taxa.tsv"), sep="\t")
smv = pd.read_csv(os.path.join(FA, "results", "06_wqc", "species_mean_values.tsv"), sep="\t"); smv = smv[smv.is_fish]
lit = pd.read_csv(os.path.join(FA, "data", "literature_toxicity", "verified_values.tsv"), sep="\t")
ms = pd.read_csv(os.path.join(FA, "results", "06_wqc", "regional_wqc_all.tsv"), sep="\t")
ms = ms[(ms.scenario == "primary") & (ms.analysis == "primary")].set_index(["region", "chem"]).ratio
asg = pd.read_csv(os.path.join(FA, "results", "06_wqc", "taxon_toxicity_assignment.tsv"), sep="\t")
asg = asg[asg.scenario == "primary"].drop_duplicates(["taxon", "chem"]).set_index(["taxon", "chem"])
cvp = pd.read_csv(f"{OUT}/cv/cv_predictions.tsv", sep="\t")

DISTS = {"GP tree": read_dist("tree"), "GP DNA 4-gene": read_dist("concat"), "GP DNA MiFish": read_dist("MiFish")}


def calib(model):
    """factor k so that |error| <= Z * k * sd for 90 % of genus-held-out cells"""
    ev = cvp.evaluable_genus
    e = (cvp[f"genus|{model}"] - cvp.l)[ev].abs(); sd = cvp[f"genus|{model}|sd"][ev]
    return float(np.quantile(e / sd, 0.90) / Z)


def fit(D, drop_species=()):
    labels = list(D.index)
    c = cells0[cells0.species_name.isin(labels) & ~cells0.species_name.isin(drop_species)]
    n = c.groupby("chem").species_name.nunique(); c = c[c.chem.isin(n[n >= 2].index)].reset_index(drop=True)
    cidx = {x: i for i, x in enumerate(sorted(c.chem.unique()))}
    midx = {x: i for i, x in enumerate(sorted(c.moa.dropna().unique()))}
    gp = PhyloGP(D.values, labels)
    gp.set_data(c.species_name.values, c.chem.map(cidx).values, c.moa.map(midx).fillna(-1).astype(int).values,
                c.l.values, c.n_ref.fillna(1).clip(lower=1).values)
    return gp, cidx, midx, c


def labels_for(model, taxon, D):
    k = key.set_index("taxon").loc[taxon]
    if model == "GP tree":
        return [f"{k.genus} GENUS"] if k.rep == "GENUS" else k.rep.split(";")
    if k.level == "species" and taxon in D.index:
        return [taxon]
    return ["ASV__" + taxon.rstrip(".")]


def chem_pts(cidx, midx, chem, n):
    m = POLL_MOA[chem]
    return [cidx[chem]] * n, [midx.get(m, -1)] * n


hyp, ext, kp, rat = [], [], [], []
for model, D in DISTS.items():
    k_cal = calib(model)
    gp, cidx, midx, c = fit(D); gp.fit()
    h = gp.hyper(); h.update(model=model, calibration=k_cal, n_cells=len(c), n_species=c.species_name.nunique()); hyp.append(h)
    print(model, {k: round(v, 3) for k, v in h.items() if k != "model"})
    # ---------------- (1) literature values: all data, and with the species' own ECOTOX data removed
    for _, r in lit.iterrows():
        if r.species_name not in D.index:
            continue
        cc, mm = chem_pts(cidx, midx, r.chem, 1)
        mu, sd = gp.predict([r.species_name], cc, mm)
        own = ((c.species_name == r.species_name)).any()
        if own:
            g2 = PhyloGP(D.values, list(D.index)); g2.p = gp.p
            cc2 = c[c.species_name != r.species_name]
            g2.set_data(cc2.species_name.values, cc2.chem.map(cidx).values, cc2.moa.map(midx).fillna(-1).astype(int).values,
                        cc2.l.values, cc2.n_ref.fillna(1).clip(lower=1).values); g2._prep()
            mu2, sd2 = g2.predict([r.species_name], cc, mm)
        else:
            mu2, sd2 = mu, sd
        ext.append(dict(model=model, chem=r.chem, species=r.species_name, obs=np.log10(r.ugL), pred=mu[0], sd=sd[0] * k_cal,
                        pred_heldout=mu2[0], sd_heldout=sd2[0] * k_cal, species_has_ecotox=own, reference=r.reference))
    # ---------------- (2) key-taxon predictions and (3) Equation (1) ratios
    for chem in POLL:
        taxa = list(key.taxon); labs, owner = [], []
        for t in taxa:
            for l in labels_for(model, t, D):
                labs.append(l); owner.append(t)
        cc, mm = chem_pts(cidx, midx, chem, len(labs))
        mu, cov = gp.predict(labs, cc, mm, full_cov=True)
        W = np.array([[1 / owner.count(t) if o == t else 0 for o in owner] for t in taxa])   # taxon = mean of its labels
        tm, tc = W @ mu, W @ cov @ W.T
        for t, m_, v in zip(taxa, tm, np.diag(tc)):
            a = asg.loc[(t, chem)] if (t, chem) in asg.index else None
            kp.append(dict(model=model, taxon=t, chem=chem, pred_ugL=10 ** m_, lo90=10 ** (m_ - Z * k_cal * np.sqrt(v)),
                           hi90=10 ** (m_ + Z * k_cal * np.sqrt(v)), log_sd=np.sqrt(v) * k_cal,
                           manuscript_ugL=None if a is None else a.value, manuscript_evidence=None if a is None else a.evidence,
                           labels=";".join(l for l, o in zip(labs, owner) if o == t)))
        nat = np.log10(smv[smv.chem == chem].SMV).mean()
        for reg in REGIONS:
            rt = list(rep[rep.region == reg].taxon); idx = [taxa.index(t) for t in rt]
            w = np.zeros(len(taxa)); w[idx] = 1 / len(idx)
            lr = w @ tm - nat; sd = np.sqrt(w @ tc @ w) * k_cal
            rat.append(dict(model=model, region=reg, chem=chem, ratio=10 ** lr, lo90=10 ** (lr - Z * sd), hi90=10 ** (lr + Z * sd),
                            manuscript_ratio=ms.get((reg, chem), np.nan), excludes_1=(lr - Z * sd > 0) or (lr + Z * sd < 0)))

pd.DataFrame(hyp).to_csv(f"{AP}/hyperparameters_full.tsv", sep="\t", index=False)
E = pd.DataFrame(ext); E.to_csv(f"{AP}/literature_validation.tsv", sep="\t", index=False)
K = pd.DataFrame(kp); K.to_csv(f"{AP}/key_taxa_predictions.tsv", sep="\t", index=False)
R = pd.DataFrame(rat); R.to_csv(f"{AP}/eq1_ratios.tsv", sep="\t", index=False)

# literature validation summary, with the manuscript hierarchy as comparison
def hier(sp, chem, allow_direct):
    s = smv[smv.chem == chem]; t = tax.loc[sp] if sp in tax.index else None
    if allow_direct and (s.species_name == sp).any(): return np.log10(s[s.species_name == sp].SMV).mean(), "direct"
    for lvl, col in (("congeneric", "genus"), ("same-family", "family"), ("same-order", "order")):
        h = s[(s[col] == t[col]) & (s.species_name != sp)]
        if len(h): return np.log10(h.SMV).mean(), lvl
    return np.log10(s.SMV).mean(), "all-fish"
rows = []
for _, r in lit.iterrows():
    for allow in (True, False):
        v, lvl = hier(r.species_name, r.chem, allow)
        rows.append(dict(model="hierarchy (manuscript)", chem=r.chem, species=r.species_name, obs=np.log10(r.ugL),
                         **({"pred": v, "level": lvl} if allow else {"pred_heldout": v, "level_heldout": lvl})))
H = pd.DataFrame(rows).groupby(["model", "chem", "species", "obs"], sort=False).first().reset_index()
E2 = pd.concat([E, H], ignore_index=True)
summ = []
for m, g in E2.groupby("model", sort=False):
    for col in ["pred", "pred_heldout"]:
        e = g[col] - g.obs
        r = dict(model=m, use_own_ecotox=col == "pred", n=len(g), RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                 within_3x=np.mean(np.abs(e) <= np.log10(3)), within_10x=np.mean(np.abs(e) <= 1), bias=np.mean(e))
        sdc = "sd" if col == "pred" else "sd_heldout"
        if sdc in g and g[sdc].notna().any(): r["cover90"] = np.mean(np.abs(e) <= Z * g[sdc])
        summ.append(r)
S = pd.DataFrame(summ); S.to_csv(f"{AP}/literature_validation_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 220)
print(S.round(3).to_string(index=False))
print(R[R.model == "GP tree"].round(2).to_string(index=False))

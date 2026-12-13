#!/usr/bin/env python3
"""Key-taxon predictions for every chemical of the multi-pollutant screen (scripts/25_multi_pollutant_screen.py,
>= 10 fish species; CAS-level data exactly as in script 25) with the tree GP, and the Equation (1) factor
GM(key taxa) / GM(tested fish) with its calibrated posterior 90 % interval; compared with script 25.
Outputs: out/apply/screen_ratios.tsv, screen_key_predictions.tsv, screen_summary.tsv"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from phylo_gp import PhyloGP
import torch; torch.set_num_threads(int(os.environ.get("THREADS", 24)))
AP = os.path.join(OUT, "apply"); Z = stats.norm.ppf(0.95)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
s25 = pd.read_csv(os.path.join(FA, "results", "25_multi_pollutant", "ratios_all_pollutants.tsv"), sep="\t", dtype={"cas": str})
key = pd.read_csv(f"{OUT}/key_taxa.tsv", sep="\t")
rep = pd.read_csv(os.path.join(FA, "results", "05_representative", "representative_taxa.tsv"), sep="\t")
cvp = pd.read_csv(f"{OUT}/cv/cv_predictions.tsv", sep="\t")
ev = cvp.evaluable_genus; k_cal = float(np.quantile(((cvp["genus|GP tree"] - cvp.l)[ev].abs() / cvp["genus|GP tree|sd"][ev]), 0.9) / Z)
D = read_dist("tree"); labels = list(D.index)
c = load_cells(raw=True); c = c[c.species_name.isin(labels)]
n = c.groupby("chem").species_name.nunique(); c = c[c.chem.isin(n[n >= 2].index)].reset_index(drop=True)
cidx = {x: i for i, x in enumerate(sorted(c.chem.unique()))}; midx = {x: i for i, x in enumerate(sorted(c.moa.dropna().unique()))}
gp = PhyloGP(D.values, labels)
gp.set_data(c.species_name.values, c.chem.map(cidx).values, c.moa.map(midx).fillna(-1).astype(int).values, c.l.values,
            c.n_ref.fillna(1).clip(lower=1).values)
gp.fit(verbose=True)
taxa = list(key.taxon); labs, owner = [], []
for _, k in key.iterrows():
    for l in ([f"{k.genus} GENUS"] if k.rep == "GENUS" else k.rep.split(";")):
        labs.append(l); owner.append(k.taxon)
W = np.array([[1 / owner.count(t) if o == t else 0 for o in owner] for t in taxa])
moa_of = c.drop_duplicates("chem").set_index("chem").moa
kp, rat = [], []
for cas in s25.cas.unique():
    if cas not in cidx: continue
    m = moa_of.get(cas); mi = midx.get(m, -1) if isinstance(m, str) else -1
    mu, cov = gp.predict(labs, [cidx[cas]] * len(labs), [mi] * len(labs), full_cov=True)
    tm, tc = W @ mu, W @ cov @ W.T
    for t, a, v in zip(taxa, tm, np.diag(tc)):
        kp.append(dict(cas=cas, taxon=t, pred_ugL=10 ** a, log_sd=np.sqrt(v) * k_cal))
    nat = c[c.chem == cas].l.mean()
    for reg in REGIONS:
        idx = [taxa.index(t) for t in rep[rep.region == reg].taxon]; w = np.zeros(len(taxa)); w[idx] = 1 / len(idx)
        lr = w @ tm - nat; sd = np.sqrt(w @ tc @ w) * k_cal
        rat.append(dict(cas=cas, region=reg, gp_ratio=10 ** lr, gp_lo90=10 ** (lr - Z * sd), gp_hi90=10 ** (lr + Z * sd),
                        gp_excludes_1=abs(lr) > Z * sd))
R = pd.DataFrame(rat).merge(s25[["cas", "chemical", "n_fish_species", "region", "evidence_grade", "ratio", "ratio_p5", "ratio_p95", "excludes_1"]],
                            on=["cas", "region"])
R.to_csv(f"{AP}/screen_ratios.tsv", sep="\t", index=False)
pd.DataFrame(kp).to_csv(f"{AP}/screen_key_predictions.tsv", sep="\t", index=False)
rows = []
for reg, g in R.groupby("region", sort=False):
    up = (g.gp_ratio > 1).sum()
    rows.append(dict(region=reg, n=len(g), gp_more_tolerant=int(up), sign_P=stats.binomtest(int(up), len(g)).pvalue,
                     gp_gm_ratio=10 ** np.log10(g.gp_ratio).mean(), s25_gm_ratio=10 ** np.log10(g.ratio).mean(),
                     gp_excl1=int(g.gp_excludes_1.sum()), gp_excl1_up=int((g.gp_excludes_1 & (g.gp_ratio > 1)).sum()),
                     s25_excl1=int(g.excludes_1.sum()), same_direction=float(np.mean((g.gp_ratio > 1) == (g.ratio > 1))),
                     spearman=stats.spearmanr(g.gp_ratio, g.ratio)[0], median_gp_PI_fold=float(np.median(g.gp_hi90 / g.gp_lo90)),
                     median_s25_PI_fold=float(np.median(g.ratio_p95 / g.ratio_p5))))
S = pd.DataFrame(rows); S.to_csv(f"{AP}/screen_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 220); print(S.round(3).to_string(index=False))
print(R[R.gp_excludes_1].sort_values(["region", "gp_ratio"]).round(2)[["region", "chemical", "gp_ratio", "gp_lo90", "gp_hi90", "ratio", "evidence_grade"]].to_string(index=False))

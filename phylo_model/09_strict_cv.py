#!/usr/bin/env python3
"""Strict check: 5-fold cross-validation grouped by family with the GP hyperparameters re-estimated in every fold
without the held-out families (07_cv.py fixes them on all data). Usage: python3 09_strict_cv.py "<model>" [fold]
Writes out/cv_strict/<model>_fold<k>.tsv (held-out predictions)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from phylo_gp import PhyloGP
import torch; torch.set_num_threads(int(os.environ.get("THREADS", 8)))
SC = os.path.join(OUT, "cv_strict"); os.makedirs(SC, exist_ok=True)
model = sys.argv[1]; folds = [int(sys.argv[2])] if len(sys.argv) > 2 else range(5)
cvp = pd.read_csv(f"{OUT}/cv/cv_predictions.tsv", sep="\t")       # same cells as 07_cv.py
tax = taxonomy(); common = sorted(cvp.species_name.unique())
D = {"GP tree": read_dist("tree"), "GP DNA 4-gene": read_dist("concat"), "GP DNA MiFish": read_dist("MiFish"),
     "GP taxonomy": tax_dist(common, tax)}[model].loc[common, common]
cells = load_cells(); cells = cvp[["chem", "species_name"]].merge(cells, on=["chem", "species_name"], how="left")
fam = cvp.family.values; uf = np.array(sorted(set(fam)))
rng = np.random.default_rng(7); rng.shuffle(uf)
fold_of = {f: i % 5 for i, f in enumerate(uf)}
F = np.array([fold_of[f] for f in fam])
for k in folds:
    tr = cells[F != k]; te = cells[(F == k) & cvp.evaluable_family.values]
    n = tr.groupby("chem").species_name.nunique(); tr = tr[tr.chem.isin(n[n >= 1].index)]
    te = te[te.chem.isin(tr.chem)]
    cidx = {x: i for i, x in enumerate(sorted(tr.chem.unique()))}; midx = {x: i for i, x in enumerate(sorted(cells.moa.dropna().unique()))}
    gp = PhyloGP(D.values, common)
    gp.set_data(tr.species_name.values, tr.chem.map(cidx).values, tr.moa.map(midx).fillna(-1).astype(int).values,
                tr.l.values, tr.n_ref.fillna(1).clip(lower=1).values)
    gp.fit()
    mu, sd = gp.predict(te.species_name.values, te.chem.map(cidx).values, te.moa.map(midx).fillna(-1).astype(int).values)
    sd_y = np.sqrt(sd ** 2 + gp.noise_var(te.n_ref.fillna(1).clip(lower=1).values))
    out = te[["chem", "species_name", "l"]].assign(pred=mu, sd=sd_y, fold=k, model=model)
    out.to_csv(f"{SC}/{model.replace(' ', '_')}_fold{k}.tsv", sep="\t", index=False)
    e = out.pred - out.l
    print(model, k, len(out), "RMSE", round(float(np.sqrt(np.mean(e ** 2))), 3), "cover90", round(float(np.mean(np.abs(e) <= 1.645 * out.sd)), 3), gp.hyper())

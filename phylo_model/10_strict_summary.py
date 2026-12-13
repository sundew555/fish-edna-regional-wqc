#!/usr/bin/env python3
"""Summarise 09_strict_cv.py (family-grouped 5-fold CV, hyperparameters refitted per fold) with the manuscript
hierarchy and the all-fish mean scored on the same folds and cells. Output: out/cv_strict/summary.tsv"""
import os, glob, numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.join(HERE, "out", "cv_strict")
cvp = pd.read_csv(os.path.join(HERE, "out", "cv", "cv_predictions.tsv"), sep="\t")
fam = cvp.family.values; uf = np.array(sorted(set(fam))); rng = np.random.default_rng(7); rng.shuffle(uf)
fold_of = {f: i % 5 for i, f in enumerate(uf)}; cvp["fold"] = [fold_of[f] for f in fam]
G = pd.concat([pd.read_csv(f, sep="\t") for f in glob.glob(f"{SC}/GP_*_fold*.tsv")])
base = []
for k in range(5):
    tr = cvp[cvp.fold != k]
    for i, r in cvp[(cvp.fold == k)].iterrows():
        g = tr[tr.chem == r.chem]
        if not len(g): continue
        h = g[g.order == r.order]
        base.append(dict(chem=r.chem, species_name=r.species_name, l=r.l, fold=k,
                         hierarchy=(h if len(h) else g).l.mean(), allfish=g.l.mean()))
B = pd.DataFrame(base)
rows = []
for m, g in G.groupby("model"):
    x = g.merge(B, on=["chem", "species_name", "l", "fold"])
    for nm, col in [(m, "pred"), ("hierarchy", "hierarchy"), ("all-fish mean", "allfish")]:
        e = x[col] - x.l
        r = dict(cells_of=m, model=nm, n=len(x), RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                 within_3x=np.mean(np.abs(e) <= np.log10(3)), within_10x=np.mean(np.abs(e) <= 1))
        if col == "pred":
            r["cover90"] = np.mean(np.abs(e) <= 1.645 * x.sd)
            fe = x.merge(cvp[["chem", "species_name", "family"]], on=["chem", "species_name"])
            d = fe.assign(a=(fe.pred - fe.l) ** 2, b=(fe.hierarchy - fe.l) ** 2).groupby("family")[["a", "b"]].mean()
            r["P_vs_hierarchy_by_family"] = stats.wilcoxon(d.a, d.b).pvalue; r["families_better"] = float(np.mean(d.a < d.b))
        rows.append(r)
S = pd.DataFrame(rows).drop_duplicates(["cells_of", "model"]); S.to_csv(f"{SC}/summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 200); print(S.round(3).to_string(index=False))

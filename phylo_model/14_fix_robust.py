#!/usr/bin/env python3
"""Recompute the leave-one-key-taxon-out flag of 13_verdicts.py from its saved tables (no refit).
worst_loo_z is |log ratio| / (1.645 * sd) with the raw sd, so a value still excludes 1 after dropping any one
key taxon when worst_loo_z exceeds the inflation factor actually applied to sd."""
import os, numpy as np, pandas as pd
from scipy import stats
AP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "apply")
Z = stats.norm.ppf(0.95)
A = pd.read_csv(f"{AP}/verdicts_main.tsv", sep="\t"); B = pd.read_csv(f"{AP}/verdicts_screen.tsv", sep="\t")
cv = pd.read_csv(f"{AP}/../cv/cv_predictions.tsv", sep="\t"); ev = cv.evaluable_genus
K_CAL = float(np.quantile((cv["genus|GP tree"] - cv.l)[ev].abs() / cv["genus|GP tree|sd"][ev], 0.9) / Z)
lit = pd.read_csv(f"{AP}/literature_validation.tsv", sep="\t"); lit = lit[lit.model == "GP tree"]
K_LIT = float(np.quantile((lit.pred_heldout - lit.obs).abs() / lit.sd_heldout, 0.9) / Z)
rows = []
for lab, R in [("8 pollutants", A), ("screen (other substances)", B), ("all", pd.concat([A, B]))]:
    for tag, nm, infl in [("", "calibrated", K_CAL), ("_lit", "inflated to literature coverage", K_CAL * K_LIT)]:
        R["robust" + tag] = R["adjust" + tag] & (R.worst_loo_z >= infl)
        rows.append(dict(analysis=lab, intervals=nm, n_values=len(R), substances=R.chem.nunique(),
                         adjust=int(R["adjust" + tag].sum()), relax=int((R["adjust" + tag] & (R.ratio > 1)).sum()),
                         tighten=int((R["adjust" + tag] & (R.ratio < 1)).sum()), robust=int(R["robust" + tag].sum()),
                         no_adjust_over_3x=int(R["no_3x" + tag].sum()),
                         insufficient=int((~R["adjust" + tag] & ~R["no_3x" + tag]).sum())))
A.to_csv(f"{AP}/verdicts_main.tsv", sep="\t", index=False); B.to_csv(f"{AP}/verdicts_screen.tsv", sep="\t", index=False)
C = pd.DataFrame(rows); C.to_csv(f"{AP}/verdict_counts.tsv", sep="\t", index=False)
pd.set_option("display.width", 240); print(C.to_string(index=False))
ALL = pd.concat([A, B])
print("\nall adjustments (calibrated), CAS kept for naming:")
print(ALL[ALL.adjust].sort_values(["region", "ratio"])[["chem", "chemical", "region", "n_key_taxa", "ratio", "lo90", "hi90", "q", "robust", "dropped_taxon_worst"]].round(3).to_string(index=False))
print("\nby region:"); print(ALL.groupby("region").agg(adjust=("adjust", "sum"), robust=("robust", "sum"), no_3x=("no_3x", "sum"), n=("chem", "size")).to_string())

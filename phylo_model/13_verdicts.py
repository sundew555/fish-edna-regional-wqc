#!/usr/bin/env python3
"""How many pollutant x region water quality criteria need adjusting under the fish-tree GP?

Fits the tree GP twice: (a) the eight manuscript pollutants, whose CAS groups and species mean values follow
06_toxicity_wqc.py, and (b) every CAS of the multi-pollutant screen (25_multi_pollutant_screen.py, >= 10 fish
species) with those eight CAS groups removed, so no substance is counted twice. For each region and pollutant the
Equation (1) factor GM(key taxa) / GM(tested fish) and its calibrated posterior are used to classify:
  adjust            90 % interval excludes 1 (and BH q < 0.10 over all values of the analysis)
  robust adjust     also excludes 1 after dropping any single key taxon (the filter that cut the earlier
                    exploration list from 11 to 3)
  no adjustment >3x 90 % interval inside 1/3 - 3
  insufficient      neither
Sensitivity: sd inflated by the factor that would give 90 % coverage on the 23 literature values (out/apply/
literature_validation.tsv), because those static, nominal-concentration tests are only 83 % covered.
Outputs: out/apply/verdicts_<main|screen>.tsv, verdict_counts.tsv"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from phylo_gp import PhyloGP
import torch; torch.set_num_threads(int(os.environ.get("THREADS", 24)))
AP = os.path.join(OUT, "apply"); Z = stats.norm.ppf(0.95)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
POLL = ["Cu", "Zn", "Cd", "Pb", "Cr(VI)", "Carbaryl", "PCP", "Chlorpyrifos"]
key = pd.read_csv(f"{OUT}/key_taxa.tsv", sep="\t"); taxa = list(key.taxon)
rep = pd.read_csv(os.path.join(FA, "results", "05_representative", "representative_taxa.tsv"), sep="\t")
smv = pd.read_csv(os.path.join(FA, "results", "06_wqc", "species_mean_values.tsv"), sep="\t"); smv = smv[smv.is_fish]
cvp = pd.read_csv(f"{OUT}/cv/cv_predictions.tsv", sep="\t")
ev = cvp.evaluable_genus
K_CAL = float(np.quantile((cvp["genus|GP tree"] - cvp.l)[ev].abs() / cvp["genus|GP tree|sd"][ev], 0.9) / Z)
lit = pd.read_csv(f"{AP}/literature_validation.tsv", sep="\t"); lit = lit[lit.model == "GP tree"]
K_LIT = float(np.quantile((lit.pred_heldout - lit.obs).abs() / lit.sd_heldout, 0.9) / Z)   # extra inflation
D = read_dist("tree"); labels = list(D.index)
labs, owner = [], []
for _, k in key.iterrows():
    for l in ([f"{k.genus} GENUS"] if k.rep == "GENUS" else k.rep.split(";")):
        labs.append(l); owner.append(k.taxon)
W = np.array([[1 / owner.count(t) if o == t else 0 for o in owner] for t in taxa])


def fit(cells):
    n = cells.groupby("chem").species_name.nunique(); c = cells[cells.chem.isin(n[n >= 2].index)].reset_index(drop=True)
    cidx = {x: i for i, x in enumerate(sorted(c.chem.unique()))}; midx = {x: i for i, x in enumerate(sorted(c.moa.dropna().unique()))}
    gp = PhyloGP(D.values, labels)
    gp.set_data(c.species_name.values, c.chem.map(cidx).values, c.moa.map(midx).fillna(-1).astype(int).values,
                c.l.values, c.n_ref.fillna(1).clip(lower=1).values)
    gp.fit(); return gp, cidx, midx, c


def verdicts(gp, cidx, midx, chems, national, label):
    rows = []
    for ch in chems:
        if ch not in cidx: continue
        mo = midx.get(moa_of.get(ch), -1)
        mu, cov = gp.predict(labs, [cidx[ch]] * len(labs), [mo] * len(labs), full_cov=True)
        tm, tc = W @ mu, W @ cov @ W.T
        nat = national[ch]
        for reg in REGIONS:
            rt = list(rep[rep.region == reg].taxon); idx = [taxa.index(t) for t in rt]
            def ratio(keep):
                w = np.zeros(len(taxa)); w[keep] = 1 / len(keep)
                return float(w @ tm - nat), float(np.sqrt(w @ tc @ w))
            lr, sd = ratio(idx)
            loo = [ratio([i for i in idx if i != j]) for j in idx]
            rows.append(dict(analysis=label, chem=ch, region=reg, n_key_taxa=len(idx), ratio=10 ** lr,
                             log_ratio=lr, sd=sd, worst_loo_z=min(abs(a) / (Z * b) for a, b in loo),
                             dropped_taxon_worst=rt[int(np.argmin([abs(a) / (Z * b) for a, b in loo]))]))
    R = pd.DataFrame(rows)
    for tag, infl in [("", K_CAL), ("_lit", K_CAL * K_LIT)]:
        s = R.sd * infl
        R["lo90" + tag] = 10 ** (R.log_ratio - Z * s); R["hi90" + tag] = 10 ** (R.log_ratio + Z * s)
        R["p" + tag] = 2 * stats.norm.sf(R.log_ratio.abs() / s)
        R["q" + tag] = stats.false_discovery_control(R["p" + tag], method="bh")
        R["adjust" + tag] = (R["q" + tag] < 0.10) & ((R.log_ratio.abs()) > Z * s)
        R["robust" + tag] = R["adjust" + tag] & (R.worst_loo_z * K_CAL / infl >= 1)
        R["no_3x" + tag] = (R["lo90" + tag] > 1 / 3) & (R["hi90" + tag] < 3)
    R["direction"] = np.where(R.ratio > 1, "relax (key taxa more tolerant)", "tighten")
    return R


moa_of = {}
# ---------------- (a) the eight manuscript pollutants
c = load_cells(); moa_of = {**moa_of, **c.drop_duplicates("chem").set_index("chem").moa.to_dict()}
c = c[c.species_name.isin(labels)]
gp, cidx, midx, cc = fit(c)
nat8 = {p: np.log10(smv[smv.chem == p].SMV).mean() for p in POLL}
A = verdicts(gp, cidx, midx, POLL, nat8, "8 pollutants")
# ---------------- (b) the screen, the eight pollutants' CAS removed
pc = pollutant_cas(); allp = set().union(*pc.values())
s25 = pd.read_csv(os.path.join(FA, "results", "25_multi_pollutant", "ratios_all_pollutants.tsv"), sep="\t", dtype={"cas": str})
c2 = load_cells(raw=True); c2 = c2[c2.species_name.isin(labels)]
moa_of.update(c2.drop_duplicates("chem").set_index("chem").moa.to_dict())
gp2, cidx2, midx2, cc2 = fit(c2)
scr = [x for x in s25.cas.unique() if x not in allp]
nat2 = cc2.groupby("chem").l.mean().to_dict()
B = verdicts(gp2, cidx2, midx2, scr, nat2, "screen (other substances)")
names = s25.drop_duplicates("cas").set_index("cas").chemical
B["chemical"] = B.chem.map(names)
A.to_csv(f"{AP}/verdicts_main.tsv", sep="\t", index=False); B.to_csv(f"{AP}/verdicts_screen.tsv", sep="\t", index=False)
rows = []
for lab, R in [("8 pollutants", A), ("screen (other substances)", B), ("all", pd.concat([A, B]))]:
    for tag, nm in [("", "calibrated"), ("_lit", "inflated to literature coverage")]:
        rows.append(dict(analysis=lab, intervals=nm, n_values=len(R), substances=R.chem.nunique(),
                         adjust=int(R["adjust" + tag].sum()), adjust_up=int((R["adjust" + tag] & (R.ratio > 1)).sum()),
                         robust=int(R["robust" + tag].sum()), no_adjust_3x=int(R["no_3x" + tag].sum()),
                         insufficient=int((~R["adjust" + tag] & ~R["no_3x" + tag]).sum())))
C = pd.DataFrame(rows); C.to_csv(f"{AP}/verdict_counts.tsv", sep="\t", index=False)
pd.set_option("display.width", 240)
print(f"calibration k={K_CAL:.3f}, extra inflation for literature coverage k={K_LIT:.3f}")
print(C.to_string(index=False))
print("\n--- 8 pollutants ---")
print(A[["chem", "region", "ratio", "lo90", "hi90", "q", "adjust", "robust", "no_3x", "dropped_taxon_worst"]].round(3).to_string(index=False))
print("\n--- robust adjustments among the other substances ---")
print(B[B.robust].sort_values("ratio")[["chemical", "region", "ratio", "lo90", "hi90", "q"]].round(3).to_string(index=False))
print("\nby region (calibrated):")
print(pd.concat([A, B]).groupby("region").agg(adjust=("adjust", "sum"), robust=("robust", "sum"), no_3x=("no_3x", "sum"), n=("chem", "size")).to_string())

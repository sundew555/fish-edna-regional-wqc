#!/usr/bin/env python3
"""Summary figure: (a) cross-validated RMSE by held-out level, (b) literature check (held-out), (c) Equation (1)
ratios for the eight pollutants, tree GP vs manuscript. Output: out/fig_phylo_tox.png / .pdf"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
m = pd.read_csv(f"{OUT}/cv/cv_metrics.tsv", sep="\t")
E = pd.read_csv(f"{OUT}/apply/literature_validation.tsv", sep="\t")
R = pd.read_csv(f"{OUT}/apply/eq1_ratios.tsv", sep="\t"); R = R[R.model == "GP tree"]
fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[1.1, 1, 1.5]))
models = ["hierarchy", "all-fish mean", "GP taxonomy", "GP tree", "GP DNA MiFish", "GP DNA 4-gene"]
lab = {"hierarchy": "Taxonomic substitution\n(manuscript)", "all-fish mean": "All-fish mean", "GP taxonomy": "GP, taxonomy",
       "GP tree": "GP, fish tree", "GP DNA MiFish": "GP, MiFish 12S", "GP DNA 4-gene": "GP, 4 mito genes"}
col = ["#888888", "#bbbbbb", "#9ecae1", "#08519c", "#31a354", "#a1d99b"]
for j, sch in enumerate(["species", "genus", "family"]):
    for i, mo in enumerate(models):
        v = m[(m.scheme == sch) & (m.model == mo)].RMSE.iloc[0]
        ax[0].bar(j + (i - 2.5) * 0.13, v, 0.12, color=col[i], label=lab[mo] if j == 0 else None)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["species", "genus", "family"]); ax[0].set_xlabel("Held out")
ax[0].set_ylim(0.55, 0.73); ax[0].set_ylabel("RMSE (log10 units)"); ax[0].set_title("a  Cross-validation (4,352 cells)", loc="left", fontsize=8)
ax[0].legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
lit = E[E.model == "GP tree"]
smv = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "06_wqc", "species_mean_values.tsv"), sep="\t")
ax[1].plot([1, 5.5], [1, 5.5], color="k", lw=0.5); ax[1].fill_between([1, 5.5], [1 - .477, 5.5 - .477], [1 + .477, 5.5 + .477], color="#eeeeee")
ax[1].errorbar(lit.obs, lit.pred_heldout, yerr=1.645 * lit.sd_heldout, fmt="o", ms=3, color="#08519c", elinewidth=0.5, label="GP, fish tree")
ax[1].set_xlabel("Literature LC50 (log10 µg/L)"); ax[1].set_ylabel("Predicted (log10 µg/L)")
ax[1].set_title("b  23 Chinese literature values", loc="left", fontsize=8)
s = pd.read_csv(f"{OUT}/apply/literature_validation_summary.tsv", sep="\t").set_index(["model", "use_own_ecotox"])
ax[1].text(1.1, 5.6, f"RMSE {s.loc[('GP tree', False), 'RMSE']:.2f} \n(substitution {s.loc[('hierarchy (manuscript)', False), 'RMSE']:.2f})", fontsize=6)
chems = ["Cu", "Zn", "Cd", "Pb", "Cr(VI)", "Carbaryl", "PCP", "Chlorpyrifos"]; regs = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
rc = dict(zip(regs, ["#e6550d", "#756bb1", "#3182bd", "#31a354"]))
for i, c in enumerate(chems):
    for j, rg in enumerate(regs):
        r = R[(R.chem == c) & (R.region == rg)].iloc[0]; x = i + (j - 1.5) * 0.18
        ax[2].plot([x, x], [r.lo90, r.hi90], color=rc[rg], lw=0.8); ax[2].plot(x, r.ratio, "o", ms=3, color=rc[rg], label=rg if i == 0 else None)
        ax[2].plot(x, r.manuscript_ratio, "x", ms=3, color="k", mew=0.6, label="manuscript" if (i == 0 and j == 0) else None)
ax[2].axhline(1, color="k", lw=0.5); ax[2].set_yscale("log"); ax[2].set_xticks(range(8)); ax[2].set_xticklabels(chems, rotation=45, ha="right")
ax[2].set_ylabel("Equation (1) factor"); ax[2].set_title("c  Equation (1): key taxa / tested fish", loc="left", fontsize=8)
ax[2].legend(fontsize=5.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.42))
ax[2].set_yticks([0.3, 1, 3, 10]); ax[2].set_yticklabels(["0.3", "1", "3", "10"]); ax[2].set_ylim(0.2, 12)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_phylo_tox.png", dpi=300); fig.savefig(f"{OUT}/fig_phylo_tox.pdf")
print("saved")

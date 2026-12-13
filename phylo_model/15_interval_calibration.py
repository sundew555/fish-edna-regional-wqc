#!/usr/bin/env python3
"""How wide should the intervals really be?

The posterior sd is multiplied by k so that 90 % of held-out values fall inside the nominal 90 % interval.
k = 0.89 from leave-one-genus-out on ECOTOX cells (13_verdicts.py, "calibrated"); the 23 Chinese literature
values need k = 1.34 ("inflated"). But those are static, nominal-concentration tests, so part of their scatter is
error in the measurement, not in the model: repeat values for the same species and chemical in that set put a
number on it, and the model error is the rest. The bias of the model against them is estimated and removed too.
A bootstrap over the literature sources gives the uncertainty of k itself.
Output: out/apply/interval_calibration.tsv, and verdict counts at each k."""
import os, numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.join(HERE, "out", "apply")
Z = stats.norm.ppf(0.95); rng = np.random.default_rng(11)
lit = pd.read_csv(f"{AP}/literature_validation.tsv", sep="\t"); lit = lit[lit.model == "GP tree"].copy()
lit["e"] = lit.pred_heldout - lit.obs
cv = pd.read_csv(f"{HERE}/out/cv/cv_predictions.tsv", sep="\t"); ev = cv.evaluable_genus
K_CAL = float(np.quantile((cv["genus|GP tree"] - cv.l)[ev].abs() / cv["genus|GP tree|sd"][ev], 0.9) / Z)

def k_needed(e, sd):
    return float(np.quantile(np.abs(e) / sd, 0.9) / Z)

# measurement scatter of the literature set itself: repeats of the same species x chemical
rep = lit.groupby(["chem", "species"]).obs.agg(["size", "std"])
rep = rep[rep["size"] >= 2]
s_meas = float(np.sqrt(np.mean(rep["std"] ** 2)))
b = float(lit.e.mean())
rows = []
for nm, e, note in [("literature, as is", lit.e, "bias kept"),
                    ("literature, bias removed", lit.e - b, f"bias {b:+.2f} log removed"),
                    ("literature, bias removed and measurement scatter subtracted", (lit.e - b) * 0, "see k below")]:
    if "measurement" in nm:
        # inflate sd by the model-error part only: var_model = var_total - var_meas, per point
        tot = (lit.e - b).abs() / lit.sd_heldout
        shrunk = np.sqrt(np.clip((lit.e - b) ** 2 - s_meas ** 2, 0, None)) / lit.sd_heldout
        k = float(np.quantile(shrunk, 0.9) / Z); cov = np.nan
    else:
        k = k_needed(e, lit.sd_heldout); cov = float(np.mean(np.abs(e) <= Z * lit.sd_heldout))
    rows.append(dict(set=nm, note=note, n=len(lit), k_vs_posterior=k, k_vs_calibrated=k / K_CAL,
                     coverage_at_calibrated=cov))
# bootstrap over literature sources
srcs = lit.reference.unique()
bs = []
for _ in range(4000):
    pick = rng.choice(srcs, len(srcs), replace=True)
    g = pd.concat([lit[lit.reference == s] for s in pick])
    bb = g.e.mean()
    bs.append(k_needed(g.e - bb, g.sd_heldout) / K_CAL)
lo, hi = np.percentile(bs, [5, 95])
T = pd.DataFrame(rows); T["boot5"] = np.nan; T["boot95"] = np.nan
T.loc[T.set.str.contains("bias removed") & ~T.set.str.contains("measurement"), ["boot5", "boot95"]] = [lo, hi]
T.to_csv(f"{AP}/interval_calibration.tsv", sep="\t", index=False)
pd.set_option("display.width", 240)
print(f"measurement scatter within the literature set: {s_meas:.2f} log ({10 ** s_meas:.1f}-fold), "
      f"from {len(rep)} species x chemical repeats\nmodel bias vs literature: {b:+.2f} log ({10 ** b:.1f}-fold)")
print(T.round(3).to_string(index=False))
print(f"bootstrap over the {len(srcs)} literature sources: inflation {lo:.2f}-{hi:.2f} x the calibrated sd")

# verdict counts across a range of inflation factors
A = pd.read_csv(f"{AP}/verdicts_main.tsv", sep="\t"); B = pd.read_csv(f"{AP}/verdicts_screen.tsv", sep="\t")
ALL = pd.concat([A, B])
out = []
for f in [1.0, 1.1, 1.25, 1.5, 1.75, 2.0]:
    s = ALL.sd * K_CAL * f
    p = 2 * stats.norm.sf(ALL.log_ratio.abs() / s); q = stats.false_discovery_control(p, method="bh")
    adj = (q < 0.10) & (ALL.log_ratio.abs() > Z * s) & (ALL.worst_loo_z >= K_CAL * f)
    lo90, hi90 = 10 ** (ALL.log_ratio - Z * s), 10 ** (ALL.log_ratio + Z * s)
    out.append(dict(inflation=f, adjust=int(adj.sum()), no_adjust_over_3x=int(((lo90 > 1 / 3) & (hi90 < 3)).sum()),
                    insufficient=int((~adj & ~((lo90 > 1 / 3) & (hi90 < 3))).sum()),
                    median_interval_fold=float((hi90 / lo90).median())))
O = pd.DataFrame(out); O.to_csv(f"{AP}/verdicts_vs_inflation.tsv", sep="\t", index=False)
print(f"\nverdicts at different interval widths ({len(ALL)} values):"); print(O.round(2).to_string(index=False))

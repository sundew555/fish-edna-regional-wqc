#!/usr/bin/env python3
"""Goodness of fit, model selection and uncertainty of the re-derived national SSDs (revision analysis).

For each pollutant the four candidate distributions of HJ 831-2022 (normal, log-normal, logistic, log-logistic)
are fitted to the species mean values in two ways:
  (a) least squares on the cumulative probabilities (Hazen plotting positions), as in 06_toxicity_wqc.py and in
      the national software, giving RMSE and R2 of the fitted curve;
  (b) maximum likelihood, giving AIC on a common (untransformed concentration) scale, a Kolmogorov-Smirnov
      statistic and, for the log-normal model, the Anderson-Darling statistic.
HC5 uncertainty: non-parametric bootstrap of species (2000 resamples), refitting the selected model each time.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats, optimize
from wqc_common import FA, CHEMS, NATIONAL_REF

os.chdir(FA)
OUT = "results/13_ssd_gof"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
B = 2000
LN10 = np.log(10)
smv = pd.read_csv("results/06_wqc/species_mean_values.tsv", sep="\t")

FAM = {"normal": (stats.norm, False), "log-normal": (stats.norm, True),
       "logistic": (stats.logistic, False), "log-logistic": (stats.logistic, True)}


def ls_fit(x, name):
    dist, logged = FAM[name]
    x = np.sort(x)
    y = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    z = np.log10(x) if logged else x
    try:
        popt, _ = optimize.curve_fit(lambda zz, m, s: dist.cdf(zz, m, abs(s)), z, y, p0=(z.mean(), z.std()), maxfev=20000)
    except RuntimeError:
        return None
    m, s = popt[0], abs(popt[1])
    pred = dist.cdf(z, m, s)
    hc5 = dist.ppf(0.05, m, s)
    return dict(mu=m, sigma=s, RMSE=float(np.sqrt(np.mean((pred - y) ** 2))),
                R2=float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                HC5=float(10 ** hc5 if logged else hc5))


def ml_fit(x, name):
    dist, logged = FAM[name]
    z = np.log10(x) if logged else x
    m, s = dist.fit(z)
    ll = dist.logpdf(z, m, s).sum() - (np.log(x * LN10).sum() if logged else 0.0)   # Jacobian to concentration scale
    ks = stats.kstest(z, dist.cdf, args=(m, s))
    hc5 = dist.ppf(0.05, m, s)
    return dict(mu_ML=m, sigma_ML=s, logLik=float(ll), AIC=float(4 - 2 * ll), KS_D=float(ks.statistic),
                KS_p=float(ks.pvalue), HC5_ML=float(10 ** hc5 if logged else hc5))


fits, summ = [], []
for chem in CHEMS:
    x = smv.loc[smv.chem == chem, "SMV"].values.astype(float)
    rows = []
    for name in FAM:
        a = ls_fit(x, name)
        if a is None:
            continue
        rows.append(dict(chem=chem, n_species=len(x), model=name, **a, **ml_fit(x, name)))
    f = pd.DataFrame(rows)
    f["valid"] = f.HC5 > 0
    f["delta_AIC"] = f.AIC - f.AIC.min()
    f["selected_RMSE"] = f.index == f[f.valid].RMSE.idxmin()
    f["selected_AIC"] = f.index == f.AIC.idxmin()
    fits.append(f)
    best, aic = f[f.selected_RMSE].iloc[0], f[f.selected_AIC].iloc[0]
    ad = stats.anderson(np.log10(x), "norm")
    boot_ls, boot_ml = [], []
    for _ in range(B):
        xb = rng.choice(x, len(x), replace=True)
        a = ls_fit(xb, best.model)
        if a is not None and a["HC5"] > 0:
            boot_ls.append(a["HC5"])
        boot_ml.append(ml_fit(xb, aic.model)["HC5_ML"])
    lo, hi = np.percentile(boot_ls, [2.5, 97.5])
    lo2, hi2 = np.percentile(boot_ml, [2.5, 97.5])
    summ.append(dict(chem=chem, n_species=len(x), model_RMSE=best.model, RMSE=best.RMSE, R2=best.R2,
                     KS_D=best.KS_D, KS_p=best.KS_p, delta_AIC_of_RMSE_model=best.delta_AIC,
                     HC5=best.HC5, HC5_boot_2_5=lo, HC5_boot_97_5=hi, WQC_rederived=best.HC5 / 2,
                     WQC_boot_2_5=lo / 2, WQC_boot_97_5=hi / 2, model_AIC=aic.model, HC5_AIC_model_ML=aic.HC5_ML,
                     HC5_AIC_boot_2_5=lo2, HC5_AIC_boot_97_5=hi2, WQC_AIC_model=aic.HC5_ML / 2,
                     AD_lognormal_stat=float(ad.statistic), AD_crit_5pct=float(ad.critical_values[2]),
                     WQC_common_reference=NATIONAL_REF[chem],
                     reference_within_boot_CI=bool(lo / 2 <= NATIONAL_REF[chem] <= hi / 2)))
fits = pd.concat(fits)
fits.to_csv(f"{OUT}/ssd_model_fits.tsv", sep="\t", index=False)
summ = pd.DataFrame(summ)
summ.to_csv(f"{OUT}/ssd_selected_gof_bootstrap.tsv", sep="\t", index=False)
old = pd.read_csv("results/06_wqc/national_ssd.tsv", sep="\t").set_index("chem")
assert np.allclose(old.loc[summ.chem, "HC5"].values, summ.HC5.values, rtol=1e-6)   # same selection as 06
pd.set_option("display.width", 250, "display.max_columns", 40)
print(fits[["chem", "model", "RMSE", "R2", "AIC", "delta_AIC", "KS_D", "KS_p", "HC5", "HC5_ML", "selected_RMSE", "selected_AIC"]].round(4).to_string(index=False))
print(summ.round(4).T.to_string())

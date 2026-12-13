#!/usr/bin/env python3
"""Hierarchical (empirical-Bayes) log-normal fish SSDs: the shape parameter sigma is borrowed across chemicals.

Model, for chemical c with n log10 species values x:  x_i ~ N(mu_c, sigma_c^2), flat prior on mu_c,
log sigma_c ~ N(m_g, s^2), g = group of the chemical (one group, or mode of action). mu_c is integrated out
analytically and log sigma_c on a fine grid, so the posterior is exact; (m_g, s) are fitted by maximum marginal
likelihood over all chemicals with >= 3 species (leave-one-chemical-out in every validation).
HC5 = mu - 1.645 sigma (log10). The classical estimator is xbar - 1.645 sd with the exact (noncentral t)
90 % interval.

Chronic SSDs: either their own prior (chronic chemicals only) or an acute-informed prior,
log sigma_chr,c ~ N(a + b * E[log sigma_acute,c], s^2), which borrows the shape from the acute data of the same
chemical.

Validation: chemicals with many tested species; n species drawn at random (or the n most commonly tested
species = a standard-species data set); the HC5 of the full data set is the reference.
Applications: fish chronic SSDs of Cd, Pb and chlorpyrifos; the fish-only SSD HC5 ratio of the regional key taxa
(Section 2.7 of the manuscript, 'Comparison with SSD recalculation').
Outputs: out/hb_*.tsv"""
import os, zlib, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__)); FA = os.path.dirname(HERE); OUT = os.path.join(HERE, "out")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
Z5 = stats.norm.ppf(0.95)               # 1.645
GRID = np.linspace(np.log(0.02), np.log(4.0), 600)   # natural log of sigma (sigma in log10 units)
DG = GRID[1] - GRID[0]
NDRAW = int(os.environ.get("NDRAW", 2000)); NREP = int(os.environ.get("NREP", 300))
NS = [3, 4, 5, 7, 10]
J = pd.read_csv(f"{OUT}/cells_joint.tsv", sep="\t", dtype={"chem": str})
GROUPS = {"Metal": "Metal", "AChE inhibition": "AChE", "Narcosis": "Narcosis"}
J["grp"] = J.moa.map(GROUPS).fillna("Other")


def ll_grid(x):
    x = np.asarray(x, float); n = len(x); S = ((x - x.mean()) ** 2).sum()
    s2 = np.exp(2 * GRID)
    return -(n - 1) * GRID - S / (2 * s2) - 0.5 * (n - 1) * np.log(2 * np.pi) - 0.5 * np.log(n)


def log_marg(LL, m, s):
    return logsumexp(LL + stats.norm.logpdf(GRID, m, s)) + np.log(DG)


def fit_eb(LLs, grp=None, center=None):
    """maximum marginal likelihood. grp: group label per chemical (separate m per group);
    center: covariate per chemical (prior mean a + b * center)."""
    LLs = list(LLs)
    if center is not None:
        center = np.asarray(center, float)
        f = lambda p: -sum(log_marg(L, p[0] + p[1] * c, np.exp(p[2])) for L, c in zip(LLs, center))
        r = optimize.minimize(f, [np.log(0.5), 1.0, np.log(0.3)], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
        return dict(a=r.x[0], b=r.x[1], s=np.exp(r.x[2]), nll=r.fun, k=3)
    if grp is None:
        grp = np.zeros(len(LLs), int)
    gs = sorted(set(grp)); gi = np.array([gs.index(g) for g in grp])
    f = lambda p: -sum(log_marg(L, p[g], np.exp(p[-1])) for L, g in zip(LLs, gi))
    r = optimize.minimize(f, [np.log(0.5)] * len(gs) + [np.log(0.3)], method="Nelder-Mead",
                          options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
    return dict(m={g: r.x[i] for i, g in enumerate(gs)}, s=np.exp(r.x[-1]), nll=r.fun, k=len(gs) + 1)


def post_logsig(x, m, s):
    lp = ll_grid(x) + stats.norm.logpdf(GRID, m, s)
    return np.exp(lp - logsumexp(lp))


def hb_draws(x, m, s, rng, nd=NDRAW):
    x = np.asarray(x, float); n = len(x)
    w = post_logsig(x, m, s)
    ls = rng.choice(GRID, size=nd, p=w) + rng.uniform(-DG / 2, DG / 2, nd)
    sig = np.exp(ls)
    mu = rng.normal(x.mean(), sig / np.sqrt(n))
    return mu - Z5 * sig


def classical(x):
    x = np.asarray(x, float); n = len(x); sd = x.std(ddof=1)
    nc = Z5 * np.sqrt(n)
    k = stats.nct.ppf([0.95, 0.05], n - 1, nc) / np.sqrt(n)        # upper k -> lower HC5
    return x.mean() - Z5 * sd, x.mean() - k[0] * sd, x.mean() - k[1] * sd


def summ(d):
    return float(np.median(d)), float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


# ------------------------------------------------------------------ 1. data sets and EB fits
def chem_sets(endpoint, nmin):
    s = J[J.endpoint == endpoint]
    out = {c: (g.l.to_numpy(), g.species_name.to_numpy(), g.grp.iloc[0]) for c, g in s.groupby("chem") if len(g) >= nmin}
    return out


AC = chem_sets("acute", 3); CH = chem_sets("chronic", 3)
LL_AC = {c: ll_grid(v[0]) for c, v in AC.items()}; LL_CH = {c: ll_grid(v[0]) for c, v in CH.items()}
fits = []
eb_ac = fit_eb(LL_AC.values())
eb_ac_moa = fit_eb(LL_AC.values(), grp=[AC[c][2] for c in AC])
eb_ch = fit_eb(LL_CH.values())
# acute-informed chronic prior: centre = posterior mean of log sigma_acute of the same chemical (acute n >= 5)
AC5 = chem_sets("acute", 5)
ac_post_mean = {c: float((post_logsig(v[0], eb_ac_moa["m"][v[2]], eb_ac_moa["s"]) * GRID).sum()) for c, v in AC5.items()}
ch_inf = [c for c in CH if c in ac_post_mean]
eb_ch_inf = fit_eb([LL_CH[c] for c in ch_inf], center=[ac_post_mean[c] for c in ch_inf])
eb_ch_same = fit_eb([LL_CH[c] for c in ch_inf])          # same chemicals, no acute information (for the comparison)
for name, f, n in (("acute, one group", eb_ac, len(AC)), ("acute, by mode of action", eb_ac_moa, len(AC)),
                   ("chronic, own prior", eb_ch, len(CH)), ("chronic, own prior (chemicals with acute data)", eb_ch_same, len(ch_inf)),
                   ("chronic, acute-informed prior", eb_ch_inf, len(ch_inf))):
    row = dict(model=name, n_chemicals=n, s=f["s"], neg_log_marginal=f["nll"], n_par=f["k"], AIC=2 * f["nll"] + 2 * f["k"])
    if "m" in f:
        row.update({f"sigma_median_{g}": np.exp(m) for g, m in f["m"].items()})
    else:
        row.update(a=f["a"], b=f["b"])
    fits.append(row)
F = pd.DataFrame(fits); F.to_csv(f"{OUT}/hb_hyperparameters.tsv", sep="\t", index=False)
print(F.round(3).to_string(index=False))
# raw relation between acute and chronic shape (chemicals with >= 5 species in both)
both = [c for c in AC5 if c in CH and len(CH[c][0]) >= 5]
ra = np.array([[np.log(AC5[c][0].std(ddof=1)), np.log(CH[c][0].std(ddof=1))] for c in both])
print(f"acute vs chronic log sd, chemicals with >=5 species in both: n={len(both)}, r={np.corrcoef(ra.T)[0, 1]:.2f}")

# ------------------------------------------------------------------ 2. validation by subsampling
freq = J[J.endpoint == "acute"].species_name.value_counts()     # how often a species is tested = 'standard' species


def loco(c, endpoint):
    """EB priors fitted without chemical c."""
    if endpoint == "acute":
        keys = [k for k in AC if k != c]
        p1 = fit_eb([LL_AC[k] for k in keys]); p2 = fit_eb([LL_AC[k] for k in keys], grp=[AC[k][2] for k in keys])
        return {"HB one group": (p1["m"][0], p1["s"]), "HB by MOA": (p2["m"].get(AC[c][2], p1["m"][0]), p2["s"])}
    keys = [k for k in CH if k != c]
    p1 = fit_eb([LL_CH[k] for k in keys])
    ki = [k for k in ch_inf if k != c]
    p3 = fit_eb([LL_CH[k] for k in ki], center=[ac_post_mean[k] for k in ki])
    out = {"HB chronic prior": (p1["m"][0], p1["s"])}
    if c in ac_post_mean:
        out["HB acute-informed"] = (p3["a"] + p3["b"] * ac_post_mean[c], p3["s"])
    return out


def validate(args):
    c, endpoint, ns, nrep = args
    rng = np.random.default_rng(zlib.crc32(f"{c}|{endpoint}".encode()))
    x, spn, _ = (AC if endpoint == "acute" else CH)[c]
    ref = x.mean() - Z5 * x.std(ddof=1)
    pri = loco(c, endpoint)
    rows = []
    for n in ns:
        if n >= len(x):
            continue
        subs = [("random", rng.choice(len(x), n, replace=False)) for _ in range(nrep)]
        order = np.argsort(-freq.reindex(spn).fillna(0).to_numpy(), kind="stable")
        subs.append(("standard species", order[:n]))
        for design, idx in subs:
            xs = x[idx]
            est, lo, hi = classical(xs)
            rows.append(dict(chem=c, endpoint=endpoint, n=n, design=design, method="classical", ref=ref, est=est, lo=lo, hi=hi))
            for meth, (m, s) in pri.items():
                d = hb_draws(xs, m, s, rng)
                est, lo, hi = summ(d)
                rows.append(dict(chem=c, endpoint=endpoint, n=n, design=design, method=meth, ref=ref, est=est, lo=lo, hi=hi))
            # common shape: sigma fixed at the prior median (what Equation (1) implicitly assumes)
            m0 = pri["HB by MOA" if endpoint == "acute" else "HB chronic prior"][0]
            rows.append(dict(chem=c, endpoint=endpoint, n=n, design=design, method="fixed sigma (prior median)", ref=ref,
                             est=xs.mean() - Z5 * np.exp(m0), lo=np.nan, hi=np.nan))
    return rows


VAL_AC = [c for c, v in AC.items() if len(v[0]) >= 20]
VAL_CH = [c for c, v in CH.items() if len(v[0]) >= 8]
jobs = [(c, "acute", NS, NREP) for c in VAL_AC] + [(c, "chronic", [3, 4, 5], NREP) for c in VAL_CH]
with Pool(int(os.environ.get("NPROC", 24))) as p:
    V = pd.DataFrame([r for rr in p.map(validate, jobs) for r in rr])
V["err"] = V.est - V.ref; V["width_fold"] = 10 ** (V.hi - V.lo); V["covered"] = ((V.lo <= V.ref) & (V.ref <= V.hi)).astype(float)
V.loc[V.lo.isna(), "covered"] = np.nan
V.to_csv(f"{OUT}/hb_validation_draws.tsv.gz", sep="\t", index=False)
S = V.groupby(["endpoint", "design", "n", "method"]).apply(lambda g: pd.Series(dict(
    n_chem=g.chem.nunique(), RMSE=np.sqrt(np.mean(g.err ** 2)), bias=g.err.mean(),
    within_3x=np.mean(np.abs(g.err) <= np.log10(3)), median_width_fold=g.width_fold.median(),
    coverage90=g.covered.mean()))).reset_index()
S.to_csv(f"{OUT}/hb_validation_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 220)
print(f"validation: acute chemicals with >=20 species {len(VAL_AC)}, chronic with >=8 {len(VAL_CH)}")
print(S.round(3).to_string(index=False))

# ------------------------------------------------------------------ 3. applications
rng = np.random.default_rng(2026)
MODE = {"Cu": "acute", "Zn": "acute", "Cr(VI)": "acute", "Carbaryl": "acute", "PCP": "acute",
        "Cd": "chronic", "Pb": "chronic", "Chlorpyrifos": "chronic"}
POLL = list(MODE)


def prior_for(chem, endpoint):
    if endpoint == "acute":
        return eb_ac_moa["m"][AC[chem][2] if chem in AC else "Metal"], eb_ac_moa["s"]
    if chem in ac_post_mean:
        return eb_ch_inf["a"] + eb_ch_inf["b"] * ac_post_mean[chem], eb_ch_inf["s"]
    return eb_ch["m"][0], eb_ch["s"]


# (a) fish SSDs of the eight pollutants
A = []
for chem in POLL:
    for endpoint in ("acute", "chronic"):
        x = J[(J.chem == chem) & (J.endpoint == endpoint)].l.to_numpy()
        if len(x) < 2:
            continue
        est, lo, hi = classical(x)
        m, s = prior_for(chem, endpoint)
        e2, l2, h2 = summ(hb_draws(x, m, s, rng, 20000))
        A.append(dict(chem=chem, endpoint=endpoint, used_in_manuscript=MODE[chem] == endpoint, n_fish=len(x),
                      sd_log10=x.std(ddof=1), sigma_prior_median=np.exp(m), sigma_post_median=np.exp((post_logsig(x, m, s) * GRID).sum()),
                      HC5_classical=10 ** est, lo90_classical=10 ** lo, hi90_classical=10 ** hi,
                      HC5_HB=10 ** e2, lo90_HB=10 ** l2, hi90_HB=10 ** h2,
                      width_fold_classical=10 ** (hi - lo), width_fold_HB=10 ** (h2 - l2)))
A = pd.DataFrame(A); A.to_csv(f"{OUT}/hb_fish_ssd_pollutants.tsv", sep="\t", index=False)
print(A.round(3).to_string(index=False))

# (b) fish-only SSD HC5 ratio of the key taxa (manuscript assignments), with and without surrogate error
asg = pd.read_csv(os.path.join(FA, "results", "06_wqc", "taxon_toxicity_assignment.tsv"), sep="\t")
asg = asg[asg.scenario == "primary"]
cvt = pd.read_csv(os.path.join(FA, "results", "14_eq1_validation", "surrogate_cv_summary.tsv"), sep="\t")
smv = pd.read_csv(os.path.join(FA, "results", "06_wqc", "species_mean_values.tsv"), sep="\t"); smv = smv[smv.is_fish]
nrec = smv.set_index(["chem", "species_name"]).n_records
SD_WITHIN = 0.56
cmp = pd.read_csv(os.path.join(FA, "results", "14_eq1_validation", "eq1_vs_ssd_recalculation.tsv"), sep="\t").set_index(["chem", "region"])


def tier_sd(chem, tier, src):
    if tier == "direct":
        return SD_WITHIN / np.sqrt(max(int(nrec.get((chem, src), 1)), 1))
    for scope, key in (("pollutant", chem), ("endpoint type", MODE[chem]), ("all pollutants", "all")):
        h = cvt[(cvt.scope == scope) & (cvt.chem == key) & (cvt.tier == tier)]
        if len(h) and h.n_predictions.iloc[0] >= 10:
            return float(h.rmse_log10.iloc[0])
    return float(cvt[(cvt.scope == "all pollutants") & (cvt.tier == tier)].rmse_log10.iloc[0])


B = []
for (chem, reg), g in asg.groupby(["chem", "region"]):
    endpoint = MODE[chem]
    xf = J[(J.chem == chem) & (J.endpoint == endpoint)].l.to_numpy()
    xk = np.log10(g.value.to_numpy())
    m, s = prior_for(chem, endpoint)
    den = hb_draws(xf, m, s, rng, 20000)
    num = hb_draws(xk, m, s, rng, 20000)
    r_hb = num - den
    # surrogate error: each source-species set receives one draw
    src = g.source_species.fillna("all").to_numpy(); us = sorted(set(src)); D = 4000
    sds = np.array([tier_sd(chem, t, s_) for t, s_ in zip(g.evidence, src)])
    eps = rng.normal(size=(D, len(us)))[:, [us.index(x) for x in src]] * sds
    num2 = np.array([hb_draws(xk + e, m, s, rng, 5)[0] for e in eps])
    r2 = num2 - den[:D]
    cl = cmp.loc[(chem, reg)]
    B.append(dict(chem=chem, region=reg, n_key=len(xk), n_distinct_values=len(np.unique(np.round(xk, 9))),
                  eq1_ratio=cl.eq1_ratio, classical_fish_only_hc5_ratio=cl.fish_only_ssd_hc5_ratio,
                  HB_hc5_ratio=10 ** np.median(r_hb), HB_lo90=10 ** np.quantile(r_hb, .05), HB_hi90=10 ** np.quantile(r_hb, .95),
                  HB_surrogate_hc5_ratio=10 ** np.median(r2), HB_surrogate_lo90=10 ** np.quantile(r2, .05),
                  HB_surrogate_hi90=10 ** np.quantile(r2, .95), sd_key_log10=xk.std(ddof=1),
                  sigma_key_post_median=np.exp((post_logsig(xk, m, s) * GRID).sum())))
B = pd.DataFrame(B); B.to_csv(f"{OUT}/hb_key_taxa_hc5_ratio.tsv", sep="\t", index=False)
le = np.log10(B.eq1_ratio)
for col in ("classical_fish_only_hc5_ratio", "HB_hc5_ratio", "HB_surrogate_hc5_ratio"):
    lv = np.log10(B[col])
    print(f"{col}: r(log) with Eq.1 = {np.corrcoef(le, lv)[0, 1]:.2f}; same side of 1 as Eq.1 {int(((le > 0) == (lv > 0)).sum())}/32; "
          f"median |log10(ratio/Eq1)| {np.median(np.abs(lv - le)):.2f}")
print("HB intervals excluding 1 (SSD only / with surrogate error):",
      int(((B.HB_lo90 > 1) | (B.HB_hi90 < 1)).sum()), int(((B.HB_surrogate_lo90 > 1) | (B.HB_surrogate_hi90 < 1)).sum()))
print(B.round(2).to_string(index=False))

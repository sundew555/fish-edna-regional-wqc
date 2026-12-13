#!/usr/bin/env python3
"""Sb and As(V): fish-adjusted values from the national criteria datasets (MEE, 2026) (revision analysis).

The national criteria for Sb and As(V) (MEE, 2026) were derived under HJ 831-2022 from datasets that include
species resident in China (e.g. Pseudorasbora parva, Oryzias sinensis, Rhodeus). The species tables of the two
technical reports (pdftotext -layout of the official PDFs) are read, the published HC5 values are reproduced with
the model chosen in each report, and Equation (1) is applied with the fish of each dataset:

  adjusted value = national criterion x GM(values assigned to the regional key taxa) / GM(all fish in the dataset)

Assignment follows the hierarchy of the main analysis (direct -> congeneric -> same family -> same order ->
all-fish mean of the dataset). Uncertainty: Monte Carlo (10,000 draws) with the tier errors of the
cross-validation of 14_eq1_validation.py (all pollutants) and, for direct values (one value per species in these
datasets), the between-test SD of one record from 25_multi_pollutant_screen.py; 90 % interval.
Check: the multi-taxon SSD refitted after replacing the fish of the dataset with the key-taxa values (as in
14_eq1_validation.py, E2), HC5 ratio to the national HC5; and the rank of the most sensitive fish in the dataset.
Input : data/mee_wqc_reports/tech_report_{Sb,AsV}_2026.txt
Output: results/26_sb_asv/*.tsv
"""
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
D = "data/mee_wqc_reports"
OUT = "results/26_sb_asv"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2026)
NMC = 10000
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]

# pollutant, duration, report, caption, SSD model chosen in the report, published HC5, assessment factor, criterion
SETS = [("Sb", "short-term", "Sb", r"表\s*15\s*同效应急性值及累积频率", "log-logistic", 969.1, 3, 323),
        ("Sb", "long-term", "Sb", r"表\s*16\s*同效应慢性值及累积频率", "logistic", 253.2, 3, 84.4),
        ("As(V)", "short-term", "AsV", r"表\s*15\s*同效应急性值及累积频率", "normal", 193.6, 2, 96.8),
        ("As(V)", "long-term", "AsV", r"表\s*16\s*同效应慢性值及累积频率", "normal", 32.4, 3, 10.8)]
FISH = {  # name in the report: (species, genus, family, order) with NCBI family names as in the eDNA annotation
    "高体鳑鲏": ("Rhodeus ocellatus", "Rhodeus", "Acheilognathidae", "Cypriniformes"),
    "中华鳑鲏": ("Rhodeus sinensis", "Rhodeus", "Acheilognathidae", "Cypriniformes"),
    "鲤": ("Cyprinus carpio", "Cyprinus", "Cyprinidae", "Cypriniformes"),
    "鲫": ("Carassius auratus", "Carassius", "Cyprinidae", "Cypriniformes"),
    "泥鳅": ("Misgurnus anguillicaudatus", "Misgurnus", "Cobitidae", "Cypriniformes"),
    "麦穗鱼": ("Pseudorasbora parva", "Pseudorasbora", "Gobionidae", "Cypriniformes"),
    "斑点叉尾鮰": ("Ictalurus punctatus", "Ictalurus", "Ictaluridae", "Siluriformes"),
    "虹鳟": ("Oncorhynchus mykiss", "Oncorhynchus", "Salmonidae", "Salmoniformes"),
    "红大麻哈鱼": ("Oncorhynchus nerka", "Oncorhynchus", "Salmonidae", "Salmoniformes"),
    "北极茴鱼": ("Thymallus arcticus", "Thymallus", "Salmonidae", "Salmoniformes"),
    "日本青鳉": ("Oryzias latipes", "Oryzias", "Adrianichthyidae", "Beloniformes"),
    "中华青鳉": ("Oryzias sinensis", "Oryzias", "Adrianichthyidae", "Beloniformes"),
}


def read_table(fn, caption):
    L = open(os.path.join(D, fn), encoding="utf-8").read().split("\n")
    st = [i for i, l in enumerate(L) if re.search(r"^\s*" + caption + r"\s*$", l)]
    assert len(st) == 1, (fn, caption, st)
    rows, i = [], st[0] + 1
    while i < len(L) and not re.match(r"^\s*表\s*\d+", L[i]) and not re.match(r"^\s*5\.\d", L[i]):
        m = re.match(r"^\s*\d+\s+([一-鿿]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+\d+\s+[\d.]+\s*$", L[i])
        if m:
            rows.append((m.group(1), float(m.group(2)), float(m.group(3)), int(m.group(4))))
        i += 1
    d = pd.DataFrame(rows, columns=["name_cn", "value_ugL", "log10_ugL", "rank"])
    assert list(d["rank"]) == list(range(1, len(d) + 1)), (fn, caption)
    return d


def hc5(lg, model):
    """HC5 (ug/L) with the estimator that reproduces the published values (Table: hc5_reproduction):
    normal = mean and SD (n - 1) of log10 values; logistic = maximum likelihood on log10 values;
    log-logistic = maximum likelihood on ln(log10 values)."""
    x = np.asarray(lg, float)
    if model == "normal":
        return 10 ** float(x.mean() + stats.norm.ppf(0.05) * x.std(ddof=1))
    if model == "logistic":
        return 10 ** float(stats.logistic.ppf(0.05, *stats.logistic.fit(x)))
    if model == "log-logistic":
        return 10 ** float(np.exp(stats.logistic.ppf(0.05, *stats.logistic.fit(np.log(x)))))
    raise ValueError(model)


# surrogate errors
cv = pd.read_csv("results/14_eq1_validation/surrogate_cv_summary.tsv", sep="\t")
cv = cv[cv.scope == "all pollutants"].set_index("tier").rmse_log10.to_dict()
sdw = pd.read_csv("results/25_multi_pollutant/surrogate_cv_summary.tsv", sep="\t").set_index("tier").rmse_log10
SD = dict(cv, direct=float(sdw["direct (between-test SD of one record)"]))

rep = pd.read_csv("results/05_representative/representative_taxa.tsv", sep="\t")
KEY = {g: list(x.taxon) for g, x in rep.groupby("region")}
units = pd.read_csv("results/02_annotation/asv_taxonomy.tsv", sep="\t").drop_duplicates("taxon") \
    .set_index("taxon")[["level", "genus", "family", "order"]]

data, repro, rows, asg = [], [], [], []
for chem, dur, tag, cap, model, hc5_pub, af, crit in SETS:
    d = read_table(f"tech_report_{tag}_2026.txt", cap)
    tx = d.name_cn.map(FISH)
    d["is_fish"] = tx.notna()
    for j, col in enumerate(["species", "genus", "family", "order"]):
        d[col] = tx.map(lambda t: t[j] if isinstance(t, tuple) else "")
    d.insert(0, "duration", dur); d.insert(0, "pollutant", chem)
    data.append(d)
    h = hc5(d.log10_ugL, model)
    repro.append(dict(pollutant=chem, duration=dur, model=model, n_species=len(d), n_fish=int(d.is_fish.sum()),
                      HC5_published=hc5_pub, HC5_reproduced=h, assessment_factor=af, criterion_ugL=crit,
                      most_sensitive_fish_rank=int(d[d.is_fish]["rank"].min()),
                      fish_in_lowest_tenth=int((d[d.is_fish]["rank"] <= np.ceil(len(d) / 10)).sum())))
    f = d[d.is_fish]
    lall = float(f.log10_ugL.mean())
    for reg in REGIONS:
        a = []
        for t in KEY[reg]:
            level, genus, family, order = units.loc[t]
            out = None
            if level == "species" and (f.species == t).any():
                out = ("direct", f[f.species == t])
            for tier, col, val in (("congeneric", "genus", genus), ("same-family", "family", family),
                                   ("same-order", "order", order)):
                if out is None and (f[col] == val).any():
                    out = (tier, f[f[col] == val])
            if out is None:
                out = ("all-fish", f)
            src = tuple(sorted(out[1].species))
            a.append((t, out[0], float(out[1].log10_ugL.mean()), src))
            asg.append(dict(pollutant=chem, duration=dur, region=reg, key_taxon=t, tier=out[0],
                            value_ugL=10 ** a[-1][2], source_species="; ".join(src)))
        tiers = [x[1] for x in a]
        lv = np.array([x[2] for x in a])
        srcs = [x[3] for x in a]
        uniq = {s_: i for i, s_ in enumerate(dict.fromkeys(srcs))}
        idx = np.array([uniq[s_] for s_ in srcs])
        usg = np.array([SD[tiers[np.where(idx == i)[0][0]]] for i in range(len(uniq))])
        sim = 10 ** ((lv[None, :] + (rng.normal(0, 1, (NMC, len(uniq))) * usg)[:, idx]).mean(axis=1) - lall)
        lo, hi = np.percentile(sim, [5, 95])
        ratio = 10 ** (lv.mean() - lall)
        dc = sum(x in ("direct", "congeneric") for x in tiers) / len(tiers)
        # check: multi-taxon SSD with the dataset fish replaced by the key-taxa values
        sub = np.concatenate([d[~d.is_fish].log10_ugL.values, lv])
        rows.append(dict(pollutant=chem, duration=dur, region=reg, n_key_taxa=len(a),
                         **{f"n_{l}": tiers.count(l) for l in ["direct", "congeneric", "same-family", "same-order", "all-fish"]},
                         evidence_grade="A" if dc >= 0.5 else "B" if dc > 0 else "C", national_criterion_ugL=crit,
                         ratio=ratio, ratio_p5=lo, ratio_p95=hi, excludes_1=bool(lo > 1 or hi < 1),
                         adjusted_value_ugL=crit * ratio, adjusted_p5=crit * lo, adjusted_p95=crit * hi,
                         HC5_ratio_fish_replaced=hc5(sub, model) / h))
pd.concat(data).to_csv(f"{OUT}/national_datasets.tsv", sep="\t", index=False)
repro = pd.DataFrame(repro); repro.to_csv(f"{OUT}/hc5_reproduction.tsv", sep="\t", index=False)
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/adjusted_values.tsv", sep="\t", index=False)
pd.DataFrame(asg).to_csv(f"{OUT}/assignments.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
print(repro.round(2).to_string(index=False))
print(res[["pollutant", "duration", "region", "n_direct", "n_congeneric", "n_same-family", "n_same-order", "n_all-fish",
           "evidence_grade", "ratio", "ratio_p5", "ratio_p95", "adjusted_value_ugL", "HC5_ratio_fish_replaced"]].round(2).to_string(index=False))

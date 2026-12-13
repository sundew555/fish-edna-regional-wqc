#!/usr/bin/env python3
"""Acute + chronic fish cells for the hierarchical SSDs of Supplementary Text S3 (02_hb_ssd.py).

Chronic: freshwater fish NOEC / LOEC / MATC, effects MOR / GRO / REP / DVP / POP, exposure >= 21 d
(the chronic rule of scripts/06_toxicity_wqc.py), from the full ECOTOX release; concentration handling as in
scripts/25_multi_pollutant_screen.py. The eight manuscript pollutants are taken from the cleaning of
06_toxicity_wqc.py (metal-ion basis), with both the acute rule (fish 48-96 h LC50, mortality) and the chronic rule,
so that every pollutant has an acute and a chronic task. Pollutant CAS numbers are dropped from the CAS-level data,
as in phylo_model/common.load_cells.

Outputs (out/): cells_joint.tsv (chem, species_name, endpoint acute|chronic, l = log10 ug/L, n_rec, n_ref, moa),
chronic_records.tsv, summary printed."""
import os, sys, io, contextlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); FA = os.path.dirname(HERE)
PM = os.path.join(FA, "phylo_model"); sys.path.insert(0, PM)
from common import load_cells, pollutant_cas, METAL_GRP
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
ECO = os.path.join(FA, "data", "ecotox", "ecotox_ascii_09_15_2026")
SYN = {"Pelteobagrus fulvidraco": "Tachysurus fulvidraco", "Ophiocephalus punctatus": "Channa punctata"}
CHRONIC_EP, CHRONIC_EFF = {"NOEC", "LOEC", "MATC"}, {"MOR", "GRO", "REP", "DVP", "POP"}
gm_log = lambda x: float(np.log10(np.asarray(x, float)).mean())

# ------------------------------------------------------------------ 1. CAS-level chronic fish records (full ECOTOX)
sp = pd.read_csv(f"{ECO}/validation/species.txt", sep="|", dtype=str,
                 usecols=["species_number", "latin_name", "class", "tax_order", "family", "genus"])
t = pd.read_csv(f"{ECO}/tests.txt", sep="|", dtype=str,
                usecols=["test_id", "test_cas", "species_number", "media_type", "reference_number"])
fishsp = sp[sp["class"].isin(["Actinopterygii", "Teleostei"])].species_number
t = t[t.species_number.isin(fishsp) & t.media_type.str.startswith("FW", na=False)]
r = pd.read_csv(f"{ECO}/results.txt", sep="|", dtype=str,
                usecols=["test_id", "obs_duration_mean", "obs_duration_unit", "endpoint", "effect",
                         "conc1_type", "conc1_mean_op", "conc1_mean", "conc1_unit"])
r = r[r.test_id.isin(t.test_id)]
r["endpoint"] = r.endpoint.str.replace(r"[/*]", "", regex=True).str.strip()
r["effect"] = r.effect.str.replace(r"[/~*]", "", regex=True).str.strip()
r = r[r.endpoint.isin(CHRONIC_EP) & r.effect.isin(CHRONIC_EFF)]
r = r[r.conc1_mean_op.isna() | r.conc1_mean_op.isin(["=", "~"])]
r["dur_h"] = pd.to_numeric(r.obs_duration_mean, errors="coerce") * r.obs_duration_unit.map({"h": 1, "d": 24, "wk": 168, "mo": 720})
r = r[(r.dur_h >= 21 * 24) & (r.conc1_type != "F")]
UNIT = {"ug/L": 1, "mg/L": 1e3, "ng/L": 1e-3, "g/L": 1e6, "ppm": 1e3, "ppb": 1, "mg/dm3": 1e3,
        "AI ug/L": 1, "AI mg/L": 1e3, "AI ng/L": 1e-3, "AI ppm": 1e3, "AI ppb": 1,
        "ai ug/L": 1, "ai mg/L": 1e3, "ae ug/L": 1, "ae mg/L": 1e3, "ug/l": 1, "mg/l": 1e3}
v = pd.to_numeric(r.conc1_mean.str.replace(r"[^0-9.eE+-]", "", regex=True), errors="coerce")
r["ugL"] = v * r.conc1_unit.map(UNIT)
r = r[r.ugL > 0]
d = r.merge(t, on="test_id").merge(sp, on="species_number")
d["species_name"] = d.latin_name.str.replace(r"\s+(var\.|ssp\.|subsp\.)\s+.*$", "", regex=True).replace(SYN)
d = d[d.species_name.str.match(r"^[A-Z][a-z]+ [a-z][a-z\-]+$")]
d["cas"] = d.test_cas.astype(str)
allp = set().union(*pollutant_cas().values())
d = d[~d.cas.isin(allp)]
d[["cas", "species_name", "endpoint", "effect", "dur_h", "ugL", "reference_number"]].to_csv(
    f"{OUT}/chronic_records.tsv", sep="\t", index=False)
chr_cas = d.groupby(["cas", "species_name"]).agg(l=("ugL", gm_log), n_rec=("ugL", "size"),
                                                 n_ref=("reference_number", "nunique")).reset_index()
chr_cas = chr_cas.rename(columns={"cas": "chem"}).assign(endpoint="chronic")

# ------------------------------------------------------------------ 2. the eight pollutants, acute and chronic, via 06's cleaning
S06 = os.path.join(FA, "scripts", "06_toxicity_wqc.py")
src = open(S06, encoding="utf-8").read()
src = src[:src.index("keep = []")]
g = {"__file__": S06, "__name__": "x"}; cwd = os.getcwd()
with contextlib.redirect_stdout(io.StringIO()):
    exec(src, g)
os.chdir(cwd)
e = g["d"]; e = e[e.is_fish].copy()
ac = e[e.endpoint.eq("LC50") & e.effect.eq("MOR") & e.dur_h.between(48, 96)]
ch = e[e.endpoint.isin(CHRONIC_EP) & e.effect.isin(CHRONIC_EFF) & (e.dur_h >= 21 * 24)]
rows = []
for lab, s in (("acute", ac), ("chronic", ch)):
    s = s.rename(columns={"latin_name": "species_name"}).copy()
    s["species_name"] = s.species_name.astype(str).str.replace(r"\s+(var\.|ssp\.|subsp\.)\s+.*$", "", regex=True).replace(SYN)
    s = s[s.species_name.str.match(r"^[A-Z][a-z]+ [a-z][a-z\-]+$")]
    refcol = "reference_number" if "reference_number" in s else "test_id"
    c = s.groupby(["chem", "species_name"]).agg(l=("ugL", gm_log), n_rec=("ugL", "size"), n_ref=(refcol, "nunique")).reset_index()
    rows.append(c.assign(endpoint=lab))
poll = pd.concat(rows, ignore_index=True)
# check against the manuscript's species mean values (fish)
smv = pd.read_csv(os.path.join(FA, "results", "06_wqc", "species_mean_values.tsv"), sep="\t"); smv = smv[smv.is_fish]
MODE = {"Cu": "acute", "Zn": "acute", "Cr(VI)": "acute", "Carbaryl": "acute", "PCP": "acute",
        "Cd": "chronic", "Pb": "chronic", "Chlorpyrifos": "chronic"}
chk = poll.merge(smv.assign(endpoint=smv.chem.map(MODE), l_ms=np.log10(smv.SMV))[["chem", "species_name", "endpoint", "l_ms"]],
                 on=["chem", "species_name", "endpoint"], how="right")
print("manuscript SMVs reproduced:", int((np.abs(chk.l - chk.l_ms) < 1e-9).sum()), "of", len(chk),
      "| max abs diff", float(np.nanmax(np.abs(chk.l - chk.l_ms))))

# ------------------------------------------------------------------ 3. acute CAS cells (phylo_model) + MOA
acute_cas = load_cells(raw=True)
acute_cas = acute_cas[~acute_cas.chem.isin(allp)][["chem", "species_name", "l", "n_rec", "n_ref"]].assign(endpoint="acute")
J = pd.concat([acute_cas, chr_cas, poll], ignore_index=True)
POLL_MOA = {"Cu": "Metal", "Zn": "Metal", "Cd": "Metal", "Pb": "Metal", "Cr(VI)": "Metal",
            "Carbaryl": "AChE inhibition", "Chlorpyrifos": "AChE inhibition", "PCP": "Electron transport inhibition"}
wi = pd.read_excel(os.path.join(FA, "data", "web_ice_v4", "Chemicals_for_Aquatics.xlsx"))
wmoa = wi.drop_duplicates("CAS").assign(cas=lambda x: x.CAS.astype(str)).set_index("cas")["Broad MOA"]
eco = pd.read_csv(f"{ECO}/validation/chemicals.txt", sep="|", dtype=str).set_index("cas_number")
OK = ("Narcosis", "AChE inhibition", "Neurotoxicity", "Reactivity", "Electron transport inhibition",
      "Iono/Osmoregulatory/Circulatory impairment")


def moa(c):
    if c in POLL_MOA:
        return POLL_MOA[c]
    m = wmoa.get(c)
    if isinstance(m, str) and m in OK:
        return "Metal" if m.startswith("Iono") else m
    grp = str(eco.ecotox_group.get(c, "")).split(";")[0].strip()
    return "Metal" if grp in METAL_GRP else None


J["moa"] = J.chem.map(moa)
J["chemical_name"] = J.chem.map(eco.chemical_name).fillna(J.chem)
J.to_csv(f"{OUT}/cells_joint.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ 4. summary
tree = pd.read_csv(os.path.join(PM, "out", "dist_tree.tsv"), sep="\t", index_col=0, nrows=0).columns
for lab, s in J.groupby("endpoint"):
    ns = s.groupby("chem").species_name.nunique()
    print(f"{lab}: cells {len(s)}, chemicals {len(ns)}, >=2 sp {int((ns >= 2).sum())}, species {s.species_name.nunique()}, "
          f"on tree {s.species_name.isin(tree).mean():.3f} of cells")
ch_ = J[J.endpoint == "chronic"]
both = J.pivot_table(index=["chem", "species_name"], columns="endpoint", values="l").dropna()
print("species x chemical cells with both acute and chronic:", len(both),
      "| log10 ACR median %.2f, IQR %.2f-%.2f" % tuple(np.quantile(both.acute - both.chronic, [.5, .25, .75])))
print(J[J.chem.isin(POLL_MOA)].groupby(["chem", "endpoint"]).species_name.nunique().unstack())
miss = ch_[~ch_.species_name.isin(tree)].species_name.value_counts()
print("chronic species not on tree:", len(miss), "cells", int(miss.sum()))

#!/usr/bin/env python3
"""Fish freshwater 48-96 h LC50 records (same filters as scripts/25_multi_pollutant_screen.py) + Web-ICE v4 fish data.
Outputs (out/): records.tsv (one row per ECOTOX result), cells.tsv (species x chemical log10 geometric means),
webice_cells.tsv, chem_moa.tsv"""
import os, io, contextlib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); FA = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
S25 = os.path.join(FA, "scripts", "25_multi_pollutant_screen.py")
src = open(S25, encoding="utf8").read()
src = src[:src.index("smv = d.groupby")]
src = src.replace('usecols=["test_id", "test_cas", "species_number", "media_type"]',
                  'usecols=["test_id", "test_cas", "species_number", "media_type", "reference_number", "organism_lifestage"]')
src = src.replace('OUT = "results/25_multi_pollutant" + os.environ.get("MP_TAG", "")', f'OUT = "{OUT}/_tmp25"')
g = {"__file__": S25, "__name__": "x"}
cwd = os.getcwd()
with contextlib.redirect_stdout(io.StringIO()): exec(src, g)
os.chdir(cwd)
d = g["d"].copy(); d["l"] = np.log10(d.ugL)
names = g["chem_names"]
d["chemical"] = d.cas.map(names)
d = d[["cas", "chemical", "species_name", "genus", "family", "order", "reference_number", "dur", "organism_lifestage", "l"]]
d.to_csv(f"{OUT}/records.tsv", sep="\t", index=False)
cells = d.groupby(["cas", "species_name"]).agg(l=("l", "mean"), n_rec=("l", "size"),
                                                n_ref=("reference_number", "nunique"), sd=("l", "std")).reset_index()
cells.to_csv(f"{OUT}/cells.tsv", sep="\t", index=False)
# MOA: Web-ICE classification where available, else ECOTOX group
wi = pd.read_excel(os.path.join(FA, "data", "web_ice_v4", "Chemicals_for_Aquatics.xlsx"))
moa = wi.drop_duplicates("CAS").assign(cas=lambda x: x.CAS.astype(str)).set_index("cas")[["Broad MOA", "Specific MOA"]]
eco = pd.read_csv(os.path.join(FA, "data", "ecotox", "ecotox_ascii_09_15_2026", "validation", "chemicals.txt"), sep="|", dtype=str).set_index("cas_number")
cm = pd.DataFrame({"cas": cells.cas.unique()})
cm["chemical"] = cm.cas.map(names)
cm["moa_broad"] = cm.cas.map(moa["Broad MOA"])
cm["moa_specific"] = cm.cas.map(moa["Specific MOA"])
grp = cm.cas.map(eco.ecotox_group).fillna("").str.split(";").str[0].str.strip()
cm["moa_class"] = cm.moa_broad.fillna("grp:" + grp.replace("", "Other"))
cm.to_csv(f"{OUT}/chem_moa.tsv", sep="\t", index=False)
w = pd.read_csv(os.path.join(FA, "exploration_noise_20261210", "ice_fish.tsv"), sep="\t", dtype={"cas": str})
w.rename(columns={"species": "species_name"}).to_csv(f"{OUT}/webice_cells.tsv", sep="\t", index=False)
nsp = cells.groupby("cas").size()
print(f"records {len(d)}, refs {d.reference_number.nunique()}, cells {len(cells)}, species {cells.species_name.nunique()}, chemicals {len(nsp)}, chemicals>=2sp {int((nsp>=2).sum())} cells in those {int(cells.cas.isin(nsp[nsp>=2].index).sum())}")
print(cm.moa_class.value_counts().head(15))

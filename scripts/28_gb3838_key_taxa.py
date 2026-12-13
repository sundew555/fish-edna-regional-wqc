#!/usr/bin/env python3
"""Measured acute values of the key taxa set beside the GB 3838-2002 limits (revision; Supplementary Text S8).

For every pollutant with a limit in Table 1 (Class III) or Table 3 of GB 3838-2002, the 48-96 h LC50 records of
freshwater fish in ECOTOX (as in 25_multi_pollutant_screen.py, but with tests coded "FW" or "FW/") and the verified
literature values (data/literature_toxicity/verified_values.tsv) are averaged by study and then by key taxon
(species-level taxa: the species; genus-level taxa: all tested congeners). No surrogate is used.
ratio = mean LC50 of the key taxon / limit. Ammonia is treated in 09_ammonia_rq.py and is not included.
Output: results/28_gb3838_key_taxa/key_taxa_vs_gb3838.tsv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
ECO = "data/ecotox/ecotox_ascii_09_15_2026"
OUT = "results/28_gb3838_key_taxa"
os.makedirs(OUT, exist_ok=True)
# CAS numbers pooled into one entry (salts of one metal in one oxidation state, isomer mixtures) and single substances
EL = {"Cu": ["7440508", "7758987", "7447394", "7758998", "10125130", "3251238", "142712"], "Zn": ["7440666", "7646857", "7733020", "7446200", "10196186", "7779886", "557346"],
      "Cd": ["7440439", "10108642", "10124364", "7790785", "10022681", "10325947", "543908"], "Pb": ["7439921", "10099748", "301042", "6080564", "7758954"],
      "Cr(VI)": ["18540299", "7778509", "7789006", "10588019", "7775113", "1333820", "7789095", "7789120"], "Hg(II)": ["7439976", "7487947", "1600277", "10045940"],
      "Ni": ["7440020", "7718549", "7786814", "13138459", "10101970"], "Ag": ["7440224", "7761888"], "PCP": ["87865", "131522"], "As(III)": ["1327533", "7784465", "13464374"],
      "As(V)": ["7778430", "13464385", "13464382", "7631892", "10048950", "7778394"], "Se(IV)": ["10102188", "7446084", "15498870", "7783008"], "Se(VI)": ["13410010"],
      "Cyanide": ["143339", "151508", "57125"], "Tl": ["10102451", "7446186", "7440280"], "V": ["13718268", "1314621"], "Co": ["7646799", "10141056", "10124433"],
      "Active chlorine": ["7681529", "7778543", "7782505", "13840330"], "B": ["10043353", "1330434"], "Be": ["13510491"], "Sb(III)": ["10025919", "28300745"],
      "Demeton": ["8065483", "126750", "298033"], "Xylene": ["1330207", "95476", "108383", "106423"], "Trichlorobenzene": ["120821", "87616", "108703", "12002481"],
      "Tetrachlorobenzene": ["95943", "634662", "634902"], "Dinitrobenzene": ["528290", "99650", "100254"], "Nitrochlorobenzene": ["88733", "121733", "100005"],
      "Hydrazine": ["302012", "7803578", "10217524"], "Methylmercury": ["22967926", "115093"], "PCBs": ["1336363", "53469219", "11097691", "11096825", "12672296", "12674112"],
      "Fluoride": ["7681494", "16984488"], "LAS": ["25155300", "27176870", "68411303", "42615292"], "Butyl xanthate": ["141333", "110509", "871585"]}
SINGLE = {"67663": "Chloroform", "56235": "Carbon tetrachloride", "75252": "Bromoform", "75092": "Dichloromethane", "107062": "1,2-Dichloroethane", "106898": "Epichlorohydrin",
          "75014": "Vinyl chloride", "75354": "1,1-Dichloroethylene", "540590": "1,2-Dichloroethylene", "79016": "Trichloroethylene", "127184": "Tetrachloroethylene", "126998": "Chloroprene",
          "87683": "Hexachlorobutadiene", "100425": "Styrene", "50000": "Formaldehyde", "75070": "Acetaldehyde", "107028": "Acrolein", "75876": "Chloral", "71432": "Benzene",
          "108883": "Toluene", "100414": "Ethylbenzene", "98828": "Cumene", "108907": "Chlorobenzene", "95501": "1,2-Dichlorobenzene", "106467": "1,4-Dichlorobenzene",
          "118741": "Hexachlorobenzene", "98953": "Nitrobenzene", "121142": "2,4-Dinitrotoluene", "118967": "2,4,6-Trinitrotoluene", "97007": "2,4-Dinitrochlorobenzene",
          "120832": "2,4-Dichlorophenol", "88062": "2,4,6-Trichlorophenol", "62533": "Aniline", "92875": "Benzidine", "79061": "Acrylamide", "107131": "Acrylonitrile",
          "84742": "Dibutyl phthalate", "117817": "DEHP", "78002": "Tetraethyl lead", "110861": "Pyridine", "8006642": "Turpentine", "88891": "Picric acid", "50293": "DDT",
          "58899": "Lindane", "1024573": "Heptachlor epoxide", "56382": "Parathion", "298000": "Methyl parathion", "121755": "Malathion", "60515": "Dimethoate", "62737": "Dichlorvos",
          "52686": "Trichlorfon", "1897456": "Chlorothalonil", "63252": "Carbaryl", "52918635": "Deltamethrin", "1912249": "Atrazine", "50328": "Benzo[a]pyrene",
          "7723140": "Yellow phosphorus", "108952": "Phenol", "2921882": "Chlorpyrifos (criteria of Ding et al.)"}
# limits in ug/L: Table 1, Class III; Table 3, limits for centralized drinking-water sources
GB = {"Cu": 1000, "Zn": 1000, "Fluoride": 1000, "Se(IV)": 10, "As(III)": 50, "As(V)": 50, "Hg(II)": 0.1, "Cd": 5, "Cr(VI)": 50, "Pb": 50, "Cyanide": 200, "Phenol": 5, "LAS": 200,
      
      "Chloroform": 60, "Carbon tetrachloride": 2, "Bromoform": 100, "Dichloromethane": 20, "1,2-Dichloroethane": 30, "Epichlorohydrin": 20, "Vinyl chloride": 5, "1,1-Dichloroethylene": 30,
      "1,2-Dichloroethylene": 50, "Trichloroethylene": 70, "Tetrachloroethylene": 40, "Chloroprene": 2, "Hexachlorobutadiene": 0.6, "Styrene": 20, "Formaldehyde": 900, "Acetaldehyde": 50,
      "Acrolein": 100, "Chloral": 10, "Benzene": 10, "Toluene": 700, "Ethylbenzene": 300, "Xylene": 500, "Cumene": 250, "Chlorobenzene": 300, "1,2-Dichlorobenzene": 1000,
      "1,4-Dichlorobenzene": 300, "Trichlorobenzene": 20, "Tetrachlorobenzene": 20, "Hexachlorobenzene": 50, "Nitrobenzene": 17, "Dinitrobenzene": 500, "2,4-Dinitrotoluene": 0.3,
      "2,4,6-Trinitrotoluene": 500, "Nitrochlorobenzene": 50, "2,4-Dinitrochlorobenzene": 500, "2,4-Dichlorophenol": 93, "2,4,6-Trichlorophenol": 200, "PCP": 9, "Aniline": 100,
      "Benzidine": 0.2, "Acrylamide": 0.5, "Acrylonitrile": 100, "Dibutyl phthalate": 3, "DEHP": 8, "Hydrazine": 10, "Tetraethyl lead": 0.1, "Pyridine": 200, "Turpentine": 200,
      "Picric acid": 500, "Butyl xanthate": 5, "Active chlorine": 10, "DDT": 1, "Lindane": 2, "Heptachlor epoxide": 0.2, "Parathion": 3, "Methyl parathion": 2, "Malathion": 50,
      "Dimethoate": 80, "Dichlorvos": 50, "Trichlorfon": 50, "Demeton": 30, "Chlorothalonil": 10, "Carbaryl": 50, "Deltamethrin": 20, "Atrazine": 3, "Benzo[a]pyrene": 0.0028,
      "Methylmercury": 0.001, "PCBs": 0.02, "Yellow phosphorus": 3, "Co": 1000, "Be": 2, "B": 500, "Sb(III)": 5, "Ni": 20, "V": 50, "Tl": 0.1}
TABLE1 = {"Cu", "Zn", "Fluoride", "Se(IV)", "As(III)", "As(V)", "Hg(II)", "Cd", "Cr(VI)", "Pb", "Cyanide", "Phenol", "LAS"}
inv = {v: k for k, vs in EL.items() for v in vs if k in GB}
inv.update({c: n for c, n in SINGLE.items() if n in GB})

sp = pd.read_csv(f"{ECO}/validation/species.txt", sep="|", dtype=str, usecols=["species_number", "latin_name", "class"])
t = pd.read_csv(f"{ECO}/tests.txt", sep="|", dtype=str,
                usecols=["test_id", "test_cas", "species_number", "media_type", "reference_number"])
fishsp = sp[sp["class"].isin(["Actinopterygii", "Teleostei"])].species_number
t = t[t.species_number.isin(fishsp) & t.media_type.str.startswith("FW", na=False) & t.test_cas.isin(inv)]
r = pd.read_csv(f"{ECO}/results.txt", sep="|", dtype=str,
                usecols=["test_id", "obs_duration_mean", "obs_duration_unit", "endpoint", "effect",
                         "conc1_type", "conc1_mean_op", "conc1_mean", "conc1_unit"])
r = r[r.test_id.isin(t.test_id)]
r = r[(r.endpoint.str.replace(r"[/*]", "", regex=True) == "LC50") & (r.effect.str.replace(r"[/~*]", "", regex=True) == "MOR")]
r = r[r.conc1_mean_op.isna() | r.conc1_mean_op.isin(["=", "~"])]
r["dur"] = pd.to_numeric(r.obs_duration_mean, errors="coerce") * r.obs_duration_unit.map({"h": 1, "d": 24})
r = r[r.dur.between(48, 96) & (r.conc1_type != "F")]
UNIT = {"ug/L": 1, "mg/L": 1e3, "ng/L": 1e-3, "g/L": 1e6, "ppm": 1e3, "ppb": 1, "mg/dm3": 1e3,
        "AI ug/L": 1, "AI mg/L": 1e3, "AI ng/L": 1e-3, "AI ppm": 1e3, "AI ppb": 1,
        "ai ug/L": 1, "ai mg/L": 1e3, "ae ug/L": 1, "ae mg/L": 1e3, "ug/l": 1, "mg/l": 1e3}
r["ugL"] = pd.to_numeric(r.conc1_mean.str.replace(r"[^0-9.eE+-]", "", regex=True), errors="coerce") * r.conc1_unit.map(UNIT)
r = r[r.ugL > 0]
d = r.merge(t, on="test_id").merge(sp, on="species_number")
d["species_name"] = d.latin_name.str.replace(r"\s+(var\.|ssp\.|subsp\.)\s+.*$", "", regex=True)
d["species_name"] = d.species_name.replace({"Pelteobagrus fulvidraco": "Tachysurus fulvidraco", "Ophiocephalus punctatus": "Channa punctata",
                                            "Rhinogobius giurinus": "Rhinogobius similis"})
d = d[d.species_name.str.match(r"^[A-Z][a-z]+ [a-z][a-z\-]+$")]
d["pollutant"] = d.test_cas.map(inv)
d["source"] = "ECOTOX"
d["study"] = d.reference_number
lit = pd.read_csv("data/literature_toxicity/verified_values.tsv", sep="\t")
lit = lit[lit.chem.isin(GB)].assign(pollutant=lambda x: x.chem, source="literature", study=lambda x: "lit:" + x.reference)
d = pd.concat([d[["pollutant", "species_name", "study", "source", "ugL"]], lit[["pollutant", "species_name", "study", "source", "ugL"]]])
d["genus"] = d.species_name.str.split().str[0]
d["l"] = np.log10(d.ugL)

rep = pd.read_csv("results/05_representative/representative_taxa.tsv", sep="\t")
regions = rep.groupby("taxon").region.agg("; ".join)
st = d.groupby(["pollutant", "species_name", "genus", "study", "source"]).l.agg(["mean", "min"]).reset_index()
nfish = st.groupby("pollutant").species_name.nunique()
rows = []
for k, x in rep.drop_duplicates("taxon").set_index("taxon").iterrows():
    q = st[(st.species_name == k) if x.level == "species" else (st.genus == x.genus)]
    for c, y in q.groupby("pollutant"):
        m = 10 ** y["mean"].mean()
        rows.append(dict(pollutant=c, limit_ugL=GB[c], limit_type="Table 1, Class III" if c in TABLE1 else "Table 3",
                         key_taxon=k, regions=regions[k], tested_species="; ".join(sorted(set(y.species_name))),
                         n_studies=len(y), n_literature_studies=int((y.source == "literature").sum()),
                         mean_LC50_ugL=m, lowest_LC50_ugL=10 ** y["min"].min(), ratio_mean_LC50_to_limit=m / GB[c],
                         n_fish_species_tested=int(nfish[c])))
res = pd.DataFrame(rows).sort_values(["ratio_mean_LC50_to_limit", "pollutant"])
res.to_csv(f"{OUT}/key_taxa_vs_gb3838.tsv", sep="\t", index=False)
s = res.groupby("pollutant").ratio_mean_LC50_to_limit.min()
print(f"{len(s)} pollutants with a limit and a measured value for at least one key taxon ({len(res)} taxon-pollutant pairs)")
print(f"lowest ratio below 2: {(s < 2).sum()}; below 10: {(s < 10).sum()}; below 100: {(s < 100).sum()}")
print(res[res.ratio_mean_LC50_to_limit < 10].round(3).to_string(index=False))

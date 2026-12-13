"""Data assembly shared by the model scripts."""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); FA = os.path.dirname(HERE); OUT = os.path.join(HERE, "out")
POLL_MOA = {"Cu": "Metal", "Zn": "Metal", "Cd": "Metal", "Pb": "Metal", "Cr(VI)": "Metal",
            "Carbaryl": "AChE inhibition", "Chlorpyrifos": "AChE inhibition", "PCP": "Electron transport inhibition"}
METAL_GRP = {"Copper", "Zinc", "Mercury", "Chromium", "Arsenic", "Lead", "Cadmium", "Nickel", "Organotin", "Selenium", "Silver", "Aluminum"}


def pollutant_cas():
    src = open(os.path.join(FA, "scripts", "06_toxicity_wqc.py"), encoding="utf-8").read()
    CH = eval(src[src.index("CHEMS = {") + len("CHEMS = "): src.index("}\n", src.index("CHEMS = {")) + 1])
    return {c: {str(x) for x in v[0]} for c, v in CH.items()}


def load_cells(raw=False):
    """species x chemical log10 values: ECOTOX LC50 cells (pollutant CAS groups replaced by the manuscript's
    species mean values, fish only, as used in Equation 1)."""
    cells = pd.read_csv(f"{OUT}/cells.tsv", sep="\t", dtype={"cas": str})
    pc = pollutant_cas(); allp = set().union(*pc.values())
    if not raw:
        cells = cells[~cells.cas.isin(allp)]
    cells = cells.rename(columns={"cas": "chem"})
    moa = pd.read_csv(f"{OUT}/chem_moa.tsv", sep="\t", dtype={"cas": str}).set_index("cas")
    def mclass(c):
        mc = moa.moa_class.get(c, "")
        if isinstance(mc, str) and mc.startswith("grp:"):
            return "Metal" if mc[4:] in METAL_GRP else None
        return mc if mc in ("Narcosis", "AChE inhibition", "Neurotoxicity", "Reactivity", "Electron transport inhibition",
                            "Iono/Osmoregulatory/Circulatory impairment") else None
    cells["moa"] = cells.chem.map(mclass)
    cells.loc[cells.moa == "Iono/Osmoregulatory/Circulatory impairment", "moa"] = "Metal"
    if raw:
        cells["chemical_name"] = cells.chem.map(moa.chemical).fillna(cells.chem)
        return cells
    smv = pd.read_csv(os.path.join(FA, "results", "06_wqc", "species_mean_values.tsv"), sep="\t")
    smv = smv[smv.is_fish]
    p = pd.DataFrame(dict(chem=smv.chem, species_name=smv.species_name, l=np.log10(smv.SMV), n_rec=smv.n_records,
                          n_ref=smv.n_records.clip(upper=5), sd=np.nan, moa=smv.chem.map(POLL_MOA)))
    cells = pd.concat([cells, p], ignore_index=True)
    cells["chemical_name"] = cells.chem.map(moa.chemical).fillna(cells.chem)
    return cells


def read_dist(name):
    D = pd.read_csv(f"{OUT}/dist_{name}.tsv", sep="\t", index_col=0)
    return D


def taxonomy():
    sp = pd.read_csv(f"{OUT}/species.tsv", sep="\t").set_index("species_name")[["genus", "family", "order"]]
    key = pd.read_csv(f"{OUT}/key_taxa.tsv", sep="\t")
    for _, k in key.iterrows():
        if k.level == "genus":
            sp.loc[f"{k.genus} GENUS"] = [k.genus, k.family, k.order]
    return sp


def tax_dist(labels, tax):
    t = tax.reindex(labels)
    g, f, o = (t[c].to_numpy(dtype=object) for c in ["genus", "family", "order"])
    lab = np.asarray(labels)
    D = np.where(lab[:, None] == lab[None, :], 0, np.where(g[:, None] == g[None, :], 1,
                 np.where(f[:, None] == f[None, :], 2, np.where(o[:, None] == o[None, :], 3, 4)))).astype(float)
    return pd.DataFrame(D, index=labels, columns=labels)

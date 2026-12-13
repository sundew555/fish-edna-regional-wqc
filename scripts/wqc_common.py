"""Shared helpers for the revision analyses (12-16): toxicity assignment and regional ratios."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
CHEMS = ["Cu", "Zn", "Cd", "Pb", "Cr(VI)", "Carbaryl", "PCP", "Chlorpyrifos"]
NATIONAL_REF = {"Cu": 1.77, "Zn": 99.1, "Cd": 0.345, "Pb": 7.21, "Cr(VI)": 49.7,
                "Carbaryl": 3.41, "PCP": 15.44, "Chlorpyrifos": 0.041}
LEVELS = ["direct", "congeneric", "same-family", "same-order", "all-fish"]

# Taxa that cannot be resident in the sampled inland fresh waters: marine fishes (food residues), ornamental
# or laboratory fishes, and an imported food-fish family. Their reads are removed before any analysis.
NON_RESIDENT = [
    # marine
    "Sardina pilchardus", "Engraulis japonicus", "Gazza minuta", "Larimichthys crocea", "Miichthys miiuy",
    "Pennahia argentata", "Trichiurus haumela", "Branchiostegus sp.", "Anchoa sp.", "Sciaenidae sp.",
    "Synodontidae sp.",
    # ornamental / laboratory
    "Danio rerio", "Moenkhausia costae", "Trichopodus sp.",
    # imported food fish (catfish fillets)
    "Pangasiidae sp.",
]
MIN_FISH_READS = 1000      # resident fish reads required for a valid sample


def gm(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def load_smv():
    smv = pd.read_csv(os.path.join(FA, "results/06_wqc/species_mean_values.tsv"), sep="\t")
    fsmv = smv[smv.is_fish].copy()
    tox_nat = fsmv.groupby("chem")["SMV"].agg(gm)
    return smv, fsmv, tox_nat


def load_units():
    """taxon -> (level, genus, family, order) for every screening unit."""
    tax = pd.read_csv(os.path.join(FA, "results/02_annotation/asv_taxonomy.tsv"), sep="\t", index_col=0)
    return tax.drop_duplicates("taxon").set_index("taxon")[["level", "genus", "family", "order"]]


def make_assign(fsmv, tox_nat):
    by_chem = {c: s for c, s in fsmv.groupby("chem")}
    cache = {}

    def assign(taxon, level, genus, family, order, chem):
        key = (taxon, chem)
        if key in cache:
            return cache[key]
        s = by_chem[chem]
        out = None
        if level == "species":
            hit = s[s.species_name == taxon]
            if len(hit):
                out = ("direct", gm(hit.SMV), tuple(hit.species_name))
        if out is None:
            for lvl, col, val in (("congeneric", "genus", genus), ("same-family", "family", family),
                                  ("same-order", "order", order)):
                hit = s[s[col] == val]
                if len(hit):
                    out = (lvl, gm(hit.SMV), tuple(hit.species_name))
                    break
        if out is None:
            out = ("all-fish", float(tox_nat[chem]), tuple(s.species_name))
        cache[key] = out
        return out

    return assign

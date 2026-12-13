#!/usr/bin/env python3
"""Species table: tested species (ECOTOX cells), key taxa (manuscript) and literature-test species.
Genus-level key taxa get a representative species set (eDNA best BLAST hits) for the tree, and their
dominant ASV for the DNA distance."""
import os, re, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); FA = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
cells = pd.read_csv(f"{OUT}/records.tsv", sep="\t", usecols=["species_name", "genus", "family", "order"]).drop_duplicates("species_name")
cells["role"] = "tested"
smv = pd.read_csv(os.path.join(FA, "results", "06_wqc", "species_mean_values.tsv"), sep="\t")
smv = smv[smv.is_fish].drop_duplicates("species_name")[["species_name", "genus", "family", "order"]].assign(role="tested")
cells = pd.concat([cells, smv]).drop_duplicates("species_name")
key = pd.read_csv(os.path.join(FA, "results", "05_representative", "representative_taxa.tsv"), sep="\t")
key = key.drop_duplicates("taxon")[["taxon", "level", "genus", "family", "order"]]
REP = {"Carassius sp.": ["Carassius auratus", "Carassius gibelio"], "Channa sp.": ["Channa argus", "Channa maculata"],
       "Cyprinus sp.": ["Cyprinus carpio"], "Acheilognathus sp.": ["GENUS"]}
rows = []
for _, k in key.iterrows():
    rows.append(dict(taxon=k.taxon, level=k.level, genus=k.genus, family=k.family, order=k.order,
                     rep=";".join(REP.get(k.taxon, [k.taxon]))))
key = pd.DataFrame(rows)
key.to_csv(f"{OUT}/key_taxa.tsv", sep="\t", index=False)
lit = pd.read_csv(os.path.join(FA, "data", "literature_toxicity", "verified_values.tsv"), sep="\t")
lit = lit.drop_duplicates("species_name")[["species_name", "genus", "family", "order"]].assign(role="literature")
extra = []
for _, k in key.iterrows():
    for s in k.rep.split(";"):
        if s != "GENUS":
            extra.append(dict(species_name=s, genus=s.split()[0], family=k.family, order=k.order, role="key"))
allsp = pd.concat([cells, lit, pd.DataFrame(extra)]).groupby("species_name").agg(
    genus=("genus", "first"), family=("family", "first"), order=("order", "first"),
    role=("role", lambda x: ";".join(sorted(set(x))))).reset_index()
allsp.to_csv(f"{OUT}/species.tsv", sep="\t", index=False)
print(len(allsp), allsp.role.value_counts().to_dict())

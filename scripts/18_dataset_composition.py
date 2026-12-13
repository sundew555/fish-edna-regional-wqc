#!/usr/bin/env python3
"""How strongly standard test species dominate the compiled toxicity dataset (revision analysis).

Records and species are counted separately: a species enters the SSD once (as its species mean value), so a
standard test species can dominate the records without dominating the SSD. Also lists, per pollutant, how many
of the tested fish species or genera were detected by eDNA in the four regions.
"""
import os
import pandas as pd
from wqc_common import FA, CHEMS, REGIONS, load_units

os.chdir(FA)
OUT = "results/18_dataset_composition"
os.makedirs(OUT, exist_ok=True)
STANDARD = ["Oncorhynchus mykiss", "Pimephales promelas", "Lepomis macrochirus", "Danio rerio", "Oryzias latipes",
            "Cyprinus carpio", "Daphnia magna", "Ceriodaphnia dubia", "Daphnia pulex", "Hyalella azteca",
            "Chironomus tentans", "Chironomus dilutus", "Raphidocelis subcapitata", "Pseudokirchneriella subcapitata"]
rec = pd.read_csv("results/06_wqc/toxicity_records_clean.tsv", sep="\t")
smv = pd.read_csv("results/06_wqc/species_mean_values.tsv", sep="\t")
units = load_units()
T = pd.read_csv("results/03_community/taxon_matrix.tsv", sep="\t", index_col=0)
det = units.loc[[t for t in T.columns if t in units.index and (T[t] > 0).any()]]
det_species = set(det.index[det.level == "species"])
det_genera = set(det.genus.dropna())
rows = []
for c in CHEMS:
    r, s = rec[rec.chem == c], smv[smv.chem == c]
    top5 = r.species_name.value_counts().head(5)
    fs = s[s.is_fish]
    rows.append(dict(chem=c, n_records=len(r), n_species=len(s),
                     records_standard_species=int(r.species_name.isin(STANDARD).sum()),
                     share_records_standard=r.species_name.isin(STANDARD).mean(),
                     n_standard_species_present=int(s.species_name.isin(STANDARD).sum()),
                     share_species_standard=s.species_name.isin(STANDARD).mean(),
                     share_records_top5_species=top5.sum() / len(r), top5_species="; ".join(top5.index),
                     n_fish_species=len(fs), fish_species_detected_by_eDNA=int(fs.species_name.isin(det_species).sum()),
                     fish_genera_tested=fs.genus.nunique(), fish_genera_detected_by_eDNA=int(fs.genus.drop_duplicates().isin(det_genera).sum())))
d = pd.DataFrame(rows)
d.to_csv(f"{OUT}/standard_species_share.tsv", sep="\t", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(d.round(3).to_string(index=False)); print(len(det_species), len(det_genera))

#!/usr/bin/env python3
"""Taxonomic annotation of MiFish-U ASVs and construction of the fish ASV table.

1. Remove ASVs < 1e-5 of total reads (same rule as the zooplankton study).
2. BLASTn against the project fish mitogenome reference (9,796 mitogenomes, Actinopteri + Chondrichthyes).
3. Rank-specific identity thresholds with an 80 % majority vote over near-best hits (within 0.5 % of best identity):
   species >= 98 %, genus >= 95 %, family >= 90 %; query coverage >= 90 %.
   Hybrid/artificial-strain reference entries are excluded.
   ASVs without a fish hit >= 90 % are treated as non-fish/unassigned and dropped.
"""
import os
import subprocess
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)

REFDB = "data/reference/fish_mitogenome_db/refdb"   # BLAST nucleotide database of fish mitogenomes
TAXTAB = "data/reference/reference_taxonomy.tsv"    # Accession, class, order, family, genus, species
OUT = "results/02_annotation"
os.makedirs(OUT, exist_ok=True)
RANKS = ["class", "order", "family", "genus", "species"]
THR = {"species": 98.0, "genus": 95.0, "family": 90.0}

counts = pd.read_csv("results/01_dada2/asv_counts_raw.tsv", sep="\t", index_col=0)
tot = counts.values.sum()
keep = counts.sum(axis=1) >= 1e-5 * tot
counts = counts[keep]
seqs = {}
with open("results/01_dada2/asv_raw.fasta") as fh:
    name = None
    for line in fh:
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
        else:
            seqs[name] = line
fasta = os.path.join(OUT, "asv_filtered.fasta")
with open(fasta, "w") as fh:
    for a in counts.index:
        fh.write(f">{a}\n{seqs[a]}\n")

blast_out = os.path.join(OUT, "blast_raw.tsv")
if not os.path.exists(blast_out):
    subprocess.run(["blastn", "-query", fasta, "-db", REFDB, "-out", blast_out,
                    "-outfmt", "6 qseqid sseqid pident length qlen evalue bitscore",
                    "-max_target_seqs", "100", "-evalue", "1e-20", "-num_threads", "20"], check=True)

tax = pd.read_csv(TAXTAB, sep="\t").drop_duplicates("Accession").set_index("Accession")
# drop hybrid / artificial-strain mitogenomes, which carry the maternal mitogenome under a misleading name
hyb = tax["species"].str.contains(r" x |×|hybrid|natural |gynogenetic|\(", case=False, regex=True, na=True)
tax = tax[~hyb]
bl = pd.read_csv(blast_out, sep="\t", header=None,
                 names=["asv", "sacc", "pident", "length", "qlen", "evalue", "bitscore"])
bl["sacc"] = bl["sacc"].str.extract(r"ref\|([^|]+)", expand=False).str.split(".").str[0]
bl["qcov"] = bl["length"] / bl["qlen"] * 100
bl = bl[(bl.qcov >= 90) & bl.sacc.isin(tax.index)]
bl = bl.sort_values(["asv", "pident"], ascending=[True, False]).drop_duplicates(["asv", "sacc"])

rows = []
for asv, g in bl.groupby("asv"):
    best = g.pident.max()
    near = tax.loc[g[g.pident >= best - 0.5].sacc]
    rec = {"ASV": asv, "best_identity": best, "n_near_best": len(near)}
    for r in RANKS:
        # majority vote (>= 80 %) is robust to occasional mislabelled/hybrid reference mitogenomes
        vc = near[r].value_counts(normalize=True)
        rec[r] = vc.index[0] if len(vc) and vc.iloc[0] >= 0.8 else None
    # rank-specific identity cut-offs
    if best < THR["species"]:
        rec["species"] = None
    if best < THR["genus"]:
        rec["genus"] = None
    if best < THR["family"]:
        rec["family"] = rec["order"] = rec["class"] = None
    rows.append(rec)
ann = pd.DataFrame(rows).set_index("ASV")
ann = ann[ann["class"].notna()]
ann["level"] = ann.apply(lambda x: next((r for r in RANKS[::-1] if pd.notna(x[r])), "class"), axis=1)
ann["taxon"] = ann.apply(lambda x: x[x["level"]] if x["level"] == "species" else f"{x[x['level']]} sp.", axis=1)

fish = counts.loc[counts.index.intersection(ann.index)]
ann = ann.loc[fish.index]
ann["sequence"] = [seqs[a] for a in ann.index]
ann.to_csv(os.path.join(OUT, "asv_taxonomy.tsv"), sep="\t")
fish.to_csv(os.path.join(OUT, "fish_asv_counts.tsv"), sep="\t")

summary = pd.Series({
    "ASVs_after_chimera": len(seqs),
    "ASVs_after_1e-5_filter": len(counts),
    "fish_ASVs": len(fish),
    "fish_reads_fraction": fish.values.sum() / counts.values.sum(),
    "ASVs_species_level": (ann.level == "species").sum(),
    "species": ann.loc[ann.level == "species", "species"].nunique(),
    "genera": ann["genus"].nunique(),
    "families": ann["family"].nunique(),
    "orders": ann["order"].nunique(),
})
summary.to_csv(os.path.join(OUT, "annotation_summary.tsv"), sep="\t", header=False)
print(summary)

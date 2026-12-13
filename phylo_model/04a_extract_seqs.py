#!/usr/bin/env python3
"""Collect mitochondrial sequences of the target species from the local MitoFish database (all records) and
RefSeq mitogenome GenBank files, and write a per-species FASTA subset (out/seq/subset.fa)."""
import os, re, sys, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); FA = os.path.dirname(HERE)
MF = os.path.join(FA, "data", "mitofish", "mitofishdb_annotated.fa")   # MitoFish, headers ">ACC | Genus_species"
OUT = os.path.join(HERE, "out", "seq"); os.makedirs(OUT, exist_ok=True)
pl = pd.read_csv(os.path.join(HERE, "out", "tree_placement.tsv"), sep="\t")
pl = pl[~pl.name.str.endswith("GENUS")]
EXTRA = {"Tilapia zillii": "Coptodon zillii", "Gibelion catla": "Labeo catla", "Esomus danricus": "Esomus danrica",
         "Etroplus maculatus": "Pseudetroplus maculatus", "Tribolodon hakonensis": "Pseudaspius hakonensis",
         "Nuria danrica": "Esomus danrica", "Notopterus notopterus": "Notopterus notopterus"}
want = {}
for n, t in zip(pl.name, pl.tree_name):
    for k in {n, t, EXTRA.get(n, n)}:
        want.setdefault(k.replace(" ", "_"), set()).add(n)
# sequences fetched from NCBI for species without a local MiFish region (04c), if present
NCBI = os.path.join(OUT, "ncbi.fa")
n_out = 0; cur = None
srcs = [MF] + ([NCBI] if os.path.exists(NCBI) else [])
with open(f"{OUT}/subset.fa", "w") as o:
  for src in srcs:
    with open(src) as f:
      buf = []
      for line in f:
        if line.startswith(">"):
            if cur: o.writelines([f">{acc}|{c.replace(' ', '_')}\n" + "".join(buf) for c in sorted(cur)]); n_out += len(cur)
            acc, _, sp = line[1:].strip().partition(" | ")
            cur = want.get(sp.strip()); buf = []
        elif cur:
            buf.append(line)
      if cur: o.writelines([f">{acc}|{c.replace(' ', '_')}\n" + "".join(buf) for c in sorted(cur)]); n_out += len(cur)
      cur = None
print("sequences", n_out)

#!/usr/bin/env bash
# DNA-based phylogenies, as in Zhang et al. (2026, Nat Ecol Evol): sequences aligned with MUSCLE, tree with FastTree
# (QIIME make_phylogeny). D1: MiFish 12S amplicon (eDNA marker; key taxa = their dominant ASV).
# D2: 12S + 16S + COI + CYTB concatenated (MAFFT per gene; ASVs added to the 12S alignment as fragments).
# Usage: bash 05_dna_trees.sh <dir with mafft/muscle/FastTree>   (default: tools on PATH)
set -euo pipefail
cd "$(dirname "$0")"
BIN=${1:-}; [ -n "$BIN" ] && export PATH="$BIN:$PATH"
S=out/seq; mkdir -p out/dna
muscle -align $S/MiFish.fa -output out/dna/MiFish.aln.fa -threads 16 > out/dna/muscle.log 2>&1
FastTree -nt -gtr -gamma out/dna/MiFish.aln.fa > out/dna/MiFish.tre 2> out/dna/fasttree_MiFish.log
for g in 16S COI CYTB; do mafft --auto --thread 16 $S/$g.fa > out/dna/$g.aln.fa 2>/dev/null; done
mafft --auto --thread 16 $S/12S.fa > out/dna/12S.core.aln.fa 2>/dev/null
grep -A1 "^>ASV__" $S/MiFish.fa | grep -v "^--" > out/dna/asv.fa
mafft --addfragments out/dna/asv.fa --keeplength --thread 16 out/dna/12S.core.aln.fa > out/dna/12S.aln.fa 2>/dev/null
python3 - <<'PY'
from Bio import SeqIO
genes = ["12S", "16S", "COI", "CYTB"]; aln = {g: {r.id: str(r.seq) for r in SeqIO.parse(f"out/dna/{g}.aln.fa", "fasta")} for g in genes}
L = {g: len(next(iter(a.values()))) for g, a in aln.items()}
taxa = sorted(set().union(*[set(a) for a in aln.values()]))
with open("out/dna/concat.aln.fa", "w") as o:
    for t in taxa: o.write(f">{t}\n" + "".join(aln[g].get(t, "-" * L[g]) for g in genes) + "\n")
print("concat taxa", len(taxa), "length", sum(L.values()), L)
PY
FastTree -nt -gtr -gamma out/dna/concat.aln.fa > out/dna/concat.tre 2> out/dna/fasttree_concat.log
echo done

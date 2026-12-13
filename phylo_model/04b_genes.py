#!/usr/bin/env python3
"""Gene regions per species from the MitoFish subset: MiFish 12S amplicon (insert between MiFish-U primers, the
marker of the eDNA survey), full 12S, 16S, COI and CYTB. Regions are found by BLAST (dc-megablast) against
reference genes from RefSeq mitogenomes of 12 fishes across orders; the subject region is extended to the
full query span. Per species and gene the record covering most of the reference is kept.
Key taxa also get their dominant eDNA ASV (MiFish). Outputs out/seq/<gene>.fa"""
import os, re, glob, subprocess, collections, pandas as pd, regex
from Bio import SeqIO
from Bio.Seq import Seq
HERE = os.path.dirname(os.path.abspath(__file__)); FA = os.path.dirname(HERE)
ANN = os.path.join(FA, "data", "mitofish", "mitoannotations")   # RefSeq mitogenome GenBank files, NC_*_Genus_species.gbk
SEQ = os.path.join(HERE, "out", "seq")
BLAST = os.path.dirname(os.path.realpath(os.path.expanduser("~/.local/bin/blastn")))
REFS = ["Cyprinus_carpio", "Oncorhynchus_mykiss", "Oreochromis_niloticus", "Danio_rerio", "Ictalurus_punctatus",
        "Gambusia_affinis", "Acipenser_transmontanus", "Anguilla_japonica", "Channa_argus", "Lepomis_macrochirus",
        "Fundulus_heteroclitus", "Oryzias_latipes"]
GENES = {"12S": ("rRNA", r"12S|s-rRNA|small"), "16S": ("rRNA", r"16S|l-rRNA|large"),
         "COI": ("CDS", r"^(COX1|COXI|COI|CO1)$"), "CYTB": ("CDS", r"^(CYTB|CYT B|COB)$")}
FWD, REV = "GTCGGTAAAACTCGTGCCAGC", str(Seq("CATAGTGGGGTATCTAATCCCAGTTTG").reverse_complement())
q = open(f"{SEQ}/queries.fa", "w"); qlen = {}
for r in REFS:
    f = [x for x in glob.glob(f"{ANN}/NC_*_{r}.gbk")][0]
    rec = SeqIO.read(f, "genbank")
    for gname, (ftype, pat) in GENES.items():
        for ft in rec.features:
            if ft.type != ftype: continue
            lab = (ft.qualifiers.get("product", [""])[0] if ftype == "rRNA" else ft.qualifiers.get("gene", [""])[0].upper())
            if re.search(pat, lab, re.I):
                s = str(ft.extract(rec.seq)); q.write(f">{gname}|{r}\n{s}\n"); qlen[f"{gname}|{r}"] = len(s)
                if gname == "12S":
                    a = regex.search(f"({FWD}){{s<=4}}", s); b = regex.search(f"({REV}){{s<=4}}", s)
                    if a and b and b.start() > a.end():
                        m = s[a.end():b.start()]; q.write(f">MiFish|{r}\n{m}\n"); qlen[f"MiFish|{r}"] = len(m)
                break
q.close()
print({g: sum(k.startswith(g) for k in qlen) for g in ["MiFish", "12S", "16S", "COI", "CYTB"]})
subprocess.run([f"{BLAST}/makeblastdb", "-in", f"{SEQ}/subset.fa", "-dbtype", "nucl", "-out", f"{SEQ}/subset"], check=True, capture_output=True)
cols = "qseqid sseqid pident length qstart qend sstart send qlen slen bitscore"
subprocess.run([f"{BLAST}/blastn", "-task", "dc-megablast", "-query", f"{SEQ}/queries.fa", "-db", f"{SEQ}/subset",
                "-outfmt", f"6 {cols}", "-evalue", "1e-10", "-max_target_seqs", "100000", "-max_hsps", "1",
                "-num_threads", "24", "-out", f"{SEQ}/hits.tsv"], check=True)
h = pd.read_csv(f"{SEQ}/hits.tsv", sep="\t", names=cols.split())
h["gene"] = h.qseqid.str.split("|").str[0]
h["species"] = h.sseqid.str.split("|").str[1]
h = h.sort_values("bitscore", ascending=False).drop_duplicates(["gene", "sseqid"])
seqs = {r.id: str(r.seq).upper() for r in SeqIO.parse(f"{SEQ}/subset.fa", "fasta")}
best = {}
for _, x in h.iterrows():
    s = seqs[x.sseqid]
    fwd = x.send > x.sstart
    if fwd:
        a = x.sstart - 1 - (x.qstart - 1); b = x.send + (x.qlen - x.qend)
    else:
        a = x.send - 1 - (x.qlen - x.qend); b = x.sstart + (x.qstart - 1)
    a, b = max(a, 0), min(b, len(s))
    sub = s[a:b] if fwd else str(Seq(s[a:b]).reverse_complement())
    cov = min(len(sub), x.qlen) / x.qlen
    if x.pident < 70 or cov < 0.8 or set(sub) - set("ACGT") and sum(c not in "ACGT" for c in sub) > 0.02 * len(sub):
        continue
    k = (x.gene, x.species)
    score = (round(cov, 2), x.bitscore)
    if k not in best or score > best[k][0]:
        best[k] = (score, sub, x.sseqid.split("|")[0])
# key taxa ASVs (MiFish)
key = pd.read_csv(os.path.join(HERE, "out", "key_taxa.tsv"), sep="\t")
tax = pd.read_csv(os.path.join(FA, "results", "02_annotation", "asv_taxonomy.tsv"), sep="\t")
cnt = pd.read_csv(os.path.join(FA, "results", "02_annotation", "fish_asv_counts.tsv"), sep="\t", index_col=0).sum(axis=1)
asv = {}
for t in key.taxon:
    a = tax[tax.taxon == t].ASV
    top = cnt.reindex(a).sort_values(ascending=False).index[0]
    asv[t] = (top, tax.set_index("ASV").sequence[top])
rows = []
for gname in ["MiFish", "12S", "16S", "COI", "CYTB"]:
    with open(f"{SEQ}/{gname}.fa", "w") as o:
        for (g, sp), (sc, s, acc) in sorted(best.items()):
            if g == gname:
                o.write(f">{sp}\n{s}\n"); rows.append(dict(gene=g, species=sp, acc=acc, cov=sc[0], len=len(s)))
        if gname == "MiFish":
            for t, (a, s) in asv.items():
                lab = "ASV__" + t.replace(" ", "_").replace("_sp.", "_sp")
                o.write(f">{lab}\n{s}\n"); rows.append(dict(gene=g, species=lab, acc=a, cov=1, len=len(s)))
pd.DataFrame(rows).to_csv(f"{SEQ}/gene_sources.tsv", sep="\t", index=False)
print(pd.DataFrame(rows).groupby("gene").species.nunique())

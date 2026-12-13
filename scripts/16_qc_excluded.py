#!/usr/bin/env python3
"""Why samples failed the 1,000 fish-read threshold, and indicators of contamination (revision analysis).

Non-fish ASVs are compared with the human mitogenome (NC_012920.1; BLASTn, >= 97 % identity over >= 90 % of
the ASV) to separate human 12S co-amplification from other non-target products. Per-sample read budgets are
written for all 90 samples of the 30 sites, with the cause of exclusion.
Reads of the four non-resident taxa excluded from screening (marine food fish, zebrafish) are summarized as
an indicator of exogenous DNA; no blank or mock-community libraries were sequenced.
"""
import os
import subprocess
import pandas as pd
from wqc_common import FA

os.chdir(FA)
OUT = "results/16_qc"
os.makedirs(OUT, exist_ok=True)
REF = "data/qc_refs/human_mt_NC_012920.fasta"
from wqc_common import NON_RESIDENT, MIN_FISH_READS

raw = pd.read_csv("results/01_dada2/asv_counts_raw.tsv", sep="\t", index_col=0)
tax = pd.read_csv("results/02_annotation/asv_taxonomy.tsv", sep="\t", index_col=0)
fish_ids = set(tax.index)
bl = f"{OUT}/nonfish_vs_human.tsv"
subprocess.run(["blastn", "-query", "results/01_dada2/asv_raw.fasta", "-subject", REF, "-out", bl,
                "-outfmt", "6 qseqid pident length qlen evalue", "-evalue", "1e-20"], check=True)
h = pd.read_csv(bl, sep="\t", header=None, names=["asv", "pident", "length", "qlen", "evalue"])
human = set(h[(h.pident >= 97) & (h.length / h.qlen >= 0.9)].asv) - fish_ids

ss = pd.read_csv("data/sample_sheet_MiFish.tsv", sep="\t").set_index("sample")
ymap = pd.read_csv("data/yinchuan_site_map.tsv", sep="\t", dtype=str).fillna("")
ymap = dict(zip(ymap.fish_site, ymap.wq_site))
ss = ss[~((ss.region == "Yinchuan") & (ss.site.map(ymap) == ""))]            # 90 samples of the 30 sites
tot = raw[ss.index].sum()
t = pd.DataFrame({"region": ss.region, "site": ss.site, "reads_after_chimera_removal": tot,
                  "fish_reads": raw.loc[raw.index.isin(fish_ids), ss.index].sum(),
                  "human_reads": raw.loc[raw.index.isin(human), ss.index].sum()})
t["other_non_fish_reads"] = t.reads_after_chimera_removal - t.fish_reads - t.human_reads
t["human_fraction"] = t.human_reads / t.reads_after_chimera_removal
NRS = pd.read_csv("results/03_community/non_resident_reads_by_sample.tsv", sep="\t", index_col=0)
NRS.index = [i if i in t.index else i for i in NRS.index]
_ren = {f"{ymap[st]}_{smp.rsplit('_', 1)[1]}": smp for smp, st in zip(ss.index, ss.site) if ss.region[smp] == "Yinchuan"}
NRS = NRS.rename(index=_ren)
nrcols = [c for c in NRS.columns if c in NON_RESIDENT]
t["non_resident_fish_reads"] = NRS[nrcols].sum(axis=1).reindex(t.index).fillna(0).astype(int)
t["resident_fish_reads"] = t.fish_reads - t.non_resident_fish_reads
t["retained"] = t.resident_fish_reads >= MIN_FISH_READS
t["cause_of_exclusion"] = ""
ex = ~t.retained
t.loc[ex, "cause_of_exclusion"] = [
    "human 12S co-amplification" if r.human_fraction >= 0.5 else
    "non-resident fish reads (contamination)" if r.fish_reads >= MIN_FISH_READS else
    "low yield" if r.reads_after_chimera_removal < 10000 else "other non-target amplification"
    for r in t[ex].itertuples()]
t.to_csv(f"{OUT}/sample_read_budget.tsv", sep="\t")
summ = t.groupby("region").agg(samples=("retained", "size"), retained=("retained", "sum"),
                               excluded_human=("cause_of_exclusion", lambda x: (x == "human 12S co-amplification").sum()),
                               excluded_other=("cause_of_exclusion", lambda x: x.isin(["low yield", "other non-target amplification"]).sum()),
                               excluded_non_resident=("cause_of_exclusion", lambda x: x.str.startswith("non-resident").sum()),
                               median_human_fraction_retained=("human_fraction", "median"),
                               median_fish_reads_retained=("fish_reads", "median")).loc[["Kunming", "Beijing", "Ningbo", "Yinchuan"]]
summ["median_human_fraction_retained"] = [t[(t.region == r) & t.retained].human_fraction.median() for r in summ.index]
summ["median_fish_reads_retained"] = [t[(t.region == r) & t.retained].fish_reads.median() for r in summ.index]
summ.to_csv(f"{OUT}/exclusion_summary.tsv", sep="\t")

T = pd.read_csv("results/03_community/taxon_matrix.tsv", sep="\t", index_col=0)
meta = pd.read_csv("results/03_community/sample_meta.tsv", sep="\t", index_col=0)
NR0 = pd.read_csv("results/03_community/non_resident_reads_by_sample.tsv", sep="\t", index_col=0)
NR0 = NR0.loc[meta.index]                       # retained samples only
nr = pd.DataFrame({"region": meta.region, "fish_reads": NR0.all_fish_reads,
                   **{x: NR0[x] if x in NR0 else 0 for x in NON_RESIDENT}})
nr["non_resident_fraction"] = nr[NON_RESIDENT].sum(axis=1) / nr.fish_reads
nr.loc[:, ["region", "fish_reads"] + [x for x in NON_RESIDENT if nr[x].sum() > 0] + ["non_resident_fraction"]].to_csv(
    f"{OUT}/non_resident_reads_retained_samples.tsv", sep="\t")
nrs = nr.groupby("region").agg(samples=("fish_reads", "size"),
                               samples_with_non_resident=("non_resident_fraction", lambda x: (x > 0).sum()),
                               max_fraction=("non_resident_fraction", "max"),
                               pooled_fraction=("non_resident_fraction", "mean"))
tot_nr = {x: int(NR0[x].sum()) if x in NR0 else 0 for x in NON_RESIDENT}
nrs.to_csv(f"{OUT}/non_resident_reads.tsv", sep="\t")
pd.set_option("display.width", 220)
print(len(human), "human ASVs;", int(raw.loc[raw.index.isin(human)].values.sum()), "reads")
print(t[ex].to_string()); print(summ.to_string()); print(nrs.to_string()); print(tot_nr, T.values.sum())

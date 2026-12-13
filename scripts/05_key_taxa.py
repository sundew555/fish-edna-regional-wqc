#!/usr/bin/env python3
"""Regional key fish taxa.

Screening units: lowest assigned taxon at species or genus level (family-level mixtures excluded).
1. Spatial persistence: detected (any replicate) at >= P of valid sites within the region.
2. Read-based regional enrichment: LEfSe, one-against-all, reads normalized to 1e6, LDA > 4
   (run on all screening units; enrichment is then intersected with the persistent pool).
3. Network topology: per-region Spearman co-occurrence networks (P < 0.05) among taxa present in
   >= 3 samples of the region; normalized degree > 0.2 and betweenness > 0.05.
4. (fish-specific) Regional dominance: mean standardized reads >= 1 % of fish reads in the region.
Key taxa = persistent AND (LEfSe-enriched OR network-central [OR dominant]).

Scenarios (all written to representative_taxa_scenarios.tsv):
  primary      P = 0.5, with dominance criterion (fish re-parameterization)
  zoo_strict   P = 0.8, no dominance criterion (parameters transferred unchanged from the zooplankton study)
  P0.65_dom    P = 0.65, with dominance
  P0.5_nodom   P = 0.5, without dominance
"""
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
FA = os.path.dirname(HERE)
os.chdir(FA)
IN = "results/03_community"
OUT = "results/05_representative"
os.makedirs(OUT, exist_ok=True)
REGIONS = ["Kunming", "Beijing", "Ningbo", "Yinchuan"]
LDA_CUT, DEG_CUT, BTW_CUT, DOM_CUT = 4.0, 0.2, 0.05, 1e4
SCENARIOS = {"primary": (0.5, True), "zoo_strict": (0.8, False),
             "P0.65_dom": (0.65, True), "P0.5_nodom": (0.5, False)}
# marine / non-resident taxa (food residues, aquarium or laboratory sources) are excluded from screening
from wqc_common import NON_RESIDENT   # already removed in 03_community_tables.py

meta = pd.read_csv(f"{IN}/sample_meta.tsv", sep="\t", index_col=0)
T = pd.read_csv(f"{IN}/taxon_matrix.tsv", sep="\t", index_col=0)
tax = pd.read_csv("results/02_annotation/asv_taxonomy.tsv", sep="\t", index_col=0)
unit_level = tax.drop_duplicates("taxon").set_index("taxon")
units = [t for t in T.columns
         if unit_level.loc[t, "level"] in ("species", "genus") and t not in NON_RESIDENT]
T = T[units]
N = T.div(T.sum(axis=1), axis=0) * 1e6           # standardized reads (per million fish reads)

# ---- 1. spatial persistence
site_pa = (T > 0).groupby(meta["site"]).any()
site_region = meta.drop_duplicates("site").set_index("site")["region"]
occ = site_pa.groupby(site_region).mean().T          # taxa x regions, fraction of valid sites
nsites = site_region.value_counts()
occ.to_csv(f"{OUT}/site_occupancy.tsv", sep="\t")

# ---- 2. LEfSe (one-against-all)
lin = os.path.join(OUT, "lefse_input.tsv")
with open(lin, "w") as fh:
    fh.write("region\t" + "\t".join(meta.loc[N.index, "region"]) + "\n")
    fh.write("sample\t" + "\t".join(N.index) + "\n")
    for t in N.columns:
        fh.write(t.replace(" ", "_").replace(".", "") + "\t" + "\t".join(f"{v:.4f}" for v in N[t]) + "\n")
bindir = os.path.dirname(os.path.realpath(sys.executable))
# rpy2 must use the environment's R (with mvtnorm/coin), not the system R
renv = dict(os.environ, R_HOME=os.path.join(os.path.dirname(bindir), "lib", "R"))
subprocess.run([os.path.join(bindir, "lefse_format_input.py"), lin, f"{OUT}/lefse.in",
                "-c", "1", "-u", "2", "-o", "1000000"], check=True, stdout=subprocess.DEVNULL)
subprocess.run([os.path.join(bindir, "lefse_run.py"), f"{OUT}/lefse.in", f"{OUT}/lefse_res.tsv",
                "-l", str(LDA_CUT), "-y", "0"], check=True, stdout=subprocess.DEVNULL, env=renv)
lres = pd.read_csv(f"{OUT}/lefse_res.tsv", sep="\t", header=None,
                   names=["feature", "log_max_mean", "region", "LDA", "p"])
key = {t.replace(" ", "_").replace(".", ""): t for t in N.columns}
lres["taxon"] = lres["feature"].map(key)
lres = lres[lres["region"].isin(REGIONS)].copy()
lres["LDA"] = lres["LDA"].astype(float)
# consistency check (one-against-all): mean standardized reads in the enriched region must exceed
# the mean over all samples from the other regions
lres["consistent"] = [N.loc[meta.region == r, t].mean() > N.loc[meta.region != r, t].mean()
                      for t, r in zip(lres["taxon"], lres["region"])]
lres.to_csv(f"{OUT}/lefse_raw_with_check.tsv", sep="\t", index=False)
lres = lres[lres["consistent"]]
lres[["taxon", "region", "LDA", "p", "log_max_mean"]].sort_values(["region", "LDA"], ascending=[True, False]) \
    .to_csv(f"{OUT}/lefse_enriched.tsv", sep="\t", index=False)
enriched = {r: set(lres.loc[(lres.region == r) & (lres.LDA > LDA_CUT), "taxon"]) for r in REGIONS}

# ---- 3. co-occurrence networks
cent_rows, edges_all = [], []
for r in REGIONS:
    sub = T.loc[meta.index[meta.region == r]]
    sub = sub.loc[:, (sub > 0).sum() >= 3]
    G = nx.Graph()
    G.add_nodes_from(sub.columns)
    if sub.shape[1] > 1:
        rho, p = stats.spearmanr(sub.values)
        rho, p = np.atleast_2d(rho), np.atleast_2d(p)
        cols = list(sub.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if p[i, j] < 0.05:
                    G.add_edge(cols[i], cols[j], weight=rho[i, j])
                    edges_all.append(dict(region=r, source=cols[i], target=cols[j], rho=rho[i, j], p=p[i, j]))
    deg = nx.degree_centrality(G)
    btw = nx.betweenness_centrality(G, normalized=True)
    for n in G.nodes:
        cent_rows.append(dict(region=r, taxon=n, degree=deg[n], betweenness=btw[n],
                              central=(deg[n] > DEG_CUT) and (btw[n] > BTW_CUT)))
cent = pd.DataFrame(cent_rows)
cent.to_csv(f"{OUT}/network_centrality.tsv", sep="\t", index=False)
pd.DataFrame(edges_all).to_csv(f"{OUT}/network_edges.tsv", sep="\t", index=False)
central = {r: set(cent.loc[(cent.region == r) & cent.central, "taxon"]) for r in REGIONS}

# ---- final lists
meanN = N.groupby(meta["region"]).mean().T
meanN.to_csv(f"{OUT}/mean_std_reads_by_region.tsv", sep="\t")
dominant = {r: set(meanN.index[meanN[r] >= DOM_CUT]) for r in REGIONS}
rows, steps = [], []
for scen, (pthr, use_dom) in SCENARIOS.items():
    for r in REGIONS:
        persistent = set(occ.index[occ[r] >= pthr - 1e-9])
        crit = enriched[r] | central[r] | (dominant[r] if use_dom else set())
        sel = sorted(persistent & crit)
        steps.append(dict(scenario=scen, region=r, valid_sites=nsites[r], detected=int((occ[r] > 0).sum()),
                          persistent=len(persistent), lefse_in_persistent=len(enriched[r] & persistent),
                          central_in_persistent=len(central[r] & persistent),
                          dominant_in_persistent=len(dominant[r] & persistent) if use_dom else 0,
                          representative=len(sel)))
        for t in sel:
            rows.append(dict(scenario=scen, region=r, taxon=t, level=unit_level.loc[t, "level"],
                             genus=unit_level.loc[t, "genus"], family=unit_level.loc[t, "family"],
                             order=unit_level.loc[t, "order"], occupancy=occ.loc[t, r],
                             lefse=t in enriched[r], network=t in central[r],
                             dominant=use_dom and t in dominant[r], mean_reads_per_million=meanN.loc[t, r]))
rep = pd.DataFrame(rows)
rep.to_csv(f"{OUT}/representative_taxa_scenarios.tsv", sep="\t", index=False)
rep[rep.scenario == "primary"].drop(columns="scenario").to_csv(f"{OUT}/representative_taxa.tsv", sep="\t", index=False)
steps = pd.DataFrame(steps)
steps.to_csv(f"{OUT}/screening_steps.tsv", sep="\t", index=False)
pd.set_option("display.width", 200)
print(steps.to_string())
print(rep[rep.scenario == "primary"].drop(columns="scenario").round(2).to_string())

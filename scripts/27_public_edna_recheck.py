#!/usr/bin/env python3
"""Re-screening of the key taxa with independent public fish eDNA (revision R1; Table S7).

Input: data/public_edna/atlas_mifish_long_300km.tsv.gz, a long table of 12S MiFish detections exported from
a separate project that reprocesses public amplicon runs (vsearch UNOISE denoising, majority-vote LCA against
MitoFish/GenBank 12S; within-study tag-jump filter of 0.1 % of the per-ASV maximum; detection >= 10 reads and
>= 0.1 % of the run). It holds the public MiFish runs within 300 km of any site of this study and the runs of
this study as processed by the same pipeline (used only for the pipeline comparison).

Public runs: assigned to the region of the nearest site of this study; nested radii 50, 100, 200, 300 km.
Excluded: negative controls; estuary/bay studies (PRJNA1280548, PRJNA1280554, PRJNA1280555); PRJNA1401744
(sample labels duplicated from another study); runs with >= 10 % of fish reads from taxa that do not enter
fresh water (FishBase); runs with < 1000 resident fish reads (as for this study).
Screening units are aligned to the resolution of this study per genus (see harmonize()); the screening
itself repeats 05_key_taxa.py (persistence over sites, LEfSe, co-occurrence networks, dominance; four scenarios).

Modes
  mixed   this study's samples from results/03_community (DADA2 + BLAST) + public runs
  atlas   Kunming/Beijing/Ningbo samples of this study replaced by the same samples processed with the public
          pipeline (Yinchuan batch NX1 is not in that project and stays as in mixed)
  genus   as mixed, with every unit collapsed to genus (removes differences in species resolution)
  public  public runs only (regions without public runs are filled with this study's data and not interpreted)
Lists of the mixed mode are translated into the ratios of Equation (1) for the eight pollutants of Section 3.5.
Output: results/27_public_edna/
"""
import os
import subprocess
import tempfile
from collections import defaultdict
import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from wqc_common import FA, REGIONS, CHEMS, NON_RESIDENT, MIN_FISH_READS, gm, load_smv, load_units, make_assign

os.chdir(FA)
OUT = "results/27_public_edna"
os.makedirs(OUT, exist_ok=True)
LDA_CUT, DEG_CUT, BTW_CUT, DOM_CUT = 4.0, 0.2, 0.05, 1e4
SCENARIOS = {"primary": (0.5, True), "zoo_strict": (0.8, False), "P0.65_dom": (0.65, True), "P0.5_nodom": (0.5, False)}
RADII = [0, 50, 100, 200, 300]
OWN = ["PRJNA1503226", "OWN-DC1"]            # this study's runs in the public-pipeline table
ESTUARY = ["PRJNA1280548", "PRJNA1280554", "PRJNA1280555"]
BAD = ["PRJNA1401744"]
MARINE_RUN_FRAC = 0.10
TITLES = {   # BioProject titles (NCBI), for Table S7
    "PRJNA842175": "eDNA of Beijing",
    "PRJNA1372970": "12S metafish amplification product data used for DNase comparison",
    "PRJNA565582": "Assessment of fish communities using eDNA: effect of spatial sampling design in lentic systems of different sizes",
    "PRJNA1416573": "eDNA from the main stream of Haihe River",
    "PRJNA1130159": "12S rRNA sequences of fish in Baiyangdian Basin",
    "PRJNA1212293": "Riverine metagenome raw sequence reads",
    "PRJNA1283050": "Water environmental DNA sequencing of Jinsha River at 2023",
    "PRJNA778057": "The raw sequences of Wanfeng Lake based on eDNA",
    "PRJNA1276311": "Fish",
    "PRJNA1279765": "Spatiotemporal distribution of fish in Erhai Lake",
    "PRJNA1252379": "eDNA samples from water in Shanghai",
    "PRJNA1526367": "Environmental DNA reveals the impact of large-scale filter-feeding carp stockings on planktonic communities",
    "PRJNA1280548": "The fish community in the Minjiang Estuary, China",
    "PRJNA1280554": "eDNA sample from Hangzhou Bay, eastern China",
    "PRJNA1280555": "eDNA sample from Yueqing Bay, southeastern China",
    "PRJNA1401744": "High-frequency eDNA metabarcoding of subtropical freshwater ecosystems",
    "PRJNA1275651": "eDNA samples from Yangtze River",
    "PRJNA811428": "The resources assessment of Larimichthys crocea in the East China Sea based on eDNA analysis",
    "PRJNA1045310": "Actinopteri raw sequence reads",
    "PRJNA808626": "Study on fish diversity in water DNA",
    "PRJNA933970": "Diversity of marine teleost in the Yellow River Estuary",
}

# ---- this study
meta = pd.read_csv("results/03_community/sample_meta.tsv", sep="\t", index_col=0)
T = pd.read_csv("results/03_community/taxon_matrix.tsv", sep="\t", index_col=0)
units = load_units()
ms_units = [t for t in T.columns if units.loc[t, "level"] in ("species", "genus") and t not in NON_RESIDENT]
T = T[ms_units]
rep = pd.read_csv("results/05_representative/representative_taxa.tsv", sep="\t")
primary = {r: set(rep.loc[rep.region == r, "taxon"]) for r in REGIONS}


def harmonize(unit_names):
    """Align public-pipeline units to the resolution of this study, genus by genus: if this study has one unit
    in the genus, all units of that genus map to it; if it has several, its species are kept and the rest become
    'Genus sp.'; genera absent from this study are left unchanged."""
    by = defaultdict(set)
    for u in ms_units:
        by[u.split()[0]].add(u)
    out = []
    for u in unit_names:
        m = by.get(u.split()[0])
        out.append(u if not m else next(iter(m)) if len(m) == 1 else u if u in m else f"{u.split()[0]} sp.")
    return out


# ---- public-pipeline table
A = pd.read_csv("data/public_edna/atlas_mifish_long_300km.tsv.gz", sep="\t", low_memory=False,
                dtype={"label": str})
A["is_control"] = A.is_control.astype(str).str.lower() == "true"
A = A[~A.is_control & (A.group == "fish")].copy()
A["count"] = A["count"].where(A.detected.astype(str).str.lower() == "true", 0)
runinfo = A.drop_duplicates("run_accession").set_index("run_accession")[["study_accession", "site", "near_region",
                                                                         "dist_km", "label"]]
U = A[A["rank"].isin(["species", "genus"])].copy()
U["unit"] = [s if r == "species" else f"{g} sp." for r, s, g in zip(U["rank"], U.species, U.genus)]
U = U.groupby(["run_accession", "unit"], as_index=False).agg(count=("count", "sum"), nonfresh=("nonfresh", "any"))
U["unit"] = harmonize(U.unit)
bad_unit = set(U.loc[U.nonfresh, "unit"]) | set(NON_RESIDENT)
W = U[~U.unit.isin(bad_unit)].pivot_table(index="run_accession", columns="unit", values="count", aggfunc="sum",
                                          fill_value=0)
fish = A.groupby("run_accession")["count"].sum()
marine = A[A.nonfresh].groupby("run_accession")["count"].sum().reindex(fish.index, fill_value=0)
qc = pd.DataFrame(dict(fish_reads=fish, marine_frac=(marine / fish.replace(0, np.nan)).fillna(0))).join(runinfo) \
    .join(W.sum(axis=1).rename("resident_reads"))
qc["resident_reads"] = qc.resident_reads.fillna(0)
qc["status"] = np.select(
    [qc.study_accession.isin(OWN), qc.study_accession.isin(ESTUARY), qc.study_accession.isin(BAD),
     qc.marine_frac >= MARINE_RUN_FRAC, qc.resident_reads < MIN_FISH_READS],
    ["this study", "excluded: estuary or bay study", "excluded: duplicated sample labels",
     "excluded: >= 10% non-freshwater fish reads", "excluded: < 1000 resident fish reads"], "used")
qc.to_csv(f"{OUT}/public_runs.tsv", sep="\t")
pub = qc[qc.status == "used"]
stud = qc[qc.status != "this study"].groupby(["near_region", "study_accession"]).agg(
    min_km=("dist_km", "min"), max_km=("dist_km", "max"), runs=("site", "size"), sites=("site", "nunique"),
    runs_used=("status", lambda x: int((x == "used").sum())),
    sites_used=("site", lambda x: x[qc.loc[x.index, "status"] == "used"].nunique()),
    status=("status", lambda x: "; ".join(f"{k} ({v})" for k, v in x.value_counts().items()))).reset_index()
stud.insert(2, "title", stud.study_accession.map(TITLES).fillna(""))
stud.round(1).sort_values(["near_region", "min_km"]).to_csv(f"{OUT}/public_studies.tsv", sep="\t", index=False)

# this study's samples through the public pipeline (retained samples only)
own = qc[qc.study_accession.isin(OWN)].copy()
own["sample"] = own.label.fillna(pd.Series(own.index, index=own.index)) \
    .str.extract(r"^(?:DC1|YD1|NB1)_(.+)_Mifish")[0].values
own = own.dropna(subset=["sample"])
own = own[own["sample"].isin(meta.index)]
atlas_own = W.reindex(own.index).fillna(0).rename(index=dict(zip(own.index, own["sample"])))

# pipeline concordance on the shared samples
conc = []
for s in atlas_own.index:
    a = set(atlas_own.columns[atlas_own.loc[s] > 0])
    m = set(T.columns[T.loc[s] > 0])
    conc.append(dict(sample=s, region=meta.loc[s, "region"], units_this_study=len(m), units_public_pipeline=len(a),
                     shared=len(a & m), jaccard=len(a & m) / max(1, len(a | m))))
conc = pd.DataFrame(conc)
conc.to_csv(f"{OUT}/pipeline_concordance.tsv", sep="\t", index=False)


def build(mode, radius, include_own=True, genus=False):
    parts, metas = [], []
    if include_own:
        if mode == "atlas":
            k = meta.index[meta.region == "Yinchuan"]
            parts += [T.loc[k], atlas_own]
            metas += [meta.loc[k, ["site", "region"]], meta.loc[atlas_own.index, ["site", "region"]]]
        else:
            parts.append(T)
            metas.append(meta[["site", "region"]])
    if radius > 0:
        p = pub[pub.dist_km <= radius]
        parts.append(W.loc[p.index])
        metas.append(pd.DataFrame(dict(site="public:" + p.site.astype(str), region=p.near_region.values), index=p.index))
    X = pd.concat(parts).fillna(0)
    if genus:
        X = X.T.groupby(lambda u: u.split()[0] + " sp.").sum().T
    X = X.loc[:, X.sum() > 0]
    M = pd.concat(metas).loc[X.index]
    keep = X.sum(axis=1) > 0
    return X[keep], M[keep]


def lefse(N, M):
    bindir = os.path.dirname(os.path.realpath(__import__("sys").executable))
    renv = dict(os.environ, R_HOME=os.path.join(os.path.dirname(bindir), "lib", "R"))
    names = {t: f"u{i}" for i, t in enumerate(N.columns)}
    with tempfile.TemporaryDirectory() as td:
        with open(f"{td}/in.tsv", "w") as fh:
            fh.write("region\t" + "\t".join(M.loc[N.index, "region"]) + "\n")
            fh.write("sample\t" + "\t".join(f"s{i}" for i in range(len(N))) + "\n")
            for t in N.columns:
                fh.write(names[t] + "\t" + "\t".join(f"{v:.4f}" for v in N[t]) + "\n")
        subprocess.run([os.path.join(bindir, "lefse_format_input.py"), f"{td}/in.tsv", f"{td}/l.in", "-c", "1", "-u", "2",
                        "-o", "1000000"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([os.path.join(bindir, "lefse_run.py"), f"{td}/l.in", f"{td}/res.tsv", "-l", str(LDA_CUT), "-y", "0"],
                       check=True, stdout=subprocess.DEVNULL, env=renv)
        r = pd.read_csv(f"{td}/res.tsv", sep="\t", header=None, names=["feature", "lmm", "region", "LDA", "p"])
    inv = {v: k for k, v in names.items()}
    r["taxon"] = r.feature.map(inv)
    r = r[r.region.isin(REGIONS)].copy()
    r["LDA"] = r.LDA.astype(float)
    r = r[[N.loc[M.region == g, t].mean() > N.loc[M.region != g, t].mean() for t, g in zip(r.taxon, r.region)]]
    return {g: set(r.loc[(r.region == g) & (r.LDA > LDA_CUT), "taxon"]) for g in REGIONS}


def screen(X, M):
    N = X.div(X.sum(axis=1), axis=0) * 1e6
    site_region = M.drop_duplicates("site").set_index("site")["region"]
    occ = (X > 0).groupby(M["site"]).any().groupby(site_region).mean().T
    nsites = site_region.value_counts()
    enriched = lefse(N, M)
    central = {}
    for g in REGIONS:
        sub = X.loc[M.index[M.region == g]]
        sub = sub.loc[:, (sub > 0).sum() >= 3]
        G = nx.Graph()
        G.add_nodes_from(sub.columns)
        if sub.shape[1] > 1:
            rho, p = stats.spearmanr(sub.values)
            if np.ndim(p) == 0:                      # two units only
                p = np.array([[0, p], [p, 0]])
            c = list(sub.columns)
            for i in range(len(c)):
                for j in range(i + 1, len(c)):
                    if p[i, j] < 0.05:
                        G.add_edge(c[i], c[j])
        deg, btw = nx.degree_centrality(G), nx.betweenness_centrality(G, normalized=True)
        central[g] = {n for n in G.nodes if deg[n] > DEG_CUT and btw[n] > BTW_CUT}
    meanN = N.groupby(M["region"]).mean().T
    dominant = {g: set(meanN.index[meanN[g] >= DOM_CUT]) for g in REGIONS}
    lists = []
    for scen, (pthr, use_dom) in SCENARIOS.items():
        for g in REGIONS:
            pers = set(occ.index[occ[g] >= pthr - 1e-9])
            sel = sorted(pers & (enriched[g] | central[g] | (dominant[g] if use_dom else set())))
            lists.append(dict(scenario=scen, region=g, sites=int(nsites.get(g, 0)), taxa=sel))
    return lists


rows = []
for mode in ["mixed", "atlas", "genus", "public"]:
    for rad in RADII:
        if mode == "public" and rad == 0:
            continue
        X, M = build(mode, rad, include_own=mode != "public", genus=mode == "genus")
        if mode == "public":
            miss = [g for g in REGIONS if g not in set(M.region)]
            Xo, Mo = build("mixed", 0)
            k = Mo.index[Mo.region.isin(miss)]
            X, M = pd.concat([X, Xo.loc[k]]).fillna(0), pd.concat([M, Mo.loc[k]])
        for d in screen(X, M):
            ref = primary[d["region"]] if mode != "genus" else {t.split()[0] + " sp." for t in primary[d["region"]]}
            sel = set(d["taxa"])
            npub = int(pub[(pub.near_region == d["region"]) & (pub.dist_km <= rad)].site.nunique()) if rad else 0
            rows.append(dict(mode=mode, radius_km=rad, scenario=d["scenario"], region=d["region"], sites=d["sites"],
                             public_sites=npub, interpretable=(mode != "public") or npub >= 8, n_key=len(sel),
                             jaccard_vs_primary=round(len(sel & ref) / max(1, len(sel | ref)), 2),
                             key_taxa="; ".join(d["taxa"]), retained="; ".join(sorted(sel & ref)),
                             dropped="; ".join(sorted(ref - sel)), added="; ".join(sorted(sel - ref))))
        print(mode, rad, flush=True)
L = pd.DataFrame(rows)
L.to_csv(f"{OUT}/rescreened_lists.tsv", sep="\t", index=False)

# detection of the primary key taxa at public sites
rec = []
for g in REGIONS:
    for rad in RADII[1:]:
        p = pub[(pub.near_region == g) & (pub.dist_km <= rad)]
        if p.empty:
            continue
        site_pa = (W.loc[p.index] > 0).groupby(p.site).any()
        for t in sorted(primary[g]):
            cols = [c for c in site_pa.columns if c.split()[0] == t.split()[0]]
            rec.append(dict(region=g, radius_km=rad, public_studies=p.study_accession.nunique(),
                            public_sites=len(site_pa), public_runs=len(p), taxon=t,
                            site_frequency=round(site_pa[t].mean(), 2) if t in site_pa else 0.0,
                            genus_site_frequency=round(site_pa[cols].any(axis=1).mean(), 2) if cols else 0.0))
pd.DataFrame(rec).to_csv(f"{OUT}/public_detection_of_key_taxa.tsv", sep="\t", index=False)

# ratios of Equation (1) for the re-screened lists (mixed mode, primary scenario)
smv, fsmv, tox_nat = load_smv()
assign = make_assign(fsmv, tox_nat)
fam = A.dropna(subset=["genus", "family"]).drop_duplicates("genus").set_index("genus")["family"]
fam_order = units.dropna(subset=["family"]).drop_duplicates("family").set_index("family")["order"].to_dict()
fam_order["Engraulidae"] = "Clupeiformes"


def urow(t):
    if t in units.index:
        return tuple(units.loc[t])
    g = t.split()[0]
    f = fam.get(g)
    return ("genus" if t.endswith(" sp.") else "species", g, f, fam_order.get(f))


rt = []
for _, d in L[(L["mode"] == "mixed") & (L.scenario == "primary")].iterrows():
    taxa = d.key_taxa.split("; ")
    for c in CHEMS:
        res = [assign(t, *urow(t), c) for t in taxa]
        rt.append(dict(region=d.region, radius_km=d.radius_km, chem=c, n_key=len(taxa),
                       ratio=gm([r[1] for r in res]) / tox_nat[c],
                       share_direct_or_congeneric=np.mean([r[0] in ("direct", "congeneric") for r in res])))
R = pd.DataFrame(rt)
base = R[R.radius_km == 0].set_index(["region", "chem"])["ratio"]
R["ratio_primary"] = [base[(g, c)] for g, c in zip(R.region, R.chem)]
R["fold_vs_primary"] = R.ratio / R.ratio_primary
R["same_side_of_1"] = np.sign(np.log(R.ratio)) == np.sign(np.log(R.ratio_primary))
R.to_csv(f"{OUT}/ratios.tsv", sep="\t", index=False)
S = R.groupby(["region", "radius_km"]).agg(
    n_key=("n_key", "first"), gm_ratio=("ratio", gm),
    median_fold_vs_primary=("fold_vs_primary", lambda x: float(np.exp(np.median(np.abs(np.log(x)))))),
    max_fold_vs_primary=("fold_vs_primary", lambda x: float(np.exp(np.max(np.abs(np.log(x)))))),
    pollutants_same_side=("same_side_of_1", "sum"),
    share_direct_or_congeneric=("share_direct_or_congeneric", "mean")).reset_index()
S.to_csv(f"{OUT}/ratios_summary.tsv", sep="\t", index=False)

pd.set_option("display.width", 220)
print(qc[qc.status != "this study"].groupby(["near_region", "status"]).size().unstack(fill_value=0))
print(conc.groupby("region").jaccard.mean().round(2))
print(L[(L.scenario == "primary") & L.region.isin(["Beijing", "Kunming"])][
    ["mode", "radius_km", "region", "sites", "n_key", "jaccard_vs_primary", "dropped", "added"]].to_string(index=False))
print(S.round(2).to_string(index=False))

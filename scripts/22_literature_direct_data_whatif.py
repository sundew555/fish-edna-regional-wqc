#!/usr/bin/env python3
"""Supplementary scenario: Equation (1) ratios for Cu, Zn and Cr(VI) after adding direct acute values
for key taxa taken from Chinese-language literature (data/literature_toxicity/verified_values.tsv).
Uses the species mean values and the assignment rules of 06_toxicity_wqc.py; changes no existing output.
Output: results/literature_whatif/*.tsv
"""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda *a: os.path.join(HERE, "..", *a)
OUT = P("results", "literature_whatif"); os.makedirs(OUT, exist_ok=True)
REF = {"Cu": 1.77, "Zn": 99.1, "Cr(VI)": 49.7}
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))
# one row per record, rebuilt from the species mean values (SMV repeated n_records times keeps the geometric mean)
smv0 = pd.read_csv(P("results", "06_wqc", "species_mean_values.tsv"), sep="\t")
smv0 = smv0[smv0.is_fish & smv0.chem.isin(REF)]
rec = smv0.loc[smv0.index.repeat(smv0.n_records), ["chem", "species_name", "genus", "family", "order", "SMV"]].rename(columns={"SMV": "ugL"})
lit = pd.read_csv(P("data", "literature_toxicity", "verified_values.tsv"), sep="\t")
rep = pd.read_csv(P("results", "05_representative", "representative_taxa_scenarios.tsv"), sep="\t")
rep = rep[rep.scenario == "primary"]

def run(records, cu_factor=1.0):
    r = records.copy()
    smv = r.groupby(["chem", "species_name", "genus", "family", "order"], dropna=False).ugL.agg(gm).rename("SMV").reset_index()
    nat = smv.groupby("chem").SMV.agg(gm); rows = []
    for _, t in rep.iterrows():
        for chem in REF:
            s = smv[smv.chem == chem]; lvl, val = "all-fish", nat[chem]
            hit = s[s.species_name == t.taxon] if t.level == "species" else s.iloc[:0]
            if len(hit): lvl, val = "direct", gm(hit.SMV)
            else:
                for l, c in (("congeneric", "genus"), ("same-family", "family"), ("same-order", "order")):
                    hit = s[s[c] == t[c]]
                    if len(hit): lvl, val = l, gm(hit.SMV); break
            rows.append(dict(region=t.region, taxon=t.taxon, chem=chem, evidence=lvl, value=val))
    a = pd.DataFrame(rows)
    w = a.groupby(["region", "chem"]).value.agg(gm).reset_index()
    w["ratio"] = w.value / w.chem.map(nat); w["adjusted"] = w.ratio * w.chem.map(REF)
    return a, w

L = lit[["chem", "species_name", "genus", "family", "order", "ugL"]].astype({"ugL": float})
alt = L.copy(); k = alt.species_name.str.startswith("Odontobutis"); alt.loc[k, "ugL"] *= 0.3981 / 0.2545   # anhydrous CuSO4 basis
S = {"primary": rec, "plus_literature": pd.concat([rec, L]), "plus_literature_CuSO4_anhydrous": pd.concat([rec, alt])}
A, W = {}, {}
for n, r in S.items(): A[n], W[n] = run(r)
w = pd.concat([x.assign(scenario=n) for n, x in W.items()]); a = pd.concat([x.assign(scenario=n) for n, x in A.items()])
w.to_csv(os.path.join(OUT, "ratios_by_scenario.tsv"), sep="\t", index=False); a.to_csv(os.path.join(OUT, "assignments_by_scenario.tsv"), sep="\t", index=False)
pd.set_option("display.width", 220)
print(w.pivot_table(index=["chem", "region"], columns="scenario", values="ratio")[list(S)].round(2))
print(w.pivot_table(index=["chem", "region"], columns="scenario", values="adjusted")[list(S)].round(2))
b, c = A["primary"], A["plus_literature"]
ch = b.merge(c, on=["region", "taxon", "chem"], suffixes=("_old", "_new")); ch = ch[(ch.evidence_old != ch.evidence_new) | (abs(np.log(ch.value_new / ch.value_old)) > 0.05)]
print(ch.round(0).to_string(index=False))
print("direct share (3 acute pollutants):", (b.evidence == "direct").mean().round(3), "->", (c.evidence == "direct").mean().round(3), "| n =", len(b))

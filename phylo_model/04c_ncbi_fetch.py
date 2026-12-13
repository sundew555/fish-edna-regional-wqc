#!/usr/bin/env python3
"""Fetch mitochondrial 12S / complete-mitogenome records from NCBI nuccore for target species that have no MiFish
region in the local MitoFish subset (run after a first 04a/04b pass, then rerun 04a and 04b).
Writes out/seq/ncbi.fa with headers '>ACC | Genus_species' (the lookup name)."""
import os, time, urllib.request, urllib.parse, json, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SEQ = os.path.join(HERE, "out", "seq")
E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
def get(url, **kw):
    kw["tool"] = "phylo_tox_script"
    for i in range(4):
        try:
            with urllib.request.urlopen(E + url + "?" + urllib.parse.urlencode(kw), timeout=60) as r: return r.read().decode()
        except Exception as e:
            time.sleep(2 + 3 * i)
    return ""
g = pd.read_csv(f"{SEQ}/gene_sources.tsv", sep="\t")
pl = pd.read_csv(os.path.join(HERE, "out", "tree_placement.tsv"), sep="\t")
pl = pl[~pl.name.str.endswith("GENUS")]
have = set(g[g.gene == "MiFish"].species)
miss = pl[~pl.name.str.replace(" ", "_").isin(have)]
# append: species already queried (any earlier run) are skipped
prev = pd.read_csv(f"{SEQ}/ncbi_fetch_log.tsv", sep="\t") if os.path.exists(f"{SEQ}/ncbi_fetch_log.tsv") else pd.DataFrame(columns=["species", "n_records"])
miss = miss[~miss.name.isin(prev.species)]
out = open(f"{SEQ}/ncbi.fa", "a"); log = prev.to_dict("records")
for _, r in miss.iterrows():
    found = 0
    for nm in dict.fromkeys([r["name"], r.tree_name]):
        term = f'"{nm}"[Organism] AND mitochondrion[filter] AND (12S OR "complete genome" OR "small subunit ribosomal")'
        ids = json.loads(get("esearch.fcgi", db="nuccore", term=term, retmax=10, retmode="json") or "{}").get("esearchresult", {}).get("idlist", [])
        time.sleep(0.4)
        if not ids: continue
        fa = get("efetch.fcgi", db="nuccore", id=",".join(ids), rettype="fasta", retmode="text"); time.sleep(0.4)
        for blk in fa.split(">")[1:]:
            head, *seq = blk.strip().split("\n")
            out.write(f">{head.split()[0]} | {nm.replace(' ', '_')}\n{''.join(seq)}\n"); found += 1
        if found: break
    log.append(dict(species=r["name"], n_records=found))
out.close()
pd.DataFrame(log).to_csv(f"{SEQ}/ncbi_fetch_log.tsv", sep="\t", index=False)
print(pd.DataFrame(log).to_string())

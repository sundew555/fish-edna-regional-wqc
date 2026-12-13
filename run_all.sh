#!/usr/bin/env bash
# Reproduce the fish eDNA–WQC analysis end to end. Paths are resolved relative to this script.
# Inputs: see README.txt.
# Environments: fish-edna-atlas (DADA2), fishwqc (Python + R/vegan + LEfSe).
set -euo pipefail
cd "$(dirname "$0")"
ENVS="${CONDA_ENVS:-$HOME/miniconda3/envs}"
PY="$ENVS/fishwqc/bin/python"
RS="$ENVS/fishwqc/bin/Rscript"

[ -f results/01_dada2/asv_counts_raw.tsv ] || "$ENVS/fish-edna-atlas/bin/Rscript" scripts/01_dada2_asv.R
"$PY" scripts/02_blast_annotate.py
"$PY" scripts/03_community_tables.py
"$RS" scripts/04_vegan_stats.R
"$PY" scripts/05_key_taxa.py
[ -f data/ecotox/results_subset.tsv ] || "$PY" scripts/ecotox_subset.py
"$PY" scripts/06_toxicity_wqc.py
"$PY" scripts/09_ammonia_rq.py      # MEE (2020) ammonia criteria + site NH3-N/pH/T
"$PY" scripts/10_cross_trophic.py   # fish vs zooplankton regional WQC, GB 3838
# revision analyses (robustness, uncertainty and checks)
"$PY" scripts/12_key_taxa_robustness.py   # threshold grid, bootstrap, completeness
"$PY" scripts/13_ssd_gof.py               # SSD goodness of fit, AIC, bootstrap HC5
"$PY" scripts/14_eq1_validation.py        # surrogate cross-validation, uncertainty, checks of Eq. (1)
"$RS" scripts/15_site_level_stats.R       # site-level PERMANOVA, Mantel, db-RDA
"$PY" scripts/16_qc_excluded.py           # read budget, exclusion reasons, non-resident reads
"$PY" scripts/17_ammonia_checks.py        # ammonia: three bases, ACR and precision sensitivity
"$PY" scripts/18_dataset_composition.py   # records vs species of standard test taxa
"$PY" scripts/19_site_alpha.py            # site-level alpha diversity tests
"$PY" scripts/22_literature_direct_data_whatif.py   # Cu, Zn, Cr(VI) ratios with literature values added
"$PY" scripts/23_ice_scenario.py                    # ICE models as an alternative to taxonomic surrogates
ICE_MIN_N=10 ICE_TAG=_n10 "$PY" scripts/23_ice_scenario.py   # same, models with >= 10 shared chemicals
"$PY" scripts/25_multi_pollutant_screen.py          # Equation (1) for all pollutants with >= 10 tested fish species
for n in 5 15 20; do MIN_SP=$n MP_TAG=_min$n "$PY" scripts/25_multi_pollutant_screen.py; done   # threshold sensitivity
"$PY" scripts/26_sb_asv.py                          # Sb and As(V) with the national datasets (MEE, 2026)
# phylogenetic inference of missing toxicity values (Section 2.7); needs R packages ape, phytools, fishtree
# and mafft, muscle, FastTree and blastn on PATH. 04a -> 04b -> 04c -> 04a -> 04b fills gaps from NCBI.
( cd phylo_model && "$PY" 01_records.py && "$PY" 02_species.py && "$RS" 03_tree.R \
  && "$PY" 04a_extract_seqs.py && "$PY" 04b_genes.py && "$PY" 04c_ncbi_fetch.py \
  && "$PY" 04a_extract_seqs.py && "$PY" 04b_genes.py \
  && sh 05_dna_trees.sh && "$RS" 06_dna_dist.R \
  && "$PY" 07_cv.py && sh 09_run_strict.sh "$PY" && "$PY" 10_strict_summary.py \
  && "$PY" 08_apply.py && "$PY" 11_screen.py && "$PY" 13_verdicts.py && "$PY" 14_fix_robust.py \
  && "$PY" 15_interval_calibration.py && "$PY" 12_figure.py )
"$PY" scripts/28_gb3838_key_taxa.py          # measured LC50 values of the key taxa beside the GB 3838-2002 limits
"$PY" scripts/27_public_edna_recheck.py      # key taxa re-screened with public MiFish data within 50-300 km

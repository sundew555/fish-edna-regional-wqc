Analysis scripts for "Key fish taxa identified by environmental DNA to inform regional water
quality criteria for freshwater organisms" (revised version).

run_all.sh runs the scripts in order; paths are relative to the folder that contains run_all.sh.
Outputs are written to results/. Python 3 (pandas, numpy, scipy, rpy2), R (dada2, vegan) and LEfSe
are required; BLAST+ is needed by 02_blast_annotate.py.

Input files expected under data/ (placeholders; adjust to your own layout):
  sample_sheet_MiFish.tsv            columns sample, site, region, batch, fastq (primer-trimmed, merged
                                     MiFish-U reads; raw reads: NCBI BioProject PRJNA1551667)
  reference/fish_mitogenome_db/      BLAST nucleotide database of fish mitogenomes (refdb.*)
  reference/reference_taxonomy.tsv   columns Accession, class, order, family, genus, species
  yinchuan_site_map.tsv              columns fish_site, wq_site (Yinchuan sample codes -> water-quality sites)
  water_quality.xlsx                 Sheet1: region (first column), #SampleID, T, EC, DO, pH, TN, NH3-N, TP, COD
  ecotox/ecotox_ascii_09_15_2026/    US EPA ECOTOX ASCII release 09/15/2026 (tests.txt, results.txt,
                                     validation/species.txt); ecotox_subset.py extracts the records used
  ammonia_wqc/mee2020_criteria.tsv   MEE (2020) short- and long-term ammonia criteria by temperature and pH
  mee_wqc_reports/tech_report_{Sb,AsV}_2026.txt  pdftotext -layout of the MEE (2026) technical reports for Sb and As(V)
  ammonia_wqc/fish_smav_baseline.tsv fish species mean acute values at pH 7.0 (MEE technical report, 2020)
  literature_toxicity/verified_values.tsv  96-h LC50 values for key taxa and relatives from Chinese- and English-language literature
                                     (included in this archive; also Table S9a)
  public_edna/atlas_mifish_long_300km.tsv.gz  12S MiFish detections of public runs within 300 km of the sites and
                                     of this study's runs, processed with a separate pipeline (included in this
                                     archive; see 27_public_edna_recheck.py)
  mitofish/mitofishdb_annotated.fa   MitoFish sequences, headers ">ACC | Genus_species" (phylo_model/)
  mitofish/mitoannotations/          RefSeq fish mitogenomes as NC_*_Genus_species.gbk (phylo_model/)

Script order
  01_dada2_asv.R          DADA2 denoising and ASV table
  02_blast_annotate.py    taxonomic annotation and fish ASV table
  03_community_tables.py  alpha diversity, composition, inputs for 04
  04_vegan_stats.R        PCoA, PERMANOVA, Mantel, db-RDA, variation partitioning
  05_key_taxa.py          regional key fish taxa (all screening scenarios)
  ecotox_subset.py        ECOTOX records for the nine pollutants
  06_toxicity_wqc.py      species mean values, SSDs of the compiled dataset, fish-adjusted values
  09_ammonia_rq.py        site-specific ammonia criteria and risk quotients
  10_cross_trophic.py     comparison with zooplankton-adjusted values and GB 3838-2002
Revision analyses (wqc_common.py holds shared helpers)
  12_key_taxa_robustness.py  threshold grid, site bootstrap, leave-one-site-out, matched effort,
                             inventory completeness, unselected sensitive taxa
  13_ssd_gof.py              goodness of fit, AIC and bootstrap intervals of the SSDs
  14_eq1_validation.py       surrogate cross-validation, evidence grades, Monte Carlo intervals,
                             random-list null, comparison with SSD recalculation, withheld residents
  15_site_level_stats.R      site-level PERMANOVA, dispersion, Mantel, db-RDA, collinearity
  16_qc_excluded.py          read budget per sample, reasons for exclusion, non-resident reads
  17_ammonia_checks.py       fixed limit vs national criterion vs fish factor; ACR and precision
  18_dataset_composition.py  share of standard test species among records and species
  19_site_alpha.py           alpha diversity compared among regions with sites as units
  22_literature_direct_data_whatif.py  ratios for Cu, Zn and Cr(VI) with direct values from the
                             literature added (Table S9a)
  23_ice_scenario.py         interspecies correlation estimation models fitted to all ECOTOX fish LC50s:
                             validation against taxonomic surrogates and ratio scenario (Table S9b);
                             ICE_MIN_N=10 ICE_TAG=_n10 repeats it with models of >= 10 shared chemicals
  25_multi_pollutant_screen.py  Equation (1) for every pollutant with >= 10 tested fish species (112 entries;
                             MIN_SP=5/15/20 MP_TAG=_min5/_min15/_min20 are the threshold sensitivity runs):
                             intervals, direction across pollutants vs random lists, withheld residents
                             (Table S11a)
  26_sb_asv.py               Sb and As(V): species tables of the national technical reports (MEE, 2026),
                             HC5 reproduction, fish-adjusted values (Table S12)
  27_public_edna_recheck.py  key taxa re-screened with public MiFish data within 50-300 km of the sites, and
                             the resulting ratios (Table S7)
  28_gb3838_key_taxa.py      measured 48-96 h LC50 values of the key taxa beside the GB 3838-2002 limits,
                             without surrogates (Table S13; Supplementary Text S8)
phylo_model/               phylogenetic inference of the missing toxicity values (Section 2.6, Supplementary Text S6). Its README.md
                           gives the order of the scripts and the model. Needs torch, the R packages ape,
                           phytools and fishtree, and mafft, muscle, FastTree and blastn on PATH; the
                           sequences come from MitoFish (data/mitofish/mitofishdb_annotated.fa) and GenBank
                           (Tables S9c, S11b)
hierarchical_ssd/          hierarchical fish SSDs that borrow the shape parameter across chemicals
                           (Supplementary Text S3; Table S8). Its README.md gives the order of the scripts

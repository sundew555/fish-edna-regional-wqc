# Phylogenetic inference of missing fish toxicity values

Supports Section 2.7 ("Phylogenetic inference of missing values") of the manuscript. The model predicts the
acute toxicity of fish species that have not been tested with a pollutant, so that the key taxa of Equation (1)
need not be assigned a family-, order- or all-fish surrogate.

## Model

    log10 LC50(species s, chemical c) = mu + a_c + g(s) + h_m(c)(s) + v_c(s) + e

`a_c` is a chemical intercept; `g` the general sensitivity of a species, shared across chemicals; `h_m` a term
shared by chemicals with the same mode of action (Web-ICE v4.0 classification); `v_c` a species term specific to
each chemical; `e` the residual, whose between-study part decreases with the number of sources of a value.
`g`, `h` and `v` are Gaussian processes with covariance `exp(-d/l)`, where `d` is patristic distance on a
phylogeny or a distance between taxonomic ranks. Hyperparameters are fitted by maximum marginal likelihood
(`phylo_gp.py`, PyTorch, float64). Predictions are posterior means with standard deviations, which are
calibrated so that nominal 90 % intervals contain 90 % of the cells withheld by genus.

## Order of the scripts

| Step | Script | What it does |
|---|---|---|
| 1 | `01_records.py` | freshwater fish 48–96 h LC50 records from ECOTOX, filtered as in `scripts/25_multi_pollutant_screen.py`; modes of action |
| 2 | `02_species.py` | the species to place: tested species, key taxa (genus-level ones through representative species) and the species of the literature values |
| 3 | `03_tree.R` | the chronogram of Rabosky et al. (2018); synonyms resolved, missing species grafted at the crown of their genus, family or order as in FishPhyloMaker |
| 4 | `04a_extract_seqs.py`, `04b_genes.py`, `04c_ncbi_fetch.py` | mitochondrial sequences from MitoFish, gaps filled from GenBank; MiFish 12S, 12S, 16S, COI and cytochrome *b* located by BLAST. Run 04a → 04b → 04c → 04a → 04b |
| 5 | `05_dna_trees.sh`, `06_dna_dist.R` | MUSCLE/MAFFT alignments and FastTree trees; patristic distances |
| 6 | `07_cv.py` | one species, genus or family withheld at a time; the model against the surrogate hierarchy, the all-fish mean and the nearest relative |
| 7 | `09_strict_cv.py` (`09_run_strict.sh`), `10_strict_summary.py` | five folds grouped by family, hyperparameters re-estimated in each fold |
| 8 | `08_apply.py` | the 23 literature values as an external test; predictions for the key taxa; Equation (1) for the eight pollutants |
| 9 | `11_screen.py` | the same for the 112 pollutant entries of script 25 |
| 10 | `13_verdicts.py`, `14_fix_robust.py` | which values need adjustment: interval excluding 1, stable to dropping any key taxon, Benjamini–Hochberg q < 0.10 |
| 11 | `15_interval_calibration.py` | how wide the intervals should be, and how the counts depend on that |
| 12 | `12_figure.py` | summary figure |

`common.py` assembles the data; `out/` holds every result.

## Requirements

Python 3 with torch, pandas, numpy, scipy, biopython and regex; R with ape, phytools and fishtree;
mafft, muscle, FastTree and blastn on PATH. `03_tree.R` downloads the chronogram through the fishtree
package and `04c_ncbi_fetch.py` queries NCBI, so both need network access.

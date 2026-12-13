Hierarchical (empirical-Bayes) log-normal fish SSDs, Supplementary Text S3 and Table S8.

The shape parameter sigma of a fish SSD is borrowed across chemicals: log sigma_c ~ N(m_g, s^2), g = mode-of-action
group, fitted by maximum marginal likelihood over all fish datasets with at least three species; the mean is
integrated analytically and log sigma on a grid, so the posterior is exact.

Order: run scripts/06_toxicity_wqc.py, scripts/14_eq1_validation.py and phylo_model/01_records.py first, then
  01_chronic_records.py   acute and chronic fish cells (chronic: NOEC/LOEC/MATC, >= 21 d) -> out/cells_joint.tsv
  02_hb_ssd.py            priors, subsampling test, fish SSDs of the eight pollutants, fish-only SSD HC5 ratio of the
                          key taxa with and without surrogate error -> out/hb_*.tsv
Needs numpy, pandas, scipy and openpyxl.

# Patristic distances from the FastTree DNA trees (midpoint-rooted), labels with spaces.
args <- commandArgs(trailingOnly = FALSE)
setwd(dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)]))))
suppressMessages({library(ape); library(phytools)})
for (g in c("MiFish", "concat")) {
  tr <- midpoint.root(read.tree(sprintf("out/dna/%s.tre", g)))
  D <- cophenetic(tr); lab <- gsub("_", " ", rownames(D)); lab <- sub("^ASV  ", "ASV__", lab)
  dimnames(D) <- list(lab, lab)
  write.table(D, sprintf("out/dist_%s.tsv", g), sep = "\t", quote = FALSE, col.names = NA)
  cat(g, nrow(D), "taxa; median distance", round(median(D[upper.tri(D)]), 3), "\n")
}

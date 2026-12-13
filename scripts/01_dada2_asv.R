#!/usr/bin/env Rscript
# DADA2 denoising of MiFish-U merged reads (vendor QC: primer-trimmed, paired-end merged).
# Error models are learned per sequencing batch; ASVs are merged across batches before chimera removal.
# Run from anywhere: paths are resolved relative to this script.
suppressPackageStartupMessages(library(dada2))

args <- commandArgs(trailingOnly = FALSE)
script <- normalizePath(sub("^--file=", "", args[grep("^--file=", args)]))
FA <- dirname(dirname(script))
setwd(FA)
threads <- 20

ss <- read.delim("data/sample_sheet_MiFish.tsv", stringsAsFactors = FALSE)
out_dir <- "results/01_dada2"
filt_dir <- file.path(out_dir, "filtered")
dir.create(filt_dir, recursive = TRUE, showWarnings = FALSE)

ss$filt <- file.path(filt_dir, paste0(ss$sample, ".fastq.gz"))
track <- filterAndTrim(ss$fastq, ss$filt, maxN = 0, maxEE = 1, truncQ = 2,
                       minLen = 140, maxLen = 210, rm.phix = TRUE,
                       compress = TRUE, multithread = threads)
track <- data.frame(sample = ss$sample, input = track[, 1], filtered = track[, 2])
keep <- file.exists(ss$filt) & track$filtered > 0
ss <- ss[keep, ]

seqtabs <- list()
denoised <- c()
for (b in unique(ss$batch)) {
  s <- ss[ss$batch == b, ]
  set.seed(100)
  err <- learnErrors(s$filt, multithread = threads, nbases = 1e8, randomize = TRUE)
  dd <- dada(s$filt, err = err, multithread = threads, pool = "pseudo")
  if (nrow(s) == 1) dd <- setNames(list(dd), s$sample) else names(dd) <- s$sample
  st <- makeSequenceTable(dd)
  denoised <- c(denoised, rowSums(st))
  seqtabs[[b]] <- st
}
seqtab <- mergeSequenceTables(tables = seqtabs)
seqtab_nochim <- removeBimeraDenovo(seqtab, method = "consensus", multithread = threads)

track$denoised <- denoised[track$sample]
track$nonchim <- rowSums(seqtab_nochim)[track$sample]
write.table(track, file.path(out_dir, "read_tracking.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

seqs <- colnames(seqtab_nochim)
ids <- sprintf("ASV%05d", seq_along(seqs))
counts <- t(seqtab_nochim)
rownames(counts) <- ids
write.table(data.frame(ASV = ids, counts, check.names = FALSE),
            file.path(out_dir, "asv_counts_raw.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(paste0(">", ids, "\n", seqs), file.path(out_dir, "asv_raw.fasta"))
cat("ASVs after chimera removal:", length(seqs), "\n")
cat("Retained reads:", sum(seqtab_nochim), "of", sum(track$input), "\n")

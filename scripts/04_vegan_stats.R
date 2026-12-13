#!/usr/bin/env Rscript
# Beta diversity and community-environment associations.
# PCoA + PERMANOVA on Hellinger/Euclidean; Mantel (Bray-Curtis vs Euclidean of standardized env);
# Spearman among env; multi-factor PERMANOVA; db-RDA (Bray-Curtis); variation partitioning
# (Foundation: T, EC; Homeostasis: DO, pH; Stress: TN, NH3-N, TP, COD).
suppressPackageStartupMessages(library(vegan))
args <- commandArgs(trailingOnly = FALSE)
script <- normalizePath(sub("^--file=", "", args[grep("^--file=", args)]))
setwd(dirname(dirname(script)))
IN <- "results/03_community"; OUT <- "results/04_stats"
dir.create(OUT, showWarnings = FALSE)
set.seed(2025)

meta <- read.delim(file.path(IN, "sample_meta.tsv"), row.names = 1)
X <- as.matrix(read.delim(file.path(IN, "asv_matrix.tsv"), row.names = 1, check.names = FALSE))
E <- read.delim(file.path(IN, "env_matrix.tsv"), row.names = 1, check.names = FALSE)
meta$region <- factor(meta$region, levels = c("Kunming", "Beijing", "Ningbo", "Yinchuan"))

## ---- PCoA + PERMANOVA (all regions)
H <- decostand(X, "hellinger")
dH <- dist(H)
pc <- cmdscale(dH, k = 2, eig = TRUE)
ev <- pc$eig[pc$eig > 0]
write.table(data.frame(sample = rownames(X), region = meta$region, PC1 = pc$points[, 1], PC2 = pc$points[, 2]),
            file.path(OUT, "pcoa_scores.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
pv <- round(100 * pc$eig[1:2] / sum(ev), 2)
perm <- adonis2(dH ~ region, data = meta, permutations = 999)
disp <- permutest(betadisper(dH, meta$region), permutations = 999)
pw <- combn(levels(meta$region), 2, simplify = FALSE)
pw_res <- do.call(rbind, lapply(pw, function(p) {
  k <- meta$region %in% p
  a <- adonis2(dist(H[k, ]) ~ region, data = droplevels(meta[k, ]), permutations = 999)
  data.frame(pair = paste(p, collapse = " vs "), R2 = a$R2[1], F = a$F[1], p = a$`Pr(>F)`[1])
}))
pw_res$p_BH <- p.adjust(pw_res$p, "BH")
sink(file.path(OUT, "permanova_region.txt"))
cat("PCoA axis variance (%):", pv, "\n\n"); print(perm); cat("\nBetadisper:\n"); print(disp)
cat("\nPairwise PERMANOVA:\n"); print(pw_res)
sink()
write.table(pw_res, file.path(OUT, "permanova_pairwise.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

## ---- environment subset (samples with matched water-quality data)
k <- rownames(X) %in% rownames(E)
Xe <- X[k, ]; Xe <- Xe[, colSums(Xe) > 0]; me <- droplevels(meta[k, ])
Ee <- E[rownames(Xe), c("T", "EC", "DO", "pH", "TN", "NH3-N", "TP", "COD")]
Es <- as.data.frame(scale(Ee)); names(Es) <- make.names(names(Es))
dB <- vegdist(Xe, "bray")
cat("Env subset samples:", nrow(Xe), "regions:", levels(me$region), "\n")

mantel_row <- function(dcomm, envdf, label) {
  out <- data.frame()
  full <- mantel(dcomm, dist(scale(envdf)), method = "pearson", permutations = 999)
  out <- rbind(out, data.frame(group = label, variable = "All", r = full$statistic, p = full$signif))
  for (v in names(envdf)) {
    x <- envdf[[v]]
    if (sd(x) == 0) { out <- rbind(out, data.frame(group = label, variable = v, r = NA, p = NA)); next }
    m <- mantel(dcomm, dist(scale(x)), method = "pearson", permutations = 999)
    out <- rbind(out, data.frame(group = label, variable = v, r = m$statistic, p = m$signif))
  }
  out
}
mt <- mantel_row(dB, Ee, "All regions")
for (r in levels(me$region)) {
  kk <- me$region == r
  xr <- Xe[kk, ]; xr <- xr[, colSums(xr) > 0]
  mt <- rbind(mt, mantel_row(vegdist(xr, "bray"), Ee[kk, ], r))
}
write.table(mt, file.path(OUT, "mantel.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

sp <- cor(Ee, method = "spearman")
spp <- outer(seq_along(Ee), seq_along(Ee), Vectorize(function(i, j) cor.test(Ee[[i]], Ee[[j]], method = "spearman", exact = FALSE)$p.value))
dimnames(spp) <- dimnames(sp)
write.table(sp, file.path(OUT, "env_spearman_r.tsv"), sep = "\t", quote = FALSE)
write.table(spp, file.path(OUT, "env_spearman_p.tsv"), sep = "\t", quote = FALSE)

## multi-factor PERMANOVA (region + env, marginal)
mf <- adonis2(dist(decostand(Xe, "hellinger")) ~ region + T + EC + DO + pH + TN + NH3.N + TP + COD,
              data = cbind(me, Es), permutations = 999, by = "terms")
## db-RDA (Bray-Curtis) with forward-free full model; VIF reported
db <- capscale(Xe ~ T + EC + DO + pH + TN + NH3.N + TP + COD, data = Es, distance = "bray", add = "lingoes")
db_axes <- anova(db, by = "axis", permutations = 999)
db_terms <- anova(db, by = "margin", permutations = 999)
db_all <- anova(db, permutations = 999)
eig <- db$CCA$eig; tot <- db$tot.chi
write.table(data.frame(sample = rownames(Xe), region = me$region, scores(db, display = "sites", choices = 1:2)),
            file.path(OUT, "dbrda_sites.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(variable = rownames(scores(db, display = "bp", choices = 1:2)), scores(db, display = "bp", choices = 1:2)),
            file.path(OUT, "dbrda_biplot.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

## variation partitioning
vp <- varpart(dB, Es[, c("T", "EC")], Es[, c("DO", "pH")], Es[, c("TN", "NH3.N", "TP", "COD")])
fr <- vp$part$indfract
fr$fraction <- rownames(fr)
tot3 <- vp$part$fract
write.table(fr, file.path(OUT, "varpart_indfract.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(fraction = rownames(tot3), tot3), file.path(OUT, "varpart_fract.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
vp_test <- lapply(list(Foundation = c("T", "EC"), Homeostasis = c("DO", "pH"), Stress = c("TN", "NH3.N", "TP", "COD")),
                  function(v) anova(dbrda(as.formula(paste("dB ~", paste(v, collapse = "+"))), data = Es), permutations = 999))

sink(file.path(OUT, "env_models.txt"))
cat("== Multi-factor PERMANOVA (sequential terms)\n"); print(mf)
cat("\n== db-RDA overall\n"); print(db_all)
cat("\nConstrained axis % of total inertia:", round(100 * eig[1:2] / tot, 2), "\n")
cat("\n== db-RDA axes\n"); print(db_axes)
cat("\n== db-RDA marginal terms\n"); print(db_terms)
cat("\n== VIF\n"); print(vif.cca(db))
cat("\n== Varpart\n"); print(vp)
cat("\n== Group tests\n"); print(vp_test)
sink()
cat("PERMANOVA region R2 =", round(perm$R2[1], 4), "p =", perm$`Pr(>F)`[1], "; PCoA:", pv, "\n")
cat("Mantel overall r =", round(mt$r[1], 3), "p =", mt$p[1], "\n")
cat("db-RDA CAP1/2 % =", round(100 * eig[1:2] / tot, 2), "\n")
print(tot3)

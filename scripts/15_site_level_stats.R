#!/usr/bin/env Rscript
# Revision analyses of community structure that respect the sampling design.
# The site is the sampling unit: replicates of a site share coordinates and water chemistry.
#  1. Site-level tests: replicates pooled per site (mean of Hellinger-transformed profiles; Bray-Curtis on mean
#     relative abundance for the environmental tests); n = number of valid sites.
#  2. Replicate-level tests with restricted permutations (whole sites permuted, replicates kept together).
#  3. Region effect under conditions that reduce batch-related differences in depth and amplification:
#     rarefaction to 1,000 fish reads, presence/absence (Jaccard), taxon-level instead of ASV-level tables,
#     and sequencing depth as a covariate.
#  4. Environmental terms: marginal PERMANOVA, VIF, and tests with region partialled out.
suppressPackageStartupMessages({library(vegan); library(permute)})
args <- commandArgs(trailingOnly = FALSE)
script <- normalizePath(sub("^--file=", "", args[grep("^--file=", args)]))
setwd(dirname(dirname(script)))
IN <- "results/03_community"; OUT <- "results/15_site_level"
dir.create(OUT, showWarnings = FALSE)
set.seed(2026)
NP <- 9999

meta <- read.delim(file.path(IN, "sample_meta.tsv"), row.names = 1)
X <- as.matrix(read.delim(file.path(IN, "asv_matrix.tsv"), row.names = 1, check.names = FALSE))
TX <- as.matrix(read.delim(file.path(IN, "taxon_matrix.tsv"), row.names = 1, check.names = FALSE))
E <- read.delim(file.path(IN, "env_matrix.tsv"), row.names = 1, check.names = FALSE)
REG <- c("Kunming", "Beijing", "Ningbo", "Yinchuan")
meta$region <- factor(meta$region, levels = REG)
meta$site <- factor(meta$site)
stopifnot(all(rownames(X) == rownames(meta)), all(rownames(TX) == rownames(meta)))
depth <- rowSums(X)

res <- data.frame()
add <- function(analysis, unit, n, a, d = NULL, term = 1) {
  res <<- rbind(res, data.frame(analysis = analysis, unit = unit, n = n, term = rownames(a)[term], R2 = a$R2[term],
                                F = a$F[term], p = a$`Pr(>F)`[term],
                                betadisper_F = if (is.null(d)) NA else d$tab$F[1],
                                betadisper_p = if (is.null(d)) NA else d$tab$`Pr(>F)`[1]))
}
site_mean <- function(M) {
  S <- rowsum(M, meta$site) / as.vector(table(meta$site)[rownames(rowsum(M, meta$site))])
  S
}
smeta <- unique(meta[, c("site", "region")]); rownames(smeta) <- smeta$site

## ---- 1. site level
H <- decostand(X, "hellinger")
Hs <- site_mean(H); sm <- smeta[rownames(Hs), ]
a <- adonis2(dist(Hs) ~ region, data = sm, permutations = NP)
d <- permutest(betadisper(dist(Hs), sm$region), permutations = NP)
add("ASV, Hellinger/Euclidean", "site", nrow(Hs), a, d)
pw <- do.call(rbind, lapply(combn(REG, 2, simplify = FALSE), function(p) {
  k <- sm$region %in% p
  aa <- adonis2(dist(Hs[k, ]) ~ region, data = droplevels(sm[k, ]), permutations = NP)
  data.frame(pair = paste(p, collapse = " vs "), n_sites = sum(k), R2 = aa$R2[1], F = aa$F[1], p = aa$`Pr(>F)`[1])
}))
pw$p_BH <- p.adjust(pw$p, "BH")
write.table(pw, file.path(OUT, "permanova_pairwise_site.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
bd <- betadisper(dist(Hs), sm$region)
write.table(data.frame(region = names(tapply(bd$distances, sm$region, mean)),
                       n_sites = as.vector(table(sm$region)),
                       mean_distance_to_centroid = as.vector(tapply(bd$distances, sm$region, mean))),
            file.path(OUT, "dispersion_site.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

## ---- 2. replicate level, whole sites permuted (replicates never separated)
# sites have 1-3 valid replicates, so 'plots' permutations need equal sizes: use one randomly drawn replicate
# per site, repeated, and the balanced subset of sites with three valid replicates.
full <- names(which(table(meta$site) == 3))
kb <- meta$site %in% full
mb <- droplevels(meta[kb, ])
hb <- how(nperm = NP, plots = Plots(strata = mb$site, type = "free"), within = Within(type = "none"))
a <- adonis2(dist(H[kb, ]) ~ region, data = mb, permutations = hb)
add("ASV, Hellinger/Euclidean; sites with 3 replicates, whole-site permutation", "replicate", sum(kb), a)
one <- t(replicate(200, {
  pick <- tapply(seq_len(nrow(meta)), meta$site, function(i) if (length(i) == 1) i else sample(i, 1))
  aa <- adonis2(dist(H[pick, ]) ~ region, data = meta[pick, ], permutations = 999)
  c(aa$R2[1], aa$F[1], aa$`Pr(>F)`[1])
}))
res <- rbind(res, data.frame(analysis = "ASV, Hellinger/Euclidean; one random replicate per site (median of 200 draws)",
                             unit = "site", n = nlevels(meta$site), term = "region", R2 = median(one[, 1]),
                             F = median(one[, 2]), p = max(one[, 3]), betadisper_F = NA, betadisper_p = NA))

## ---- 3. batch-related checks (replicate level, free permutations, comparable with the main analysis)
a <- adonis2(dist(H) ~ region, data = meta, permutations = NP)
d <- permutest(betadisper(dist(H), meta$region), permutations = NP)
add("ASV, Hellinger/Euclidean (main analysis)", "replicate", nrow(H), a, d)
a <- adonis2(dist(H) ~ log10(depth) + region, data = cbind(meta, depth = depth), permutations = NP, by = "terms")
add("ASV, Hellinger/Euclidean; log10 depth fitted first", "replicate", nrow(H), a, NULL, 1)
add("ASV, Hellinger/Euclidean; log10 depth fitted first", "replicate", nrow(H), a, NULL, 2)
rar <- t(replicate(50, {
  R <- rrarefy(X, 1000)
  aa <- adonis2(dist(decostand(R, "hellinger")) ~ region, data = meta, permutations = 999)
  c(aa$R2[1], aa$F[1], aa$`Pr(>F)`[1])
}))
res <- rbind(res, data.frame(analysis = "ASV, rarefied to 1,000 fish reads (median of 50 rarefactions)", unit = "replicate",
                             n = nrow(X), term = "region", R2 = median(rar[, 1]), F = median(rar[, 2]), p = max(rar[, 3]),
                             betadisper_F = NA, betadisper_p = NA))
dj <- vegdist(X > 0, "jaccard", binary = TRUE)
add("ASV, presence/absence (Jaccard)", "replicate", nrow(X), adonis2(dj ~ region, data = meta, permutations = NP),
    permutest(betadisper(dj, meta$region), permutations = NP))
HT <- decostand(TX, "hellinger")
add("Taxon level, Hellinger/Euclidean", "replicate", nrow(TX), adonis2(dist(HT) ~ region, data = meta, permutations = NP),
    permutest(betadisper(dist(HT), meta$region), permutations = NP))
dtj <- vegdist(TX > 0, "jaccard", binary = TRUE)
add("Taxon level, presence/absence (Jaccard)", "replicate", nrow(TX), adonis2(dtj ~ region, data = meta, permutations = NP),
    permutest(betadisper(dtj, meta$region), permutations = NP))
HTs <- site_mean(HT)
add("Taxon level, Hellinger/Euclidean", "site", nrow(HTs), adonis2(dist(HTs) ~ region, data = sm, permutations = NP),
    permutest(betadisper(dist(HTs), sm$region), permutations = NP))
TPs <- (rowsum(TX, meta$site) > 0)[rownames(Hs), ]
dsj <- vegdist(TPs, "jaccard", binary = TRUE)
add("Taxon level, presence/absence (Jaccard)", "site", nrow(TPs), adonis2(dsj ~ region, data = sm, permutations = NP),
    permutest(betadisper(dsj, sm$region), permutations = NP))
write.table(res, file.path(OUT, "permanova_region_checks.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

# taxa shared among regions (taxon level): the regional signal is not carried by region-private ASVs alone
pres <- sapply(REG, function(r) colSums(TX[meta$region == r, , drop = FALSE] > 0) > 0)
shared <- data.frame(n_regions = 1:4, n_taxa = as.vector(table(factor(rowSums(pres), levels = 1:4))))
shared$read_share <- sapply(1:4, function(k) sum(TX[, rowSums(pres) == k]) / sum(TX))
write.table(shared, file.path(OUT, "taxa_shared_among_regions.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

## ---- 4. environment (site level; every site has one set of water-chemistry values)
rel <- X / rowSums(X)
Rs <- site_mean(rel)
Es <- unique(cbind(site = as.character(meta[rownames(E), "site"]), E))
rownames(Es) <- Es$site; Es <- Es[rownames(Rs), -1]
ok <- complete.cases(Es); Rs <- Rs[ok, ]; Es <- Es[ok, ]; sme <- droplevels(sm[rownames(Rs), ])
Z <- as.data.frame(scale(Es[, c("T", "EC", "DO", "pH", "TN", "NH3-N", "TP", "COD")])); names(Z) <- make.names(names(Z))
dBs <- vegdist(Rs, "bray")
vars <- names(Z)
mt <- do.call(rbind, lapply(c("All", vars), function(v) {
  de <- if (v == "All") dist(Z) else dist(Z[[v]])
  m <- mantel(dBs, de, permutations = NP)
  mp <- mantel.partial(dBs, de, dist(model.matrix(~ region - 1, sme)), permutations = NP)   # region partialled out
  data.frame(variable = v, n_sites = nrow(Z), mantel_r = m$statistic, p = m$signif,
             partial_r_given_region = mp$statistic, partial_p = mp$signif)
}))
write.table(mt, file.path(OUT, "mantel_site.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

dat <- cbind(sme, Z)
f_env <- as.formula(paste("dist(decostand(Rs, 'hellinger')) ~", paste(vars, collapse = " + ")))
f_all <- as.formula(paste("dist(decostand(Rs, 'hellinger')) ~ region +", paste(vars, collapse = " + ")))
seqm <- adonis2(f_all, data = dat, permutations = NP, by = "terms")
marg <- adonis2(f_all, data = dat, permutations = NP, by = "margin")
envonly <- adonis2(f_env, data = dat, permutations = NP, by = "margin")
tab <- data.frame(term = rownames(seqm), sequential_R2 = seqm$R2, sequential_p = seqm$`Pr(>F)`)
tab <- merge(tab, data.frame(term = rownames(marg), marginal_R2 = marg$R2, marginal_p = marg$`Pr(>F)`), all.x = TRUE, sort = FALSE)
tab <- merge(tab, data.frame(term = rownames(envonly), marginal_R2_without_region = envonly$R2,
                             marginal_p_without_region = envonly$`Pr(>F)`), all.x = TRUE, sort = FALSE)
write.table(tab, file.path(OUT, "permanova_env_site.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

db <- capscale(Rs ~ ., data = Z, distance = "bray", add = "lingoes")
dbc <- capscale(Rs ~ T + EC + DO + pH + TN + NH3.N + TP + COD + Condition(region), data = dat, distance = "bray", add = "lingoes")
vif <- vif.cca(db)
lmr <- sapply(vars, function(v) summary(lm(Z[[v]] ~ sme$region))$r.squared)   # share of each variable explained by region
write.table(data.frame(variable = names(vif), VIF = vif, R2_explained_by_region = lmr[names(vif)]),
            file.path(OUT, "env_vif_region.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
vp <- varpart(dBs, Z, model.matrix(~ region, sme)[, -1])
sink(file.path(OUT, "env_models_site.txt"))
cat("Sites with water chemistry:", nrow(Z), "\n\n== PERMANOVA, sequential (region first)\n"); print(seqm)
cat("\n== PERMANOVA, marginal (each term after all others, region included)\n"); print(marg)
cat("\n== PERMANOVA, marginal, environmental variables only\n"); print(envonly)
cat("\n== db-RDA (site level), overall\n"); print(anova(db, permutations = NP))
cat("\nConstrained axes % of total inertia:", round(100 * db$CCA$eig[1:2] / db$tot.chi, 2), "\n")
cat("\n== db-RDA marginal terms\n"); print(anova(db, by = "margin", permutations = NP))
cat("\n== partial db-RDA, region partialled out\n"); print(anova(dbc, permutations = NP))
cat("\n== partial db-RDA marginal terms\n"); print(anova(dbc, by = "margin", permutations = NP))
cat("\n== Variation partitioning: environment (X1) vs region (X2)\n"); print(vp)
sink()
print(res); print(pw); print(mt); print(tab); print(shared)
print(data.frame(VIF = vif, R2_region = lmr[names(vif)]))
print(vp$part$indfract)

## ---- 5. site-level ordinations and variation partitioning for Figs. 1e and 2 (no further random draws)
pco <- cmdscale(dist(Hs), k = 2, eig = TRUE)
write.table(data.frame(site = rownames(Hs), region = sm$region, PC1 = pco$points[, 1], PC2 = pco$points[, 2]),
            file.path(OUT, "pcoa_site.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(paste(round(100 * pco$eig[1:2] / sum(pco$eig[pco$eig > 0]), 2), collapse = " "), file.path(OUT, "pcoa_site_variance.txt"))
write.table(data.frame(site = rownames(Rs), region = sme$region, scores(db, display = "sites", choices = 1:2)),
            file.path(OUT, "dbrda_site_scores.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(variable = rownames(scores(db, display = "bp", choices = 1:2)), scores(db, display = "bp", choices = 1:2)),
            file.path(OUT, "dbrda_site_biplot.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
vpg <- varpart(dBs, Z[, c("T", "EC")], Z[, c("DO", "pH")], Z[, c("TN", "NH3.N", "TP", "COD")])
frg <- vpg$part$indfract; frg$fraction <- rownames(frg)
write.table(frg, file.path(OUT, "varpart_groups_site_indfract.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(fraction = rownames(vpg$part$fract), vpg$part$fract), file.path(OUT, "varpart_groups_site_fract.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
print(vpg)

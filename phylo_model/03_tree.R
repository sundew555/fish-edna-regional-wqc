# Place every target species on the Rabosky et al. (2018) fish chronogram (fishtreeoflife.org, 11,638 tips),
# following the FishPhyloMaker rule (Nakamura et al. 2021): species in the tree keep their tip; a missing species is
# inserted at the crown node of its genus (half of the terminal branch if the genus has one tip), else of its family
# (Fish Tree of Life taxonomy), else of its order. Synonyms are resolved to the names used in the tree first.
# Outputs: out/tree_targets.tre, out/dist_tree.tsv (patristic distance, Myr), out/tree_placement.tsv
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
setwd(here)
suppressMessages({library(ape); library(phytools)})
tr <- read.tree("data/actinopt_chronogram.tre")
pfc <- read.csv("data/PFC_taxonomy.csv"); pfc$tip <- gsub(" ", "_", pfc$genus.species)
sp <- read.delim("out/species.tsv")
key <- read.delim("out/key_taxa.tsv")
SYN <- c("Acipenser oxyrhynchus"="Acipenser oxyrinchus", "Anabas scandens"="Anabas testudineus",
  "Barbus arulius"="Dawkinsia arulius", "Barbus conchonius"="Pethia conchonius", "Barbus dorsalis"="Puntius dorsalis",
  "Barbus guganio"="Pethia guganio", "Barbus javanicus"="Barbonymus gonionotus", "Barbus sharpeyi"="Mesopotamichthys sharpeyi",
  "Barbus stigma"="Puntius sophore", "Barbus ticto"="Pethia ticto", "Candidia barbatus"="Candidia barbata",
  "Catostomus commersoni"="Catostomus commersonii", "Cichlasoma managuense"="Parachromis managuensis",
  "Cichlasoma nigrofasciatum"="Amatitlania nigrofasciata", "Clarias lazera"="Clarias gariepinus",
  "Cottus bairdi"="Cottus bairdii", "Danio devario"="Devario devario", "Danio malabaricus"="Devario malabaricus",
  "Gymnocephalus cernuus"="Gymnocephalus cernua", "Leuciscus cephalus"="Squalius cephalus",
  "Nemacheilus botia"="Acanthocobitis botia", "Notropis ludibundis"="Notropis stramineus",
  "Oncorhynchus aguabonita"="Oncorhynchus mykiss", "Onychostoma barbata"="Onychostoma barbatum",
  "Pangasius hypophthalmus"="Pangasianodon hypophthalmus", "Prochilodus scrofa"="Prochilodus lineatus",
  "Puntius sarana"="Systomus sarana", "Puntius tetrazona"="Puntigrus tetrazona", "Rasbora heteromorpha"="Trigonostigma heteromorpha",
  "Tilapia aurea"="Oreochromis aureus", "Tilapia guineensis"="Coptodon guineensis", "Tilapia hornorum"="Oreochromis urolepis",
  "Tilapia melanopleura"="Coptodon rendalli", "Tilapia rendalli"="Coptodon rendalli", "Trichogaster pectoralis"="Trichopodus pectoralis",
  "Trichogaster trichopterus"="Trichopodus trichopterus", "Xiphophorus helleri"="Xiphophorus hellerii",
  "Colisa fasciata"="Trichogaster fasciata", "Erimonax monachus"="Cyprinella monacha", "Gibelion catla"="Catla catla",
  "Noemacheilus denisonii"="Sahyadria denisonii", "Noemacheilus montanus"="Schistura montana", "Nuria danrica"="Esomus danrica",
  "Pseudambassis ranga"="Parambassis ranga", "Jenynsia multidentata"="Jenynsia lineata")
targets <- data.frame(name = sp$species_name, family_local = sp$family, stringsAsFactors = FALSE)
gk <- key[key$rep == "GENUS", ]
if (nrow(gk)) targets <- rbind(targets, data.frame(name = paste(gk$genus, "GENUS"), family_local = gk$family))
targets$tree_name <- ifelse(targets$name %in% names(SYN), SYN[targets$name], targets$name)
targets$tip <- gsub(" ", "_", targets$tree_name)
targets$level <- NA_character_
H <- max(node.depth.edgelength(tr))
height <- function(tr, node) H - node.depth.edgelength(tr)[node]
tip_family <- setNames(pfc$family, pfc$tip)
graft <- function(tr, newtip, members) {
  if (length(members) == 1) {
    i <- which(tr$tip.label == members); e <- which(tr$edge[, 2] == i); L <- tr$edge.length[e]
    bind.tip(tr, newtip, edge.length = L / 2, where = i, position = L / 2)
  } else {
    nd <- getMRCA(tr, members); bind.tip(tr, newtip, edge.length = height(tr, nd), where = nd)
  }
}
for (k in seq_len(nrow(targets))) {
  tp <- targets$tip[k]; g <- sub("_.*", "", tp)
  if (tp %in% tr$tip.label) { targets$level[k] <- if (targets$name[k] != targets$tree_name[k]) "tip(synonym)" else "tip"; next }
  if (grepl("_GENUS$", tp)) tp <- targets$tip[k]
  cong <- tr$tip.label[sub("_.*", "", tr$tip.label) == g & !grepl("_GENUS$", tr$tip.label)]
  if (length(cong)) { tr <- graft(tr, tp, cong); targets$level[k] <- "genus"; next }
  fam <- pfc$family[pfc$genus == g][1]; if (is.na(fam)) fam <- targets$family_local[k]
  fm <- tr$tip.label[tip_family[tr$tip.label] %in% fam]
  if (length(fm)) { tr <- graft(tr, tp, fm); targets$level[k] <- paste0("family:", fam); next }
  ord <- pfc$order[pfc$family == fam][1]
  om <- tr$tip.label[pfc$order[match(tr$tip.label, pfc$tip)] %in% ord]
  tr <- graft(tr, tp, om); targets$level[k] <- paste0("order:", ord)
}
sub_tr <- keep.tip(tr, unique(targets$tip))
write.tree(sub_tr, "out/tree_targets.tre")
D <- cophenetic(sub_tr)
D <- D[targets$tip, targets$tip]; dimnames(D) <- list(targets$name, targets$name)
write.table(D, "out/dist_tree.tsv", sep = "\t", quote = FALSE, col.names = NA)
write.table(targets, "out/tree_placement.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
print(table(sub(":.*", "", targets$level)))
cat("ultrametric:", is.ultrametric(sub_tr, tol = 1e-3), " root age:", round(max(node.depth.edgelength(sub_tr)), 1), "Myr\n")

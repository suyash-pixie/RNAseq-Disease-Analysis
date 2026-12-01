
suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
  library(ggplot2)
  library(pheatmap)
})

args <- commandArgs(trailingOnly = TRUE)
work <- if (length(args) >= 1) normalizePath(args[1], mustWork = TRUE) else normalizePath(".", mustWork = TRUE)
data_dir <- if (file.exists(file.path(work, "data", "gene_counts_NCBI.tsv"))) file.path(work, "data") else work
out <- file.path(data_dir, "results_NCBI")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

# Load results and data
res <- read.csv(file.path(out, "DEG_all_NCBI.csv"))
res$PValue <- res$P.Value
counts <- read.delim(
  file.path(data_dir, "gene_counts_NCBI.tsv"),
  row.names = 1, check.names = FALSE
)
meta <- read.delim(file.path(data_dir, "coldata_NCBI.tsv"))
rownames(meta) <- meta$geo_accession

# Volcano plot
res$group <- res$significance

p <- ggplot(res, aes(logFC, -log10(PValue), color = group)) +
  geom_point(alpha = 0.55, size = 0.8) +
  scale_color_manual(values = c(
    "Up" = "#D73027",
    "Down" = "#4575B4",
    "Not significant" = "grey75"
  )) +
  theme_minimal() +
  labs(
    title = "Differential Gene Expression: Severe COVID-19 vs Control",
    x = "log2 Fold Change",
    y = "-log10(P-value)",
    color = "Expression"
  )

ggsave(file.path(out, "volcano_NCBI.png"), p,
       width = 9, height = 7, dpi = 300)

# PCA using log-CPM values
y <- DGEList(counts = as.matrix(counts[, rownames(meta)]))
keep <- filterByExpr(y, group = meta$condition)
y <- y[keep, , keep.lib.sizes = FALSE]
y <- calcNormFactors(y)

logcpm <- cpm(y, log = TRUE, prior.count = 2)
pca <- prcomp(t(logcpm), scale. = FALSE)

pca_df <- data.frame(
  PC1 = pca$x[, 1],
  PC2 = pca$x[, 2],
  condition = meta$condition
)

p2 <- ggplot(pca_df, aes(PC1, PC2, color = condition)) +
  geom_point(size = 3, alpha = 0.8) +
  theme_minimal() +
  labs(title = "PCA of RNA-seq Samples")

ggsave(file.path(out, "PCA_NCBI.png"), p2,
       width = 8, height = 6, dpi = 300)

# Heatmap of top 30 genes by adjusted p-value
top_ids <- head(res$gene_id[order(res$adj.P.Val)], 30)

top_ids <- intersect(as.character(top_ids), rownames(logcpm))

if (length(top_ids) < 2) {
  stop("Too few matching gene IDs for heatmap.")
}

hm <- logcpm[top_ids, , drop = FALSE]


annotation <- data.frame(condition = meta$condition)
rownames(annotation) <- rownames(meta)

png(file.path(out, "top30_heatmap_NCBI.png"),
    width = 1800, height = 1400, res = 180)

pheatmap(
  hm,
  scale = "row",
  annotation_col = annotation,
  show_colnames = FALSE,
  fontsize_row = 7,
  main = "Top 30 Differentially Expressed Genes"
)

dev.off()

cat("Plots saved successfully in:", out, "\n")

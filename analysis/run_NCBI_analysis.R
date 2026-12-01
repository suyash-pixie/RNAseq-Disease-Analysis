
suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
})

args <- commandArgs(trailingOnly = TRUE)
work <- if (length(args) >= 1) normalizePath(args[1], mustWork = TRUE) else normalizePath(".", mustWork = TRUE)
data_dir <- if (file.exists(file.path(work, "data", "gene_counts_NCBI.tsv"))) file.path(work, "data") else work
out <- file.path(data_dir, "results_NCBI")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

counts <- read.delim(
  file.path(data_dir, "gene_counts_NCBI.tsv"),
  row.names = 1,
  check.names = FALSE
)

meta <- read.delim(
  file.path(data_dir, "coldata_NCBI.tsv"),
  check.names = FALSE
)

rownames(meta) <- meta$geo_accession
counts <- as.matrix(counts[, rownames(meta), drop = FALSE])
storage.mode(counts) <- "integer"

meta$condition <- factor(
  meta$condition,
  levels = c("Control", "Severe_COVID19")
)

y <- DGEList(counts = counts)
keep <- filterByExpr(y, group = meta$condition)
y <- y[keep, , keep.lib.sizes = FALSE]
y <- calcNormFactors(y, method = "TMM")

design <- model.matrix(~0 + condition, data = meta)
colnames(design) <- c("Control", "Severe_COVID19")

v <- voom(y, design, plot = FALSE)
fit <- lmFit(v, design)

contrast <- makeContrasts(
  Severe_COVID19 - Control,
  levels = design
)

fit <- contrasts.fit(fit, contrast)
fit <- eBayes(fit)

results <- topTable(fit, number = Inf, sort.by = "P")
results$gene_id <- rownames(results)

results$significance <- ifelse(
  results$adj.P.Val < 0.05 & abs(results$logFC) >= 1,
  ifelse(results$logFC > 0, "Up", "Down"),
  "Not significant"
)

write.csv(
  results,
  file.path(out, "DEG_all_NCBI.csv"),
  row.names = FALSE
)

cat("Genes tested:", nrow(results), "\n")
cat("Significant DEGs:", sum(results$significance != "Not significant"), "\n")
cat("Upregulated:", sum(results$significance == "Up"), "\n")
cat("Downregulated:", sum(results$significance == "Down"), "\n")

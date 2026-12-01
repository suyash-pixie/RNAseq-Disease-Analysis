
suppressPackageStartupMessages({
 library(edgeR)
 library(limma)
 library(ggplot2)
 library(pheatmap)
})

work <- commandArgs(trailingOnly=TRUE)[1]
out <- file.path(work, "results")
dir.create(out, showWarnings=FALSE, recursive=TRUE)

cts <- read.delim(file.path(work,"gene_counts_selected.tsv"),
                  row.names=1, check.names=FALSE)
cd <- read.delim(file.path(work,"coldata.tsv"),
                  check.names=FALSE)
rownames(cd) <- cd$sample

if (anyDuplicated(cd$sample)) stop("Duplicate sample names in coldata.tsv")
if (!all(cd$sample %in% colnames(cts))) stop("Metadata samples missing from expression matrix")

cd$condition <- factor(cd$condition,
                       levels=c("Control","Severe_COVID19"))
if (anyNA(cd$condition)) stop("Unexpected condition label in coldata.tsv")

cts <- as.matrix(cts[,rownames(cd),drop=FALSE])
storage.mode(cts) <- "double"

# EdgeR filtering and TMM normalization
y <- DGEList(counts=cts, samples=cd)
keep <- filterByExpr(y, group=cd$condition)
y <- y[keep,,keep.lib.sizes=FALSE]
y <- calcNormFactors(y, method="TMM")

# Voom transformation and linear modelling
design <- model.matrix(~0+condition, data=cd)
colnames(design) <- c("Control","Severe_COVID19")

v <- voom(y, design, plot=FALSE)
fit <- lmFit(v, design)

contrast <- makeContrasts(
  Severe_COVID19-Control,
  levels=design
)

fit <- contrasts.fit(fit, contrast)
fit <- eBayes(fit)

# Complete differential expression table
tab <- topTable(fit, number=Inf, sort.by="P")
tab$gene_id <- rownames(tab)
tab$significance <- ifelse(
  tab$adj.P.Val < 0.05 & abs(tab$logFC) >= 1,
  ifelse(tab$logFC > 0, "Up", "Down"),
  "Not significant"
)

write.csv(tab, file.path(out,"differential_expression_all.csv"),
          row.names=FALSE)

sig <- subset(tab, significance!="Not significant")
write.csv(sig, file.path(out,"DEGs_significant.csv"),row.names=FALSE)
write.csv(subset(tab,significance=="Up"),
          file.path(out,"DEGs_upregulated.csv"),row.names=FALSE)
write.csv(subset(tab,significance=="Down"),
          file.path(out,"DEGs_downregulated.csv"),row.names=FALSE)

# Normalized expression
write.csv(v$E, file.path(out,"normalized_expression_voom.csv"))

# PCA
pca <- prcomp(t(v$E), scale.=FALSE)
pca_df <- data.frame(pca$x[,1:2], condition=cd$condition,
                     sample=rownames(cd))

p <- ggplot(pca_df,aes(PC1,PC2,color=condition,label=sample))+
 geom_point(size=3)+geom_text(vjust=-0.7,size=2.5)+theme_bw()+
 labs(title="PCA: Severe COVID-19 vs Healthy controls")

ggsave(file.path(out,"PCA.png"),p,width=8,height=6,dpi=160)

# Sample distance heatmap
png(file.path(out,"sample_distance_heatmap.png"),1200,1000)
pheatmap(as.matrix(dist(t(v$E))),
         annotation_col=data.frame(condition=cd$condition,
                                   row.names=rownames(cd)))
dev.off()

# Volcano plot
vol <- ggplot(tab,aes(logFC,-log10(pmax(adj.P.Val,1e-300)),
                      color=significance))+
 geom_point(alpha=.65,size=1)+
 geom_vline(xintercept=c(-1,1),linetype=2)+
 geom_hline(yintercept=-log10(.05),linetype=2)+
 theme_bw()+labs(x="Log2 fold change",y="-Log10 adjusted p-value")

ggsave(file.path(out,"volcano.png"),vol,width=8,height=6,dpi=160)

# MA plot
png(file.path(out,"MA_plot.png"),1000,800)
plotMD(fit, status=decideTests(fit))
abline(h=c(-1,1),col="red",lty=2)
dev.off()

# Top-gene heatmap
top <- head(rownames(tab)[!is.na(tab$adj.P.Val)],30)
if(length(top)>=2) {
 png(file.path(out,"top_gene_heatmap.png"),1200,1000)
 pheatmap(v$E[top,,drop=FALSE],scale="row",
          annotation_col=data.frame(condition=cd$condition,
                                    row.names=rownames(cd)))
 dev.off()
}

# Summary statistics
summary_table <- data.frame(
 metric=c("Total samples","Healthy controls","Severe COVID-19",
          "Genes tested","Significant DEGs","Upregulated","Downregulated"),
 value=c(ncol(cts),sum(cd$condition=="Control"),
         sum(cd$condition=="Severe_COVID19"),nrow(tab),
         nrow(sig),sum(sig$significance=="Up"),
         sum(sig$significance=="Down"))
)

write.csv(summary_table,file.path(out,"summary_counts.csv"),
          row.names=FALSE)

cat("\nDifferential expression analysis completed.\n")
print(summary_table)

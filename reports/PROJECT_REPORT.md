# RNA-Seq Based Differential Gene Expression Analysis for Identification of Disease-Associated Genes

## Abstract

This project analyses publicly available RNA-sequencing data from GEO accession GSE171110 to compare healthy controls with severe COVID-19 samples. A uniformly reprocessed NCBI gene-count matrix was aligned to 54 sample records (10 controls and 44 severe COVID-19). Differential expression was performed using an edgeR/limma-voom workflow. The supplied analysis reports 18,960 tested genes and 3,673 genes meeting the stated thresholds (adjusted p-value < 0.05 and absolute log2 fold change >= 1), comprising 2,065 higher and 1,608 lower in the severe COVID-19 group. A Streamlit application was developed to explore the differential-expression output, evaluate exploratory machine-learning classifiers, and prioritise candidate genes using statistical and model-derived evidence.

## Objectives

1. Analyse publicly available RNA-seq count data for healthy and severe COVID-19 groups.
2. Identify genes with differential expression between the groups.
3. Visualise sample structure and differential-expression patterns.
4. Build exploratory classifiers to distinguish the two study groups.
5. Develop an ML-assisted gene-prioritisation interface and a deployable Streamlit application.

## Dataset and sample design

- GEO accession: GSE171110.
- Samples: 54 total; 10 Control and 44 Severe_COVID19.
- Count matrix: NCBI reprocessed gene-level integer counts; 39,376 rows (GeneID) by 54 GEO sample columns.
- Metadata: 54 unique GEO accessions; the count matrix columns were reordered to match metadata.
- Gene identifiers: Entrez Gene IDs.

## Differential-expression workflow

The NCBI integer count matrix was filtered with edgeR `filterByExpr`, normalised using TMM library-size factors, transformed using limma-voom, and analysed with a linear model contrasting Severe_COVID19 against Control. Empirical Bayes moderation was applied. Significance was defined for the reported DEG classification as adjusted p-value < 0.05 and |log2 fold change| >= 1.

### Reported results

| Metric | Result |
|---|---:|
| Genes tested | 18,960 |
| Significant DEGs | 3,673 |
| Higher in severe COVID-19 | 2,065 |
| Lower in severe COVID-19 | 1,608 |

The project archive contains the complete DEG table, volcano plot, PCA plot and top-30-gene heatmap. The older expression workflow and its enrichment outputs are preserved separately under `data/legacy_results`; they are not represented as enrichment results for the NCBI count matrix.

## Machine-learning methods

The application converts integer counts to log2(CPM + 1), removes genes with zero across-sample variance, and trains two classifiers:

- Class-balanced logistic regression with univariate feature selection and standardisation.
- Class-balanced random forest with univariate feature selection.

A stratified five-fold cross-validation design is used. Feature selection is included inside the scikit-learn pipeline and is therefore re-fitted within each training fold. Out-of-fold predictions are used for confusion-matrix and ROC displays. After evaluation, a final model is fitted on all 54 samples and can be downloaded. Model artifacts are included under `models/`.

### Observed cross-validation metrics

| Model | Accuracy | Balanced accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 0.907 | 0.943 | 0.938 | 0.978 |
| Random forest | 0.962 | 0.938 | 0.976 | 0.967 |

These metrics are exploratory only. They are estimates from partitions of one small cohort, not independent external validation. Their apparently high values may reflect strong cohort-specific structure, confounding, or sampling variability. They must not be interpreted as clinical performance.

## ML-assisted gene prioritisation

The application combines differential-expression evidence (adjusted p-value and absolute log2 fold change) with feature importance from a selected classifier. The prioritisation score is a transparent heuristic, not a causal model. Feature importance is calculated after fitting on the full cohort and is therefore exploratory/in-sample. Candidate genes require independent biological review and external validation.

## Application and deployment

The Streamlit app provides:

- Dataset overview and sample counts.
- Interactive DEG filtering and visualisation.
- Logistic-regression and random-forest cross-validation.
- Downloadable trained model artifacts and out-of-fold prediction tables.
- ML-assisted candidate-gene ranking and CSV export.
- Data validation and methodological limitations.

Run locally using `pip install -r requirements.txt` followed by `streamlit run app.py`, or build and run the supplied Dockerfile.

## Limitations

1. The cohort is small and imbalanced (10 controls, 44 severe COVID-19).
2. No independent external validation cohort is included.
3. Model performance may be affected by confounding, batch effects, and sample-specific structure.
4. Gene prioritisation does not demonstrate causality or clinical biomarker validity.
5. The current application displays precomputed differential-expression results; it does not execute the R differential-expression workflow from the web interface.
6. Gene symbols are not inferred from Entrez identifiers without a verified annotation source.
7. Legacy enrichment outputs belong to the earlier expression workflow and are not claimed as enrichment results for the NCBI analysis.

## Conclusion

The project provides a reproducible analysis record and a deployable research application integrating RNA-seq result exploration with exploratory machine learning. The application demonstrates how differential-expression statistics and ML-based feature evidence can support candidate-gene review. Independent cohort validation and further biological annotation are required before making robust disease-biomarker claims.

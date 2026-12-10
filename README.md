# RNA-Seq Disease Analysis Platform

A deployable Streamlit research application for the GSE171110 RNA-seq study (healthy controls vs severe COVID-19). It combines precomputed differential-expression outputs with two exploratory ML functions: disease-group classification and disease-associated gene prioritisation.

## Included features

- Bundled NCBI reprocessed integer count matrix and aligned sample metadata (54 samples; 10 controls, 44 severe COVID-19).
- Differential-expression result browser with adjustable FDR and fold-change thresholds.
- Volcano/PCA/heatmap visualisation from the bundled NCBI analysis.
- Logistic-regression and random-forest classifiers with stratified cross-validation. Feature selection is fitted inside each CV fold.
- Downloadable fitted classifier (`.joblib`) and cross-validation metrics.
- Prediction interface for one or more uploaded raw-count samples using the bundled GSE171110 model artifacts (requires matching Entrez Gene IDs and compatible preprocessing).
- Gene prioritisation using a percentile-based score combining adjusted-p-value rank (40%), absolute log2 fold-change rank (30%) and model-derived feature-importance rank (30%).
- Upload mode for another count matrix and metadata file following the same schema.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Run with Docker

```bash
docker build -t rnaseq-disease-platform .
docker run --rm -p 8501:8501 rnaseq-disease-platform
```

Then open http://localhost:8501.

## Data files

- `data/gene_counts_NCBI.tsv`: integer gene counts, GeneID rows and GEO accession columns.
- `data/coldata_NCBI.tsv`: sample metadata; `geo_accession` and `condition` are required.
- `data/results_NCBI/DEG_all_NCBI.csv`: precomputed edgeR/limma-voom differential-expression table.
- `data/results_NCBI/*.png`: NCBI analysis figures.
- `data/legacy_results/`: earlier workflow outputs preserved for traceability; these are not mixed into the NCBI result view.

## ML methods and interpretation

### Classification

The app converts counts to log2(CPM + 1), then evaluates either class-balanced logistic regression or random forest with stratified cross-validation. `SelectKBest` feature selection is part of the sklearn pipeline, so it is refitted within each training fold. The app reports mean fold-wise accuracy, balanced accuracy, F1 and ROC-AUC, alongside an out-of-fold confusion matrix and a ROC curve calculated from pooled out-of-fold probabilities. The pooled ROC-curve AUC can differ from the mean of fold-wise ROC-AUC values. It then fits a final model on all supplied samples and offers it for download.

The app also accepts a new raw-count matrix for prediction with a bundled model, provided the expected gene IDs and compatible count processing are present. The final model is a research demonstration, not a clinically validated diagnostic. The cohort is small and imbalanced (10 controls and 44 severe cases); cross-validation estimates are uncertain and external validation is required. The selected features from the final all-sample fit are descriptive and are not an unbiased feature-discovery result.

### Gene prioritisation

Genes are ranked using a percentile-based score: adjusted-p-value evidence contributes 40%, absolute log2 fold change contributes 30%, and model-derived feature importance contributes 30%. The feature-importance component is fitted on all available samples, so the resulting ranking is an in-sample candidate-review aid rather than an independently validated prediction or causal model. The supplied gene IDs are Entrez Gene IDs; the app does not invent gene symbols.

## Differential expression provenance

The bundled NCBI matrix was downloaded from the NCBI GEO RNA-seq counts endpoint for GSE171110 and contains 39,376 genes and 54 GEO sample columns. The project metadata aligns all 54 accessions. The bundled DEG result contains 18,960 tested genes and uses the thresholds adjusted p-value < 0.05 and |log2 fold change| >= 1 for the reported significant set (3,673 genes: 2,065 higher and 1,608 lower in severe COVID-19).

The app displays the supplied differential-expression results; it does not execute the R edgeR/limma workflow. The R scripts are retained in `analysis/` for reproducibility and should be run in an R environment with edgeR and limma installed.

## Re-run differential expression in R

```bash
Rscript analysis/run_NCBI_analysis.R .
```

The script expects `gene_counts_NCBI.tsv` and `coldata_NCBI.tsv` in the project data directory; see the script header and edit `work` if running elsewhere.

## Project limitations

- Small cohort and strong group imbalance; model performance can be optimistic or unstable.
- No independent external validation cohort is bundled.
- No causal inference is performed.
- No transcript-level Salmon quantifications are included in this app package.
- Existing legacy enrichment outputs are retained separately and are not claimed as enrichment of the NCBI DEG set.
- Clinical use is not supported.

## Suggested deployment

Deploy to Streamlit Community Cloud by pushing this folder to a GitHub repository, selecting `app.py` as the entry point, and using `requirements.txt`. Keep the data files in the repository or use private storage if dataset redistribution restrictions apply. Alternatively use Docker on a server.

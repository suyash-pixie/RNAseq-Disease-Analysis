from pathlib import Path
import io, json, warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Warm neutral styling shared by the app's Matplotlib figures.
import seaborn as sns

from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
import zipfile

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = DATA / "results_NCBI"

# Consistent study-group colours in sample-level plots.
GROUP_COLORS = {"Control": "#2874A6", "Severe_COVID19": "#C0392B"}

st.set_page_config(page_title="Severe COVID-19 | RNA-Seq Explorer", page_icon="🧬", layout="wide")
st.markdown("""
<style>
:root {
  --obsidian: #0F172A;
  --ice-blue: #38BDF8;
  --teal: #2DD4BF;
  --frost: #E2E8F0;
  --warm-bg: #F3F1EB;
  --warm-panel: #FAF9F5;
  --warm-line: #DDDCD5;
  --muted: #667085;
}
.stApp {
  background:
    radial-gradient(ellipse at 8% 0%, rgba(56,189,248,.09), transparent 34%),
    radial-gradient(ellipse at 94% 4%, rgba(45,212,191,.08), transparent 28%),
    linear-gradient(145deg, #F8F6F0 0%, #F3F1EB 58%, #ECEDE8 100%);
  color: var(--obsidian);
}
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent; color: var(--obsidian); }
.block-container { padding-top: 2.1rem; padding-bottom: 3rem; max-width: 1500px; }
h1 { color: var(--obsidian); letter-spacing: -0.045em; font-weight: 760; line-height: 1.08; padding-bottom: .25rem; }
h2, h3 { color: #176B78; letter-spacing: -0.025em; font-weight: 680; }
p, li, label, [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] { color: var(--obsidian); }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted); }
[data-testid="stTabs"] { margin-top: .6rem; border-bottom: 1px solid var(--warm-line); }
[data-testid="stTabs"] button[role="tab"] {
  color: #526174; font-weight: 650; padding: .75rem 1rem;
  border-radius: 9px 9px 0 0; transition: background .18s ease, color .18s ease;
}
[data-testid="stTabs"] button[role="tab"]:hover { background: rgba(56,189,248,.12); color: #176B91; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #087F78; border-bottom-color: var(--teal); }
[data-testid="stMetric"] {
  background: linear-gradient(145deg, #172338, #0F172A);
  color: #E2E8F0 !important; border: 1px solid rgba(148,163,184,.24);
  border-top: 3px solid var(--teal); padding: 1rem 1.05rem;
  border-radius: 13px; box-shadow: 0 7px 20px rgba(15,23,42,.12);
}
[data-testid="stMetric"] * { color: #E2E8F0 !important; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
  color: #B8C5D6 !important; font-weight: 600;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
  color: #E2E8F0 !important; font-weight: 740; letter-spacing: -.035em;
}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * { color: #B8C5D6 !important; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0F172A, #142238 72%, #182B40);
  border-right: 1px solid rgba(148,163,184,.20);
}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: var(--frost); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: var(--teal); }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #A7B4C7; }
.stButton > button, .stDownloadButton > button,
[data-testid="stBaseButton-secondary"] {
  color: #0F172A !important; background: #FAF9F5 !important;
  border-radius: 10px; font-weight: 650; border: 1px solid #C9D6D9 !important;
  transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease;
}
.stButton > button *, .stDownloadButton > button *,
[data-testid="stBaseButton-secondary"] * { color: #0F172A !important; }
.stButton > button:hover, .stDownloadButton > button:hover {
  color: #0F172A !important; transform: translateY(-1px); border-color: var(--teal) !important;
  box-shadow: 0 5px 16px rgba(45,212,191,.15);
}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(100deg, #0F172A, #174A63) !important;
  border: 1px solid rgba(56,189,248,.65) !important; color: #FFFFFF !important;
}
.stButton > button[kind="primary"] *, [data-testid="stBaseButton-primary"] * {
  color: #FFFFFF !important;
}
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
  background: #FAF9F5 !important; border-color: #AEBFC8 !important; color: #0F172A !important;
}
[data-baseweb="select"] *, [data-baseweb="input"] *, [data-baseweb="textarea"] * {
  color: #0F172A !important;
}
[data-baseweb="popover"], [data-baseweb="menu"],
[data-baseweb="popover"] *, [role="option"] {
  background: #FAF9F5 !important; color: #0F172A !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
  background: #0F172A !important; border: 2px solid #2DD4BF !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
  background: #2DD4BF !important;
}
[data-testid="stSlider"] [data-testid="stTickBar"] { color: #475569 !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--warm-line); border-radius: 11px; overflow: hidden;
}
[data-testid="stExpander"] { border: 1px solid var(--warm-line); border-radius: 11px; background: rgba(250,249,245,.82); }
[data-testid="stAlert"] { border-radius: 11px; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div {
  background: #FAF9F5; border-color: #C9D6D9; color: var(--obsidian);
}
[data-baseweb="popover"], [data-baseweb="menu"] { background: #FAF9F5; color: var(--obsidian); }
hr { border-color: var(--warm-line); }
@media (max-width: 700px) {
  .block-container { padding-top: 1.2rem; }
  h1 { font-size: 2rem; }
  [data-testid="stTabs"] button[role="tab"] { padding: .55rem .55rem; }
}
</style>
""", unsafe_allow_html=True)
st.title("Severe COVID-19 | RNA-Seq Explorer")
st.caption("GSE171110 · 54 samples · Differential expression, model evaluation and pathway analysis")

@st.cache_data(show_spinner=False)
def load_default():
    counts = pd.read_csv(DATA / "gene_counts_NCBI.tsv", sep="\t", index_col=0)
    meta = pd.read_csv(DATA / "coldata_NCBI.tsv", sep="\t")
    deg = pd.read_csv(RESULTS / "DEG_all_NCBI.csv")
    return counts, meta, deg


def parse_uploads(count_file, meta_file, deg_file):
    counts = pd.read_csv(count_file, sep="\t", index_col=0)
    meta = pd.read_csv(meta_file, sep="\t")
    deg = pd.read_csv(deg_file) if deg_file is not None else pd.DataFrame()
    return counts, meta, deg

with st.sidebar:
    st.header("Study workspace")
    st.caption("GSE171110 · Severe COVID-19 vs healthy controls")
    use_uploaded = st.toggle("Use a custom dataset", value=False)
    if use_uploaded:
        count_file = st.file_uploader("Gene counts TSV (genes × samples)", type=["tsv", "txt"])
        meta_file = st.file_uploader("Metadata TSV", type=["tsv", "txt"])
        deg_file = st.file_uploader("Optional DEG results CSV", type=["csv"])
        st.caption("Metadata must contain geo_accession and condition. Use Control and Severe_COVID19 as the group labels.")
    st.divider()
    if use_uploaded:
        st.caption("Custom counts and metadata replace the built-in inputs. The app does not rerun edgeR/limma or recalculate the bundled GO/KEGG results.")
    else:
        st.caption("Default dataset: NCBI reprocessed GSE171110 counts (54 samples).")

try:
    if use_uploaded:
        if count_file is None or meta_file is None:
            st.info("Upload a count matrix and metadata file to begin. The count matrix must have gene IDs in its first column and sample accessions as column headers.")
            st.stop()
        counts, meta, deg = parse_uploads(count_file, meta_file, deg_file)
    else:
        counts, meta, deg = load_default()
except Exception as e:
    st.error(f"Could not load inputs: {e}")
    st.stop()

# Standardise identifiers and enforce sample alignment.
counts.index = counts.index.astype(str)
counts.columns = counts.columns.astype(str)
if counts.index.duplicated().any():
    st.error("The count matrix contains duplicate gene identifiers. Keep one row per gene before uploading.")
    st.stop()
meta = meta.copy()
required_meta = {"geo_accession", "condition"}
if not required_meta.issubset(meta.columns):
    st.error(f"Metadata must contain columns: {sorted(required_meta)}")
    st.stop()
meta["geo_accession"] = meta["geo_accession"].astype(str)
meta["condition"] = meta["condition"].astype(str)
if meta.geo_accession.duplicated().any():
    st.error("Metadata contains duplicate GEO accessions.")
    st.stop()
missing = sorted(set(meta.geo_accession) - set(counts.columns))
extra = sorted(set(counts.columns) - set(meta.geo_accession))
if missing:
    st.error(f"Samples in metadata missing from count matrix: {missing[:10]}")
    st.stop()
if extra:
    st.warning(f"{len(extra)} count-matrix sample column(s) are not listed in the metadata and will be excluded.")
counts = counts.loc[:, meta.geo_accession.tolist()]
counts = counts.apply(pd.to_numeric, errors="coerce")
if counts.isna().any().any() or (counts < 0).any().any():
    st.error("Count matrix contains missing, non-numeric, or negative values.")
    st.stop()
if not np.allclose(counts.to_numpy(), np.round(counts.to_numpy())):
    st.error("The selected matrix contains non-integer values. Use an appropriate count model or a validated normalised-expression workflow.")
    st.stop()
counts = counts.round().astype(np.int64)
zero_samples = counts.columns[counts.sum(axis=0) == 0].tolist()
if zero_samples:
    st.error(f"These samples have zero total counts and cannot be normalised: {zero_samples[:10]}")
    st.stop()
classes = sorted(meta.condition.unique())
if set(classes) != {"Control", "Severe_COVID19"}:
    st.error("This application currently expects exactly Control and Severe_COVID19 conditions.")
    st.stop()

# Convert raw counts to log2 CPM for exploratory ML. The feature selection step is fit inside each CV fold.
lib_sizes = counts.sum(axis=0).replace(0, np.nan)
cpm = counts.div(lib_sizes, axis=1) * 1_000_000
logcpm = np.log2(cpm + 1)
# Remove genes with no across-sample variation before ML feature selection.
logcpm = logcpm.loc[logcpm.var(axis=1) > 0].copy()
labels = (meta.set_index("geo_accession").loc[logcpm.columns, "condition"] == "Severe_COVID19").astype(int).to_numpy()

n_control = int((meta.condition == "Control").sum())
n_case = int((meta.condition == "Severe_COVID19").sum())

# Main tabs
tabs = st.tabs(["Overview", "Differential expression", "Classification", "Gene prioritisation", "Data checks & methods", "GO & KEGG enrichment"])

with tabs[0]:
    st.subheader("Project overview")
    st.markdown("**Research question**")
    st.write("Which expression changes and biological annotations distinguish severe COVID-19 samples from healthy controls in the selected public RNA-seq dataset?")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Samples", f"{len(meta)}")
    c2.metric("Genes in matrix", f"{counts.shape[0]:,}")
    c3.metric("Healthy controls", n_control)
    c4.metric("Severe COVID-19", n_case)
    st.markdown("This application brings together the supplied differential-expression results, sample-level classification and pathway over-representation analysis for GSE171110. It is designed to let a reader move from the study groups to the genes and pathways that warrant closer inspection.")
    if not deg.empty and {"adj.P.Val", "logFC", "significance"}.issubset(deg.columns):
        sig = deg[(deg["adj.P.Val"] < 0.05) & (deg["logFC"].abs() >= 1)]
        a,b,c = st.columns(3)
        a.metric("Significant DEGs", f"{len(sig):,}")
        b.metric("Upregulated", f"{(sig.logFC > 0).sum():,}")
        c.metric("Downregulated", f"{(sig.logFC < 0).sum():,}")
    st.caption("Use the Differential expression tab to inspect the volcano plot, apply thresholds and review the PCA and heatmap.")


with tabs[1]:
    st.subheader("Differential expression results")
    if deg.empty or not {"adj.P.Val", "logFC", "gene_id"}.issubset(deg.columns):
        st.info("No compatible DEG table was uploaded. The bundled DEG table is available when using the included project data.")
    else:
        max_fdr = st.slider("Adjusted p-value threshold", 0.001, 0.10, 0.05, 0.001)
        min_fc = st.slider("Absolute log2 fold-change threshold", 0.0, 3.0, 1.0, 0.1)
        filt = deg[(deg["adj.P.Val"] <= max_fdr) & (deg["logFC"].abs() >= min_fc)].copy()
        filt["direction"] = np.where(filt.logFC > 0, "Up", "Down")
        x,y,z = st.columns(3)
        x.metric("DEGs passing filters", f"{len(filt):,}")
        y.metric("Up", f"{(filt.direction=='Up').sum():,}")
        z.metric("Down", f"{(filt.direction=='Down').sum():,}")
        if "P.Value" in deg.columns:
            fig, ax = plt.subplots(figsize=(9,5))
            colors = np.where((deg["adj.P.Val"] <= max_fdr) & (deg.logFC >= min_fc), "#c0392b",
                     np.where((deg["adj.P.Val"] <= max_fdr) & (deg.logFC <= -min_fc), "#2874a6", "#bfc5ca"))
            ax.scatter(deg.logFC, -np.log10(np.maximum(deg["P.Value"], 1e-300)), c=colors, s=8, alpha=.65)
            ax.set_xlabel("log2 fold change (Severe COVID-19 vs Control)")
            ax.set_ylabel("−log10 nominal p-value")
            ax.set_title("Differential expression")
            st.pyplot(fig)
            plt.close(fig)
        st.dataframe(filt.sort_values("adj.P.Val").head(500), use_container_width=True)
        st.download_button("Download filtered DEG table", filt.to_csv(index=False), "filtered_DEGs.csv", "text/csv")
        # Recompute PCA for the active dataset so sample colours and legend match metadata.
        pca = PCA(n_components=2)
        pca_scores = pca.fit_transform(logcpm.T.to_numpy())
        pca_meta = meta.set_index("geo_accession").loc[logcpm.columns]
        fig, ax = plt.subplots(figsize=(8, 5))
        for group in ["Control", "Severe_COVID19"]:
            mask = pca_meta["condition"].to_numpy() == group
            ax.scatter(
                pca_scores[mask, 0], pca_scores[mask, 1],
                color=GROUP_COLORS[group],
                label=("Control" if group == "Control" else "Severe COVID-19"),
                s=58, alpha=0.88, edgecolor="white", linewidth=0.55,
            )
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
        ax.set_title("PCA of sample expression profiles")
        ax.legend(title="Sample group", frameon=False)
        ax.grid(alpha=0.18, linestyle="--")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        if not use_uploaded and (RESULTS / "top30_heatmap_NCBI.png").exists():
            st.image(
                str(RESULTS / "top30_heatmap_NCBI.png"),
                caption="Top 30 genes in the bundled GSE171110 analysis (heatmap colours represent expression levels, not sample groups).",
                use_container_width=True,
            )
        elif use_uploaded:
            st.caption("The bundled top-30-gene heatmap is not regenerated for custom uploads.")

with tabs[2]:
    st.subheader("Classification model evaluation")
    st.write("Models estimate whether a sample resembles the Control or Severe_COVID19 group based on expression features. Supervised feature selection and scaling are fitted within each training fold to reduce information leakage.")
    n_splits_display = min(5, int(np.bincount(labels).min()))
    st.caption(
        f"{n_splits_display}-fold stratified cross-validation is used for the current inputs "
        f"({n_control} controls and {n_case} severe cases). Each test fold therefore contains "
        f"only a small number of controls, so estimates can change noticeably with individual samples."
    )
    if not use_uploaded:
        st.markdown("**Pre-trained GSE171110 model artifacts**")
        mc1, mc2 = st.columns(2)
        for col, filename, label in [(mc1, "logistic_regression.joblib", "Logistic regression model"), (mc2, "random_forest.joblib", "Random forest model")]:
            model_path = ROOT / "models" / filename
            if model_path.exists():
                col.download_button(f"Download {label}", model_path.read_bytes(), filename, "application/octet-stream")
        st.caption("These artifacts were fitted on all 54 study samples after cross-validation. Use only as reproducible research examples; they are not clinically validated.")
        st.markdown("**Predict uploaded sample(s) with a bundled model**")
        pred_file = st.file_uploader("Upload new raw integer counts TSV (GeneID in first column; one or more sample columns)", type=["tsv", "txt"], key="new_sample_counts")
        pred_model = st.selectbox("Pre-trained model for prediction", ["Logistic regression", "Random forest"], key="pred_model")
        if pred_file is not None and st.button("Classify uploaded sample(s)"):
            try:
                new_counts = pd.read_csv(pred_file, sep="\t", index_col=0)
                new_counts.index = new_counts.index.astype(str)
                if new_counts.index.duplicated().any():
                    raise ValueError("Uploaded matrix contains duplicate gene identifiers.")
                new_counts = new_counts.apply(pd.to_numeric, errors="coerce")
                if new_counts.isna().any().any() or (new_counts < 0).any().any() or not np.allclose(new_counts.to_numpy(), np.round(new_counts.to_numpy())):
                    raise ValueError("Uploaded matrix must contain non-negative integer raw counts only.")
                if (new_counts.sum(axis=0) == 0).any():
                    raise ValueError("Every uploaded sample must have a non-zero total count.")
                model_file = ROOT / "models" / ("logistic_regression.joblib" if pred_model == "Logistic regression" else "random_forest.joblib")
                model_bundle = joblib.load(model_file)
                required_ids = model_bundle["feature_ids"]
                absent = sorted(set(required_ids) - set(new_counts.index))
                if absent:
                    raise ValueError(f"Uploaded matrix is missing {len(absent)} model gene IDs; first missing IDs: {absent[:8]}")
                new_counts = new_counts.loc[required_ids]
                new_lib = new_counts.sum(axis=0).replace(0, np.nan)
                new_x = np.log2(new_counts.div(new_lib, axis=1) * 1_000_000 + 1).T.to_numpy()
                pred = model_bundle["model"].predict(new_x)
                prob = model_bundle["model"].predict_proba(new_x)[:, 1]
                pred_table = pd.DataFrame({"sample": new_counts.columns, "predicted_group": np.where(pred == 1, "Severe_COVID19", "Control"), "probability_severe_COVID19": prob})
                st.dataframe(pred_table, use_container_width=True)
                st.download_button("Download sample predictions", pred_table.to_csv(index=False), "sample_classification_predictions.csv", "text/csv")
                st.warning("Predictions are exploratory and may not generalise across sequencing platforms, batches, populations or preprocessing pipelines. Do not use for diagnosis.")
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")
    model_choice = st.selectbox("Classifier", ["Logistic regression", "Random forest"])
    k = st.slider("Number of genes selected within each training fold", 5, 100, 30, 5)
    if st.button("Evaluate and train classifier", type="primary"):
        min_class = int(np.bincount(labels).min())
        n_splits = min(5, min_class)
        if n_splits < 2:
            st.error("At least two samples per class are required.")
        else:
            if model_choice == "Logistic regression":
                estimator = Pipeline([
                    ("select", SelectKBest(score_func=f_classif, k=min(k, logcpm.shape[0]))),
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(class_weight="balanced", max_iter=3000, solver="liblinear", random_state=42))
                ])
            else:
                estimator = Pipeline([
                    ("select", SelectKBest(score_func=f_classif, k=min(k, logcpm.shape[0]))),
                    ("model", RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=2, random_state=42, n_jobs=-1))
                ])
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            scoring = {"accuracy":"accuracy", "balanced_accuracy":"balanced_accuracy", "f1":"f1", "roc_auc":"roc_auc"}
            with st.spinner("Running stratified cross-validation and fitting final model..."):
                cvres = cross_validate(estimator, logcpm.T.to_numpy(), labels, cv=cv, scoring=scoring, return_train_score=False)
                pred = cross_val_predict(estimator, logcpm.T.to_numpy(), labels, cv=cv, method="predict")
                prob = cross_val_predict(estimator, logcpm.T.to_numpy(), labels, cv=cv, method="predict_proba")[:,1]
                final_model = clone(estimator).fit(logcpm.T.to_numpy(), labels)
            metrics = {m: float(np.mean(cvres["test_"+m])) for m in scoring}
            metrics["pooled_oof_roc_auc"] = float(roc_auc_score(labels, prob))
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Mean fold accuracy", f"{metrics['accuracy']:.3f}")
            m2.metric("Mean fold balanced accuracy", f"{metrics['balanced_accuracy']:.3f}")
            m3.metric("Mean fold F1", f"{metrics['f1']:.3f}")
            m4.metric("Mean fold ROC-AUC", f"{metrics['roc_auc']:.3f}")
            m5.metric("Pooled out-of-fold ROC-AUC", f"{metrics['pooled_oof_roc_auc']:.3f}")
            st.caption(f"The metric cards show mean scores across the {n_splits} test folds. The confusion matrix and ROC curve below use pooled out-of-fold predictions.")
            fig, ax = plt.subplots(figsize=(5,4))
            ConfusionMatrixDisplay(confusion_matrix(labels, pred, labels=[0,1], normalize="true"), display_labels=["Control","Severe COVID-19"]).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
            ax.set_title("Out-of-fold confusion matrix (row-normalised)")
            st.pyplot(fig); plt.close(fig)
            fig, ax = plt.subplots(figsize=(5,4))
            RocCurveDisplay.from_predictions(labels, prob, ax=ax)
            ax.plot([0,1],[0,1],"--",color="grey")
            ax.set_title("Pooled out-of-fold ROC curve")
            st.pyplot(fig); plt.close(fig)
            st.caption(f"The plotted curve and pooled AUC use the same out-of-fold predictions. Mean fold ROC-AUC averages the {n_splits} fold-level AUC values and can differ from the pooled value.")
            # Selected genes from final full-data fit; explicitly descriptive, not unbiased feature validation.
            selected_idx = final_model.named_steps["select"].get_support(indices=True)
            selected_genes = logcpm.index[selected_idx].astype(str).tolist()
            st.write("Genes selected by the final model fit on all available samples (descriptive; not independent validation):")
            st.dataframe(pd.DataFrame({"GeneID":selected_genes}), use_container_width=True)
            bundle = {"model":final_model, "feature_ids":logcpm.index.astype(str).tolist(), "selected_gene_ids":selected_genes,
                      "class_names":{"0":"Control","1":"Severe_COVID19"}, "model_name":model_choice,
                      "cv_metrics":metrics, "training_note":"Trained on GSE171110; not clinically validated."}
            bio = io.BytesIO(); joblib.dump(bundle, bio)
            st.download_button("Download trained model (.joblib)", bio.getvalue(), "rnaseq_classifier.joblib", "application/octet-stream")
            st.download_button("Download CV metrics", pd.DataFrame([metrics]).to_csv(index=False), "classifier_cv_metrics.csv", "text/csv")

with tabs[3]:
    st.subheader("Gene prioritisation")
    st.write("The candidate score combines adjusted-p-value rank (40%), absolute log2 fold-change rank (30%) and model-importance rank (30%). It helps organise genes for review; it does not establish a biomarker.")
    if deg.empty or not {"gene_id","logFC","adj.P.Val"}.issubset(deg.columns):
        st.info("Upload a compatible DEG CSV to enable gene prioritisation.")
    else:
        g = deg.copy()
        g["gene_id"] = g.gene_id.astype(str)
        g["fdr_score"] = -np.log10(g["adj.P.Val"].clip(lower=1e-300))
        g["effect_score"] = g.logFC.abs()

        # Keep widget values and calculated results across Streamlit reruns.
        rank_model_name = st.selectbox(
            "Model used for feature evidence",
            ["Random forest", "Logistic regression"],
            key="rank_model_name",
        )
        rank_k = st.slider(
            "Features used by prioritisation model", 10, 100, 30, 10,
            key="rank_k",
        )

        if st.button("Calculate candidate ranking", key="calculate_gene_ranking"):
            if rank_model_name == "Random forest":
                rank_est = Pipeline([
                    ("select", SelectKBest(f_classif, k=min(rank_k, logcpm.shape[0]))),
                    ("model", RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=2, random_state=42, n_jobs=-1))
                ])
            else:
                rank_est = Pipeline([
                    ("select", SelectKBest(f_classif, k=min(rank_k, logcpm.shape[0]))),
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(class_weight="balanced", max_iter=3000, solver="liblinear", random_state=42))
                ])
            with st.spinner("Fitting exploratory feature-ranking model..."):
                rank_est.fit(logcpm.T.to_numpy(), labels)
            chosen = rank_est.named_steps["select"].get_support(indices=True)
            chosen_ids = logcpm.index[chosen].astype(str).tolist()
            fitted = rank_est.named_steps["model"]
            if rank_model_name == "Random forest":
                imp = fitted.feature_importances_
            else:
                imp = np.abs(fitted.coef_.ravel())
            imp_df = pd.DataFrame({"gene_id": chosen_ids, "model_importance": imp})
            result = g.merge(imp_df, on="gene_id", how="left")
            # Genes not selected by SelectKBest have no model importance; display them as 0.
            result["model_importance"] = result["model_importance"].fillna(0.0)
            result["model_score"] = result["model_importance"].rank(pct=True)
            result["priority_score"] = (
                0.4*result.fdr_score.rank(pct=True)
                + 0.3*result.effect_score.rank(pct=True)
                + 0.3*result.model_score
            )
            result["direction"] = np.where(
                result.logFC > 0, "Higher in Severe_COVID19", "Lower in Severe_COVID19"
            )
            st.session_state["ranked_gene_results"] = result.sort_values(
                "priority_score", ascending=False
            ).reset_index(drop=True)
            st.session_state["ranked_gene_model"] = rank_model_name
            st.session_state["ranked_gene_k"] = rank_k
            # Start each newly calculated ranking at 50 candidates; later slider changes persist.
            st.session_state["rank_topn"] = 50

        ranked_all = st.session_state.get("ranked_gene_results")
        if ranked_all is not None:
            calculated_model = st.session_state.get("ranked_gene_model", "Unknown")
            calculated_k = st.session_state.get("ranked_gene_k", "Unknown")
            st.caption(f"Displayed ranking was calculated with {calculated_model} using {calculated_k} selected features.")
            topn = st.slider(
                "Number of candidate genes", 10, 200, 50, 10,
                key="rank_topn",
            )
            ranked = ranked_all.head(topn).copy()
            show_cols = ["gene_id","logFC","adj.P.Val","direction","model_importance","priority_score"]
            if "P.Value" in ranked.columns:
                show_cols.insert(3, "P.Value")
            st.dataframe(ranked[show_cols], use_container_width=True)
            st.download_button(
                "Download prioritised gene list",
                ranked.to_csv(index=False),
                "prioritised_disease_associated_genes.csv",
                "text/csv",
                key="download_prioritised_genes",
            )
            st.caption("The priority score is a relative ranking within the supplied DEG table, not a probability of disease association. Model importance is estimated after fitting on all available samples; the ranking is therefore in-sample and should be treated as a candidate-review aid. Gene identifiers are Entrez IDs.")
        else:
            st.info("Calculate a candidate ranking to combine differential-expression evidence with model-derived feature importance.")

with tabs[4]:
    st.subheader("Data checks and methods")
    st.markdown("**Input validation performed in the app**")
    checks = {
        "Unique gene identifiers": bool(counts.index.is_unique),
        "Unique metadata GEO accessions": bool(meta.geo_accession.is_unique),
        "All metadata samples found in matrix": len(missing)==0,
        "No missing count values": not counts.isna().any().any(),
        "Non-negative integer counts": bool((counts.to_numpy() >= 0).all() and np.allclose(counts.to_numpy(), np.round(counts.to_numpy()))),
        "No zero-count samples": bool((counts.sum(axis=0) > 0).all()),
        "Expected two study groups": set(classes)=={"Control","Severe_COVID19"}
    }
    for name, ok in checks.items():
        st.write(("✅ " if ok else "❌ ")+name)
    st.markdown("**Methods**")
    st.markdown("- Differential expression: precomputed edgeR/limma-voom table bundled with the project; the app does not rerun R differential expression.\n- Machine-learning input: log2(CPM + 1) calculated from the integer count matrix.\n- Classifier evaluation: stratified cross-validation with feature selection performed within each fold.\n- Gene prioritisation: percentile-based score combining adjusted p-value rank (40%), absolute log2 fold-change rank (30%) and model-importance rank (30%).\n- Gene identifiers: Entrez Gene IDs; no unverified symbol mapping is performed.")
    st.markdown("**Important limitations**")
    st.markdown("- Only 54 samples are available (10 controls, 44 severe COVID-19); class imbalance and small sample size make model metrics uncertain.\n- No independent external validation cohort is bundled.\n- A classifier can learn cohort/batch effects rather than disease biology.\n- Gene prioritisation does not establish causality.\n- GO/KEGG results are precomputed for the bundled GSE171110 analysis and are not recalculated for custom uploads.")
    st.markdown("**Study accession:** [GSE171110](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE171110)")

with tabs[5]:
    st.subheader("GO and KEGG enrichment")
    st.write(
        "GO Biological Process, Molecular Function, Cellular Component and KEGG results "
        "from the bundled NCBI-based GSE171110 differential-expression analysis."
    )
    st.caption(
        "Enrichment highlights annotations represented more often in the selected gene set "
        "than expected from the analysis background. A pathway label does not mean that the "
        "disease named in that pathway was present in the study participants."
    )
    if use_uploaded:
        st.info("These enrichment results belong to the bundled GSE171110 analysis. Uploading a custom dataset does not recalculate them.")

    enrichment_archive = ROOT / "NCBI_verified_enrichment_results.zip"
    enrichment_map = {
        "GO Biological Process": {
            "All significant DEGs": "GO_BP_all_DEGs.csv",
            "Upregulated DEGs": "GO_BP_upregulated.csv",
            "Downregulated DEGs": "GO_BP_downregulated.csv",
        },
        "GO Molecular Function": {
            "All significant DEGs": "GO_MF_all_DEGs.csv",
            "Upregulated DEGs": "GO_MF_upregulated.csv",
            "Downregulated DEGs": "GO_MF_downregulated.csv",
        },
        "GO Cellular Component": {
            "All significant DEGs": "GO_CC_all_DEGs.csv",
            "Upregulated DEGs": "GO_CC_upregulated.csv",
            "Downregulated DEGs": "GO_CC_downregulated.csv",
        },
        "KEGG pathways": {
            "All significant DEGs": "KEGG_all_DEGs.csv",
            "Upregulated DEGs": "KEGG_upregulated.csv",
            "Downregulated DEGs": "KEGG_downregulated.csv",
        },
    }

    if not enrichment_archive.exists():
        st.error("Enrichment results archive is missing from the repository.")
    else:
        ontology = st.selectbox("Enrichment database", list(enrichment_map.keys()))
        gene_group = st.selectbox(
            "Gene group",
            ["All significant DEGs", "Upregulated DEGs", "Downregulated DEGs"],
        )
        result_name = enrichment_map[ontology][gene_group]

        try:
            with zipfile.ZipFile(enrichment_archive, "r") as archive:
                enrichment = pd.read_csv(archive.open(result_name))
                mapping = pd.read_csv(archive.open("gene_mapping_and_input_counts.csv"))
                provenance = archive.read("analysis_provenance.txt").decode("utf-8")
        except Exception as exc:
            st.error(f"Could not load enrichment results: {exc}")
            enrichment = pd.DataFrame()
            mapping = pd.DataFrame()
            provenance = ""

        if not enrichment.empty:
            fdr_col = "p.adjust"
            desc_col = "Description"
            if fdr_col not in enrichment.columns or desc_col not in enrichment.columns:
                st.error("The enrichment table is missing expected adjusted-p-value or description columns.")
            else:
                enrichment[fdr_col] = pd.to_numeric(enrichment[fdr_col], errors="coerce")
                sig_enrichment = enrichment[enrichment[fdr_col] < 0.05].copy()
                a, b, c = st.columns(3)
                a.metric("Significant terms (BH < 0.05)", f"{len(sig_enrichment):,}")
                b.metric("Terms tested", f"{len(enrichment):,}")
                c.metric("Mapped genes in selected set", f"{int(enrichment['DESize'].iloc[0]):,}" if "DESize" in enrichment.columns else "—")

                st.caption("Results are ranked by Benjamini–Hochberg adjusted p-value. The chart displays the 15 strongest significant terms.")
                if not sig_enrichment.empty:
                    top_terms = sig_enrichment.nsmallest(15, fdr_col).sort_values(fdr_col, ascending=True)
                    top_terms["minus_log10_fdr"] = -np.log10(top_terms[fdr_col].clip(lower=1e-300))

                    # Wrap long ontology labels so they do not consume the plotting area.
                    import textwrap
                    wrapped_labels = [
                        textwrap.fill(str(term), width=46, break_long_words=False)
                        for term in top_terms[desc_col]
                    ]

                    fig, ax = plt.subplots(figsize=(12, max(7.5, 0.62 * len(top_terms))))
                    bars = ax.barh(
                        wrapped_labels[::-1],
                        top_terms["minus_log10_fdr"][::-1],
                        color="#55C6B2",
                        edgecolor="#2E8F83",
                        linewidth=0.7,
                        height=0.68,
                    )
                    ax.set_xlabel("-log10(BH-adjusted p-value)", labelpad=10, fontsize=10)
                    ax.set_ylabel("")
                    ax.set_title(
                        f"Top enriched terms — {ontology} ({gene_group})",
                        loc="left", fontsize=13, fontweight="bold", pad=16,
                    )
                    ax.grid(axis="x", linestyle="--", linewidth=0.7, alpha=0.25)
                    ax.set_axisbelow(True)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.spines["left"].set_visible(False)
                    ax.tick_params(axis="y", length=0, labelsize=8.5, pad=8)
                    ax.tick_params(axis="x", labelsize=9)
                    ax.margins(x=0.06, y=0.025)
                    fig.subplots_adjust(left=0.43, right=0.97, top=0.91, bottom=0.11)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.dataframe(sig_enrichment.sort_values(fdr_col), use_container_width=True)
                else:
                    st.info("No terms met the BH-adjusted p-value < 0.05 threshold for this selection.")

                st.download_button(
                    "Download selected enrichment table",
                    enrichment.to_csv(index=False),
                    result_name,
                    "text/csv",
                )

        if not mapping.empty:
            with st.expander("Gene mapping and analysis details"):
                st.dataframe(mapping, use_container_width=True)
                st.text(provenance)
                st.caption(
                    "Foreground: adjusted p-value < 0.05 and |log2 fold change| ≥ 1. "
                    "Background: all tested genes successfully mapped to Entrez IDs. "
                    "Multiple testing correction: Benjamini–Hochberg."
                )
        st.warning(
            "Functional enrichment indicates over-representation, not causality. "
            "Interpret pathway labels in the context of this single, small and imbalanced cohort."
        )

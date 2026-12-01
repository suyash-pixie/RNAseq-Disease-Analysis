# Build and verification status

- [x] Inspect uploaded project ZIP and identify canonical NCBI matrix, metadata, DEG table and figures.
- [x] Build Streamlit app with dataset overview and DEG browser.
- [x] Add logistic regression and random forest classification workflows with fold-contained feature selection.
- [x] Train and package both GSE171110 demonstration model artifacts.
- [x] Add out-of-fold prediction tables and cross-validation metrics.
- [x] Add ML-assisted gene-prioritisation workflow combining statistical evidence and model feature importance.
- [x] Preserve older analysis outputs separately under `data/legacy_results/`.
- [x] Include notebook, R scripts, report, README, Dockerfile and deployment guide.
- [x] Python syntax compilation and ZIP integrity checks completed.
- [ ] Live Streamlit UI launch not tested in the build environment because Streamlit is not preinstalled and package installation was unavailable (network/DNS restriction).
- [ ] Deployment to Streamlit Community Cloud or a Docker host remains to be performed by the user.

The app should be treated as a deployable project package, not as an already-hosted live website.

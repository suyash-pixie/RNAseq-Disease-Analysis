# Deploy on Streamlit Community Cloud

1. Extract `RNAseq_Disease_Analysis_Streamlit.zip`.
2. Create a new GitHub repository and upload the contents of the `rnaseq_app_work` folder (the `app.py` file must be at the repository root).
3. Open Streamlit Community Cloud and connect the repository.
4. Select `app.py` as the application entry point.
5. Deploy. Streamlit installs the dependencies from `requirements.txt`.
6. When deployment completes, open the generated app URL.

## Docker deployment

From the project folder run:

```bash
docker build -t rnaseq-disease-platform .
docker run --rm -p 8501:8501 rnaseq-disease-platform
```

Open `http://localhost:8501`.

## Important

The app contains a research dataset and pre-trained models. Do not expose private or identifiable data in a public repository. The bundled model artifacts were created with scikit-learn 1.8.0; use the pinned dependency in `requirements.txt` when loading them.

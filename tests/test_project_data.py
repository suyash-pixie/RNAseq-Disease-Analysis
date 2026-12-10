from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = DATA / "results_NCBI"
COUNTS = DATA / "gene_counts_NCBI.tsv"
META = DATA / "coldata_NCBI.tsv"
DEG = RESULTS / "DEG_all_NCBI.csv"
ARCHIVE = ROOT / "NCBI_verified_enrichment_results.zip"

def test_required_project_files_exist():
    for path in (COUNTS, META, DEG, ARCHIVE, ROOT / "app.py"):
        assert path.is_file(), f"Missing project file: {path.relative_to(ROOT)}"

def test_sample_metadata_matches_count_matrix():
    counts = pd.read_csv(COUNTS, sep="\t", index_col=0, nrows=5)
    meta = pd.read_csv(META, sep="\t")
    assert {"geo_accession", "condition"}.issubset(meta.columns)
    assert meta["geo_accession"].is_unique
    assert set(meta["geo_accession"]) == set(counts.columns)
    assert set(meta["condition"]) == {"Control", "Severe_COVID19"}
    assert len(meta) == 54
    assert int((meta["condition"] == "Control").sum()) == 10
    assert int((meta["condition"] == "Severe_COVID19").sum()) == 44

def test_deg_table_has_expected_columns():
    deg = pd.read_csv(DEG, nrows=5)
    assert {"gene_id", "logFC", "adj.P.Val"}.issubset(deg.columns)

def test_enrichment_archive_contains_expected_results():
    expected = {
        "GO_BP_all_DEGs.csv", "GO_MF_all_DEGs.csv", "GO_CC_all_DEGs.csv",
        "KEGG_all_DEGs.csv", "gene_mapping_and_input_counts.csv",
        "analysis_provenance.txt",
    }
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
    assert expected.issubset(names), f"Missing archive entries: {sorted(expected - names)}"

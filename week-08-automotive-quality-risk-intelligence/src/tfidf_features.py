"""
Automotive Quality Risk Intelligence

Chronological TF-IDF feature extraction.

Vocabulary is fitted exclusively on development data.
Narrative-level features and vocabulary remain local.
"""

import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import save_npz
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS,
)

from config import PROCESSED_DIR, REPORTS_DIR


MAX_FEATURES = 30000
MIN_DOCUMENT_FREQUENCY = 20
MAX_DOCUMENT_FREQUENCY = 0.85

FEATURE_DIR = PROCESSED_DIR / "nlp_features_local"

SPLITS = [
    "DEVELOPMENT",
    "VALIDATION",
    "HOLDOUT",
]


def build_vectorizer():

    # Retain important negation words.

    protected_words = {
        "no",
        "not",
        "never",
        "nor",
        "without",
        "cannot",
        "against",
        "none",
    }

    stop_words = sorted(
        set(ENGLISH_STOP_WORDS) - protected_words
    )

    return TfidfVectorizer(
        lowercase=False,
        stop_words=stop_words,
        token_pattern=r"(?u)\b[a-z][a-z0-9]+\b",
        ngram_range=(1, 2),
        min_df=MIN_DOCUMENT_FREQUENCY,
        max_df=MAX_DOCUMENT_FREQUENCY,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )


def matrix_statistics(matrix):

    rows, columns = matrix.shape

    memory_bytes = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )

    empty_rows = int(
        np.sum(matrix.getnnz(axis=1) == 0)
    )

    density = (
        matrix.nnz / (rows * columns)
        if rows and columns else 0
    )

    return {
        "documents": int(rows),
        "features": int(columns),
        "nonzero_values": int(matrix.nnz),
        "density_percent": float(density * 100),
        "sparsity_percent": float((1 - density) * 100),
        "sparse_memory_mb": float(
            memory_bytes / (1024 ** 2)
        ),
        "empty_feature_rows": empty_rows,
        "average_nonzero_features": float(
            matrix.nnz / rows if rows else 0
        ),
    }


def save_split(split, data, matrix):

    name = split.lower()

    matrix_path = (
        FEATURE_DIR / f"{name}_tfidf.npz"
    )

    metadata_path = (
        FEATURE_DIR / f"{name}_metadata.parquet"
    )

    metadata = data[
        [
            "complaint_id",
            "availability_date",
            "reported_severe_outcome",
            "duplicate_cleaned_narrative",
        ]
    ].copy()

    metadata.insert(
        0,
        "matrix_row",
        np.arange(len(metadata))
    )

    assert matrix.shape[0] == len(metadata)
    assert metadata["complaint_id"].is_unique
    assert np.isfinite(matrix.data).all()
    assert (matrix.data >= 0).all()

    save_npz(
        matrix_path,
        matrix,
        compressed=True
    )

    metadata.to_parquet(
        metadata_path,
        index=False
    )

    print(f"\nSaved: {matrix_path.name}")
    print(f"Saved: {metadata_path.name}")


def main():

    print("=" * 70)
    print("CHRONOLOGICAL TF-IDF FEATURE EXTRACTION")
    print("=" * 70)

    FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data = pd.read_parquet(
        PROCESSED_DIR / "complaint_nlp_local.parquet",
        columns=[
            "complaint_id",
            "cleaned_text",
            "availability_date",
            "reported_severe_outcome",
            "duplicate_cleaned_narrative",
            "nlp_eligible",
            "temporal_split",
        ]
    )

    assert data["complaint_id"].is_unique

    eligible = data.loc[
        data["nlp_eligible"]
    ].copy()

    eligible = eligible.sort_values(
        ["availability_date", "complaint_id"]
    ).reset_index(drop=True)

    print(f"\nTotal complaints: {len(data):,}")
    print(f"Eligible narratives: {len(eligible):,}")

    split_data = {
        split: eligible.loc[
            eligible["temporal_split"].eq(split)
        ].copy()
        for split in SPLITS
    }

    assert sum(
        len(group)
        for group in split_data.values()
    ) == len(eligible)

    development = split_data["DEVELOPMENT"]
    validation = split_data["VALIDATION"]
    holdout = split_data["HOLDOUT"]

    # Verify chronological separation.

    assert (
        development["availability_date"].max()
        < validation["availability_date"].min()
    )

    assert (
        validation["availability_date"].max()
        < holdout["availability_date"].min()
    )

    print("\nCHRONOLOGICAL SPLITS")

    for split, group in split_data.items():

        print(
            f"{split}: {len(group):,} narratives"
        )

    vectorizer = build_vectorizer()

    print("\nFitting vocabulary on development data only...")

    development_matrix = vectorizer.fit_transform(
        development["cleaned_text"]
    ).tocsr()

    feature_names = vectorizer.get_feature_names_out()

    vocabulary_size = len(feature_names)

    print(
        f"Learned vocabulary: {vocabulary_size:,} features"
    )

    assert vocabulary_size <= MAX_FEATURES

    # Save the fitted vectorizer locally.

    joblib.dump(
        vectorizer,
        FEATURE_DIR / "tfidf_vectorizer.joblib",
        compress=3
    )

    # Save vocabulary locally because it may
    # contain residual identifying terminology.

    vocabulary = pd.DataFrame({
        "feature_index": np.arange(vocabulary_size),
        "term": feature_names,
        "idf": vectorizer.idf_,
    })

    vocabulary.to_csv(
        FEATURE_DIR / "tfidf_vocabulary.csv",
        index=False
    )

    report_rows = []

    for split in SPLITS:

        print("\n" + "=" * 70)
        print(f"PROCESSING {split}")
        print("=" * 70)

        group = split_data[split]

        if split == "DEVELOPMENT":

            matrix = development_matrix

        else:

            matrix = vectorizer.transform(
                group["cleaned_text"]
            ).tocsr()

        assert matrix.shape[1] == vocabulary_size

        stats = matrix_statistics(matrix)

        stats["split"] = split

        report_rows.append(stats)

        for key, value in stats.items():

            print(f"{key}: {value}")

        save_split(
            split,
            group,
            matrix
        )

        del matrix

        if split == "DEVELOPMENT":
            del development_matrix

    summary = pd.DataFrame(report_rows)

    summary.to_csv(
        REPORTS_DIR / "tfidf_feature_summary.csv",
        index=False
    )

    unigram_count = int(
        sum(" " not in term for term in feature_names)
    )

    bigram_count = int(
        sum(" " in term for term in feature_names)
    )

    report = {
        "total_complaints": int(len(data)),
        "eligible_narratives": int(len(eligible)),
        "vocabulary_size": vocabulary_size,
        "unigram_features": unigram_count,
        "bigram_features": bigram_count,
        "maximum_features": MAX_FEATURES,
        "minimum_document_frequency":
            MIN_DOCUMENT_FREQUENCY,
        "maximum_document_frequency":
            MAX_DOCUMENT_FREQUENCY,
        "vocabulary_fit_split": "DEVELOPMENT",
        "ngram_range": [1, 2],
        "sublinear_tf": True,
        "normalization": "l2",
        "matrix_dtype": "float32",
        "split_statistics": report_rows,
        "privacy_warning": (
            "Vocabulary and narrative-level feature "
            "artifacts must remain local."
        ),
    }

    with (
        REPORTS_DIR / "tfidf_feature_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("TF-IDF FEATURE EXTRACTION SUMMARY")
    print("=" * 70)

    print(f"Vocabulary size: {vocabulary_size:,}")
    print(f"Unigram features: {unigram_count:,}")
    print(f"Bigram features: {bigram_count:,}")

    print("\nMATRIX SUMMARY")

    print(summary.to_string(index=False))

    print("\nAll implemented TF-IDF integrity checks passed.")

    print("\nOUTPUT FILES")

    print("reports/tfidf_feature_summary.csv")
    print("reports/tfidf_feature_report.json")
    print("data/processed/nlp_features_local/")

    print("\nTF-IDF FEATURE EXTRACTION COMPLETED")


if __name__ == "__main__":
    main()
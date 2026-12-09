"""
Memory-efficient NHTSA dataset loading.
"""

import csv
import pandas as pd

from config import (
    COMPLAINTS_FILE,
    RECALLS_FILE,
    INVESTIGATIONS_FILE,
    RECALL_DOCUMENTS_FILE,
    CHUNK_SIZE,
)

from schemas import (
    COMPLAINT_COLUMNS,
    RECALL_COLUMNS,
    INVESTIGATION_COLUMNS,
)


def load_complaints(usecols=None):

    return pd.read_csv(
        COMPLAINTS_FILE,
        sep="\t",
        header=None,
        names=COMPLAINT_COLUMNS,
        dtype=str,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        on_bad_lines="error",
        usecols=usecols,
        chunksize=CHUNK_SIZE,
    )


def load_recalls(usecols=None):

    return pd.read_csv(
        RECALLS_FILE,
        sep="\t",
        header=None,
        names=RECALL_COLUMNS,
        dtype=str,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        on_bad_lines="error",
        usecols=usecols,
        chunksize=CHUNK_SIZE,
    )


def load_investigations(usecols=None):

    return pd.read_csv(
        INVESTIGATIONS_FILE,
        sep="\t",
        header=None,
        names=INVESTIGATION_COLUMNS,
        dtype=str,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        on_bad_lines="error",
        usecols=usecols,
        chunksize=CHUNK_SIZE,
    )


def load_recall_documents(usecols=None):

    return pd.read_csv(
        RECALL_DOCUMENTS_FILE,
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
        on_bad_lines="error",
        usecols=usecols,
        chunksize=CHUNK_SIZE,
    )
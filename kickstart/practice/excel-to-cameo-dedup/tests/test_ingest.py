"""Unit tests for the ingest side (no network)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ingest_cameo import REQUIRED_COLUMNS, load_documents


def _write_csv(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "reqs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_documents_returns_docs_and_ids(tmp_path: Path):
    path = _write_csv(
        tmp_path,
        [
            {"req_id": "REQ-1", "project": "p1", "asil": "D", "text": "foo"},
            {"req_id": "REQ-2", "project": "p2", "asil": "C", "text": "bar"},
        ],
    )
    docs, ids = load_documents(path)
    assert ids == ["REQ-1", "REQ-2"]
    assert [d.page_content for d in docs] == ["foo", "bar"]
    assert docs[0].metadata == {
        "req_id": "REQ-1",
        "project": "p1",
        "asil": "D",
    }


def test_load_documents_fills_missing_asil(tmp_path: Path):
    path = _write_csv(
        tmp_path,
        [{"req_id": "REQ-STD-1", "project": "cross", "asil": None, "text": "standard"}],
    )
    docs, _ = load_documents(path)
    # None -> empty string (ChromaDB cannot store None metadata).
    assert docs[0].metadata["asil"] == ""


def test_load_documents_rejects_missing_columns(tmp_path: Path):
    # drop the 'asil' column entirely
    path = _write_csv(tmp_path, [{"req_id": "x", "project": "p", "text": "t"}])
    with pytest.raises(ValueError) as excinfo:
        load_documents(path)
    assert "asil" in str(excinfo.value)


def test_required_columns_are_declared():
    # Guard against accidental schema drift.
    assert REQUIRED_COLUMNS == {"req_id", "project", "asil", "text"}

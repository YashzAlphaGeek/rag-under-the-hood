"""End-to-end integration test: real Ollama + real ChromaDB in tmp_path.

Auto-skipped when Ollama or the nomic-embed-text model is not available.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from check_candidates import (
    EMBEDDING_MODEL,
    LABEL_DUP,
    LABEL_NEW,
    classify,
    check,
    write_report,
)
from ingest_cameo import COLLECTION_NAME, load_documents

OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


def _ollama_ready() -> bool:
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=3)
        if resp.status_code != 200:
            return False
        names = [m.get("name", "") for m in resp.json().get("models", [])]
        return any(
            n == EMBEDDING_MODEL or n.startswith(EMBEDDING_MODEL + ":")
            for n in names
        )
    except requests.exceptions.RequestException:
        return False


requires_ollama = pytest.mark.skipif(
    not _ollama_ready(),
    reason=f"Ollama + {EMBEDDING_MODEL} must be available for this test.",
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CSV = REPO_ROOT / "data" / "cameo_requirements.csv"


@pytest.fixture
def ingested(tmp_path: Path):
    documents, ids = load_documents(REAL_CSV)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(tmp_path),
    )
    store.add_documents(documents=documents, ids=ids)
    return store


@requires_ollama
def test_known_near_duplicate_is_flagged(ingested):
    """A near-paraphrase of REQ-SAF-0012 that also contains the ACU-A3
    code must land as LIKELY DUPLICATE on the REQ-SAF-0012 match."""
    candidates = pd.DataFrame(
        [{
            "candidate_id": "CAND-NEAR",
            "text": (
                "The driver side airbag must deploy inside 30 ms of a "
                "frontal impact signal above 20 g from the crash sensor. "
                "ACU-A3 shall command the deployment."
            ),
        }]
    )
    verdicts = check(candidates, ingested)
    assert len(verdicts) == 1
    assert verdicts[0].label == LABEL_DUP
    assert verdicts[0].best_match_id == "REQ-SAF-0012"
    assert verdicts[0].distance < 0.30


@requires_ollama
def test_novel_requirement_is_not_flagged(ingested):
    """A requirement about tachometer rendering is NOT in the corpus
    (which only has VehicleSpeed on the instrument cluster) and must
    come back as PROBABLY NEW."""
    candidates = pd.DataFrame(
        [{
            "candidate_id": "CAND-NOVEL",
            "text": (
                "The driver dashboard shall render a tachometer reading "
                "with 100 ms maximum refresh latency and resolution of "
                "10 rpm."
            ),
        }]
    )
    verdicts = check(candidates, ingested)
    assert verdicts[0].label == LABEL_NEW


@requires_ollama
def test_dtc_token_match_fires_bm25_boost(ingested):
    """A candidate containing the exact DTC-B1621 token must retrieve
    REQ-SAF-0045 (the only artifact that owns that DTC) regardless of
    how the surrounding prose is worded."""
    candidates = pd.DataFrame(
        [{
            "candidate_id": "CAND-DTC",
            "text": (
                "ACU-A3 shall run a self-test every 100 ms. Log DTC-B1621 "
                "and switch on the AIRBAG lamp when a squib circuit is "
                "open or short within 200 ms."
            ),
        }]
    )
    verdicts = check(candidates, ingested)
    assert verdicts[0].best_match_id == "REQ-SAF-0045"
    assert verdicts[0].label == LABEL_DUP


@requires_ollama
def test_write_report_round_trip(tmp_path: Path, ingested):
    candidates = pd.DataFrame(
        [{"candidate_id": "CAND-X", "text": "The ACU-A3 shall do a self-test every 100 ms."}]
    )
    verdicts = check(candidates, ingested)
    report_path = tmp_path / "report.csv"
    write_report(verdicts, report_path)
    assert report_path.exists()
    df = pd.read_csv(report_path)
    assert list(df["candidate_id"]) == ["CAND-X"]
    assert set(df.columns) >= {
        "candidate_id",
        "label",
        "distance",
        "best_match_id",
        "candidate_text",
        "best_match_text",
    }


@requires_ollama
def test_check_raises_when_collection_empty(tmp_path: Path):
    # Build an empty Chroma store with no documents at all.
    empty = Chroma(
        collection_name="empty_collection",
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(tmp_path),
    )
    with pytest.raises(RuntimeError):
        check(pd.DataFrame([{"candidate_id": "X", "text": "anything"}]), empty)


def test_classify_contract_sanity():
    # Cheap smoke test that doesn't need Ollama; keeps the suite useful
    # even when the LLM is offline.
    assert classify(0.0) == LABEL_DUP
    assert classify(1.0) == LABEL_NEW

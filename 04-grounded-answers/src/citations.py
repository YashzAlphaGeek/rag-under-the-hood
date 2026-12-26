"""Parse and validate the citations an LLM emits.

A grounded answer is only as grounded as its citations. We do two
things here:

    1. Extract every `[ARTIFACT-ID]` reference from the generated text.
    2. Mark each one as `supported` (present in the retrieved context)
       or `unsupported` (model invented or mis-typed the ID).

The unsupported set is the "hallucinated citation" signal. For a strict
compliance use case, a caller could refuse to show an answer that
contains any unsupported citation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Set

from .retrieval import RetrievedChunk

# Citation tokens look like [REQ-SAF-0012], [SYSML-AIRBAG-ACU],
# [ISO26262-4-7.4.2], etc: uppercase + digits, with - or . separators,
# containing at least one hyphen or dot so we don't match bracketed
# single words.
_CITATION_RE = re.compile(r"\[([A-Z][A-Z0-9]*(?:[-.][A-Z0-9]+)+)\]")


@dataclass(frozen=True)
class CitationReport:
    found: List[str]              # in the order they appear in the answer
    unique: Set[str]              # deduped
    supported: Set[str]            # IDs that match a retrieved chunk
    unsupported: Set[str]          # IDs that do NOT match any retrieved chunk

    @property
    def is_fully_grounded(self) -> bool:
        """True iff there are citations and every one is supported."""
        return bool(self.unique) and not self.unsupported


def extract_citations(text: str) -> List[str]:
    """Return every citation token in the order it appears."""
    return _CITATION_RE.findall(text or "")


def validate_citations(
    text: str,
    retrieved: Iterable[RetrievedChunk],
) -> CitationReport:
    """Classify every citation in `text` as supported or unsupported.

    A citation is supported iff its ID matches the `artifact_id` of one
    of the retrieved chunks. Anything else counts as a hallucinated
    citation.
    """
    found = extract_citations(text)
    unique = set(found)
    allowed = {chunk.artifact_id for chunk in retrieved}
    supported = unique & allowed
    unsupported = unique - allowed
    return CitationReport(
        found=found,
        unique=unique,
        supported=supported,
        unsupported=unsupported,
    )

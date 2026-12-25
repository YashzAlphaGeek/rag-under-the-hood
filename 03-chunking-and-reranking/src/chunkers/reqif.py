"""Chunk a ReqIF-style export into one Chunk per SPEC-OBJECT.

This is the whole point of domain-aware chunking: a ReqIF export can
contain hundreds of requirements in a single file. Embedding the file
as one blob throws away the thing a retriever most needs - the granular
match. A requirement is a natural atomic unit, so each becomes its own
chunk, with its DOORS-style ID preserved as the chunk_id.

The XML parsed here is a *simplified* ReqIF subset using the real OMG
tag names (SPEC-OBJECTS, SPEC-OBJECT, VALUES, ATTRIBUTE-VALUE-STRING).
Real ReqIF exports are more verbose - that's a Phase-3.5+ concern.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Dict, List

from .base import Chunk


class ReqIFChunker:
    """Parse ReqIF-flavoured XML and emit one Chunk per SPEC-OBJECT."""

    #: Tag we expect for the text payload of a requirement.
    TEXT_ATTR = "TEXT"

    def chunk(self, source: str) -> List[Chunk]:
        root = ET.fromstring(source)
        chunks: List[Chunk] = []
        for spec_obj in self._iter_named(root, "SPEC-OBJECT"):
            chunk_id = spec_obj.get("IDENTIFIER")
            if not chunk_id:
                continue

            values = self._collect_values(spec_obj)
            text = values.get(self.TEXT_ATTR)
            if not text:
                # Without a TEXT attribute there's nothing meaningful to embed.
                continue

            metadata: Dict[str, str] = {
                "artifact_id": chunk_id,
                "artifact_type": "requirement",
                "source": "ReqIF",
            }
            # Promote common attributes (ASIL, PROJECT) to first-class metadata
            # so they can be used as retrieval filters later.
            for attr_name, meta_key in [
                ("ASIL", "asil"),
                ("PROJECT", "project"),
                ("TITLE", "title"),
            ]:
                if attr_name in values:
                    metadata[meta_key] = values[attr_name]

            chunks.append(Chunk(chunk_id=chunk_id, text=text, metadata=metadata))
        return chunks

    def _collect_values(self, spec_obj: ET.Element) -> Dict[str, str]:
        """Collapse a SPEC-OBJECT's VALUES/* into a plain {attribute-name: value} dict.

        The ReqIF model wraps each value in an ATTRIBUTE-VALUE-STRING whose
        inner DEFINITION points at the attribute's name. We flatten that
        indirection here so the rest of the code sees a simple dict.
        """
        out: Dict[str, str] = {}
        for value_el in self._iter_named(spec_obj, "ATTRIBUTE-VALUE-STRING"):
            the_value = value_el.get("THE-VALUE")
            if the_value is None:
                continue
            definition_ref = self._first_named(value_el, "ATTRIBUTE-DEFINITION-STRING-REF")
            if definition_ref is None or definition_ref.text is None:
                continue
            out[definition_ref.text.strip()] = the_value.strip()
        return out

    @staticmethod
    def _local_name(tag: str) -> str:
        """Strip the XML namespace prefix from a tag name (`{ns}FOO` -> `FOO`)."""
        return tag.split("}", 1)[-1] if "}" in tag else tag

    @classmethod
    def _iter_named(cls, element: ET.Element, name: str):
        """Namespace-agnostic equivalent of element.iter(name)."""
        for el in element.iter():
            if cls._local_name(el.tag) == name:
                yield el

    @classmethod
    def _first_named(cls, element: ET.Element, name: str):
        for el in cls._iter_named(element, name):
            return el
        return None

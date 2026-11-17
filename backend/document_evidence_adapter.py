"""Adapt retrieved agricultural document chunks to FarmSaathi evidence records."""

from __future__ import annotations
from collections.abc import Mapping, Sequence
import math
from typing import Any

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from document_retrieval import DocumentRetriever


_LANGUAGE_ALIASES = {
    "en": "english",
    "en-in": "english",
    "english": "english",
    "hi": "hindi",
    "hi-in": "hindi",
    "hindi": "hindi",
    "mr": "marathi",
    "mr-in": "marathi",
    "marathi": "marathi",
    "kn": "kannada",
    "kn-in": "kannada",
    "kannada": "kannada",
}


def _canonical_language(value: str) -> str:
    folded = value.strip().casefold().replace("_", "-")
    return _LANGUAGE_ALIASES.get(folded, folded)


def document_results_to_evidence(
    results: Sequence[Mapping[str, Any]],
    language: str,
    intent: str | None = None,
) -> list[dict[str, Any]]:
    """Map ranked document results to the evidence shape used by FarmSaathi."""
    if not isinstance(language, str):
        return []
    requested_language = _canonical_language(language)
    requested_intent = (
        intent.strip().casefold()
        if isinstance(intent, str)
        else None
    )
    evidence: list[dict[str, Any]] = []

    for result in results:
        if not isinstance(result, Mapping):
            continue
        metadata = result.get("metadata")
        if not isinstance(metadata, Mapping):
            continue

        result_language = metadata.get("language")
        if (
            not isinstance(result_language, str)
            or not result_language.strip()
            or _canonical_language(result_language) != requested_language
        ):
            continue

        topic = metadata.get("topic")
        if (
            requested_intent is not None
            and isinstance(topic, str)
            and topic.strip()
            and topic.strip().casefold() != requested_intent
        ):
            continue

        try:
            distance = float(result["cosine_distance"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(distance) or not 0.0 <= distance <= 2.0:
            continue
        text = result.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        similarity = max(0.0, min(1.0, 1.0 - distance / 2.0))
        evidence.append(
            {
                "text": text,
                "topic": topic,
                "language": result_language,
                "source_url": metadata.get("source_url"),
                "source": metadata.get("organization"),
                "title": metadata.get("title"),
                "crop": metadata.get("crop"),
                "publication_date": metadata.get("publication_date"),
                "section_heading": metadata.get("section_heading"),
                "document_id": metadata.get("document_id"),
                "similarity": similarity,
            }
        )

    return evidence


def retrieve_document_evidence(
    retriever: DocumentRetriever,
    question: str,
    language: str,
    intent: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve chunks with a caller-owned retriever and map them to evidence."""
    results = retriever.retrieve(question)
    return document_results_to_evidence(results, language, intent)

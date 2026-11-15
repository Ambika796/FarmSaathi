"""Unit tests for mapping document retrieval results to FarmSaathi evidence."""

import copy
import math
import unittest
from typing import Any

from document_evidence_adapter import (
    document_results_to_evidence,
    retrieve_document_evidence,
)


class FakeRetriever:
    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.results = results
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        self.queries.append(query)
        return self.results


class DocumentEvidenceAdapterTests(unittest.TestCase):
    @staticmethod
    def sample_result(
        *,
        text: str = "Tomato leaves show yellowing.",
        distance: Any = 0.4,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": "chunk-1",
            "text": text,
            "cosine_distance": distance,
            "metadata": metadata
            if metadata is not None
            else {
                "topic": "crop_health",
                "language": "English",
                "source_url": "https://example.gov.in/tomato",
                "organization": "Agriculture University",
                "title": "Tomato field guide",
                "crop": "tomato",
                "publication_date": "2025-02-10",
                "section_heading": "Leaf symptoms",
                "document_id": "doc-tomato-1",
            },
        }

    def test_maps_all_supported_evidence_fields_and_similarity(self) -> None:
        result = self.sample_result(distance=0.4)

        evidence = document_results_to_evidence([result], "English")

        self.assertEqual(
            evidence,
            [
                {
                    "text": "Tomato leaves show yellowing.",
                    "topic": "crop_health",
                    "language": "English",
                    "source_url": "https://example.gov.in/tomato",
                    "source": "Agriculture University",
                    "title": "Tomato field guide",
                    "crop": "tomato",
                    "publication_date": "2025-02-10",
                    "section_heading": "Leaf symptoms",
                    "document_id": "doc-tomato-1",
                    "similarity": 0.8,
                }
            ],
        )

    def test_language_matching_is_case_insensitive(self) -> None:
        result = self.sample_result(metadata={"language": "eNgLiSh"})

        evidence = document_results_to_evidence([result], "ENGLISH")

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["language"], "eNgLiSh")

    def test_supported_language_codes_match_canonical_languages(self) -> None:
        for requested, metadata in (
            ("English", "en-IN"),
            ("Marathi", "mr"),
            ("Hindi", "hi-IN"),
            ("Kannada", "kn"),
        ):
            with self.subTest(language=requested):
                result = self.sample_result(
                    metadata={"language": metadata, "topic": "crop_health"}
                )
                evidence = document_results_to_evidence(
                    [result],
                    requested,
                    "crop_health",
                )
                self.assertEqual(len(evidence), 1)

    def test_malformed_results_and_missing_text_are_skipped(self) -> None:
        results = [
            None,
            {"metadata": None, "cosine_distance": 0.1, "text": "bad metadata"},
            self.sample_result(text=None),
        ]

        evidence = document_results_to_evidence(results, "English")

        self.assertEqual(evidence, [])

    def test_excludes_missing_and_mismatched_language_metadata(self) -> None:
        results = [
            self.sample_result(metadata={"topic": "crop_health"}),
            self.sample_result(metadata={"language": ""}),
            self.sample_result(metadata={"language": "Hindi"}),
            self.sample_result(metadata={"language": "English"}),
        ]

        evidence = document_results_to_evidence(results, "English")

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["language"], "English")

    def test_intent_excludes_results_with_different_topic(self) -> None:
        results = [
            self.sample_result(
                metadata={"language": "English", "topic": "irrigation"}
            ),
            self.sample_result(
                metadata={"language": "English", "topic": "crop_health"}
            ),
        ]

        evidence = document_results_to_evidence(
            results,
            "English",
            intent="crop_health",
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["topic"], "crop_health")

    def test_missing_topic_is_not_rejected_when_intent_is_supplied(self) -> None:
        result = self.sample_result(metadata={"language": "English"})

        evidence = document_results_to_evidence(
            [result],
            "English",
            intent="crop_health",
        )

        self.assertEqual(len(evidence), 1)
        self.assertIsNone(evidence[0]["topic"])

    def test_preserves_input_order_and_does_not_mutate_results(self) -> None:
        results = [
            self.sample_result(
                text="First result",
                distance=0.2,
                metadata={"language": "English", "topic": "crop_health"},
            ),
            self.sample_result(
                text="Second result",
                distance=0.6,
                metadata={"language": "English", "topic": "crop_health"},
            ),
        ]
        original = copy.deepcopy(results)

        evidence = document_results_to_evidence(results, "English")

        self.assertEqual(
            [item["text"] for item in evidence],
            ["First result", "Second result"],
        )
        self.assertEqual(results, original)

    def test_similarity_conversion_at_distance_boundaries_and_midpoint(self) -> None:
        results = [
            self.sample_result(text="zero", distance=0.0),
            self.sample_result(text="one", distance=1.0),
            self.sample_result(text="two", distance=2.0),
        ]

        evidence = document_results_to_evidence(results, "English")

        self.assertEqual(
            [item["similarity"] for item in evidence],
            [1.0, 0.5, 0.0],
        )

    def test_malformed_non_finite_and_out_of_range_distances_are_skipped(self) -> None:
        results = [
            self.sample_result(text="missing", distance=None),
            self.sample_result(text="not numeric", distance="not-a-number"),
            self.sample_result(text="nan", distance=math.nan),
            self.sample_result(text="infinity", distance=math.inf),
            self.sample_result(text="negative", distance=-0.01),
            self.sample_result(text="too large", distance=2.01),
            self.sample_result(text="valid", distance=1.0),
        ]

        evidence = document_results_to_evidence(results, "English")

        self.assertEqual([item["text"] for item in evidence], ["valid"])

    def test_retrieve_helper_uses_supplied_retriever_and_maps_results(self) -> None:
        retriever = FakeRetriever(
            [
                self.sample_result(
                    text="Retrieved result",
                    distance=0.0,
                    metadata={"language": "English", "topic": "crop_health"},
                )
            ]
        )

        evidence = retrieve_document_evidence(
            retriever,
            "Why are leaves yellow?",
            "English",
            "crop_health",
        )

        self.assertEqual(retriever.queries, ["Why are leaves yellow?"])
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["text"], "Retrieved result")
        self.assertEqual(evidence[0]["similarity"], 1.0)


if __name__ == "__main__":
    unittest.main()

"""Isolated integration tests for optional document evidence in the retrieval chain."""

import unittest
import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from document_ingestion import ingest_documents
from document_retrieval import DocumentRetriever
from knowledge_base import build_retrieval_chain
from knowledge_store import ChromaDocumentStore


class TomatoEmbeddingModel:
    def encode(
        self,
        texts: Any,
        convert_to_tensor: bool = False,
        convert_to_numpy: bool = False,
    ) -> Any:
        del convert_to_tensor, convert_to_numpy
        single = isinstance(texts, str)
        values = [texts] if single else texts
        embeddings = [
            [1.0, 0.0, 0.0]
            if "tomato" in text.casefold() or "leaf" in text.casefold()
            else [0.0, 1.0, 0.0]
            for text in values
        ]
        return embeddings[0] if single else embeddings


class FakeDocumentRetriever(DocumentRetriever):
    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.results = results
        self.queries: list[str] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> list[dict[str, Any]]:
        del top_k, max_distance
        self.queries.append(query)
        return self.results


class DocumentEvidenceIntegrationTests(unittest.TestCase):
    @staticmethod
    def document_result(
        *,
        chunk_id: str,
        language: str = "English",
        topic: str | None = "crop_health",
        document_id: str | None = None,
        section_heading: str | None = None,
        text: str | None = None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {"language": language}
        if topic is not None:
            metadata["topic"] = topic
        if document_id is not None:
            metadata["document_id"] = document_id
        if section_heading is not None:
            metadata["section_heading"] = section_heading
        return {
            "id": chunk_id,
            "text": text or f"Document evidence {chunk_id}",
            "metadata": metadata,
            "cosine_distance": 0.4,
        }

    @staticmethod
    def curated_evidence() -> list[dict[str, Any]]:
        return [
            {
                "topic": "crop_health",
                "language": "English",
                "text": "Curated evidence",
                "source": "FarmSaathi",
                "source_url": None,
                "similarity": 0.72,
            }
        ]

    def test_default_chain_returns_curated_evidence_unchanged(self) -> None:
        curated = self.curated_evidence()
        model = object()
        embeddings = object()
        chain = build_retrieval_chain(model=model, knowledge_embeddings=embeddings)
        with patch("knowledge_base.retrieve_knowledge", return_value=curated) as retrieve:
            result = chain.invoke({
                "question": "Why are tomato leaves yellow?",
                "language": "English",
                "intent": "crop_health",
            })

        self.assertIs(result["evidence"], curated)
        self.assertEqual(result["evidence"], curated)
        retrieve.assert_called_once_with(
            question="Why are tomato leaves yellow?",
            language="English",
            model=model,
            knowledge_embeddings=embeddings,
            top_k=2,
            intent="crop_health",
            context=None,
        )

    def test_optional_retrieval_appends_document_evidence_after_curated(self) -> None:
        curated = self.curated_evidence()
        retriever = FakeDocumentRetriever([
            self.document_result(
                chunk_id="doc-1",
                document_id="document-1",
                section_heading="Symptoms",
            )
        ])
        chain = build_retrieval_chain(
            model=object(),
            knowledge_embeddings=object(),
            document_retriever=retriever,
        )
        with patch("knowledge_base.retrieve_knowledge", return_value=curated):
            result = chain.invoke({
                "question": "Why are tomato leaves yellow?",
                "language": "English",
                "intent": "crop_health",
            })

        self.assertEqual(retriever.queries, ["Why are tomato leaves yellow?"])
        self.assertEqual(
            [item["text"] for item in result["evidence"]],
            ["Curated evidence", "Document evidence doc-1"],
        )
        self.assertEqual(result["evidence"][0], curated[0])
        self.assertEqual(result["evidence"][1]["document_id"], "document-1")

    def test_optional_documents_are_filtered_by_language_and_intent(self) -> None:
        retriever = FakeDocumentRetriever([
            self.document_result(
                chunk_id="wrong-language",
                language="Hindi",
                document_id="hindi-doc",
            ),
            self.document_result(
                chunk_id="wrong-topic",
                topic="irrigation",
                document_id="irrigation-doc",
            ),
            self.document_result(
                chunk_id="matching",
                topic="CROP_HEALTH",
                document_id="matching-doc",
            ),
            self.document_result(
                chunk_id="missing-topic",
                topic=None,
                document_id="no-topic-doc",
            ),
        ])
        chain = build_retrieval_chain(
            model=object(),
            knowledge_embeddings=object(),
            document_retriever=retriever,
        )
        with patch("knowledge_base.retrieve_knowledge", return_value=[]):
            result = chain.invoke({
                "question": "How are my tomato plants?",
                "language": "english",
                "intent": "crop_health",
            })

        self.assertEqual(
            [item["text"] for item in result["evidence"]],
            ["Document evidence matching", "Document evidence missing-topic"],
        )

    def test_supported_response_languages_filter_document_evidence(self) -> None:
        retriever = FakeDocumentRetriever([
            self.document_result(chunk_id="english", language="English"),
            self.document_result(chunk_id="marathi", language="Marathi"),
            self.document_result(chunk_id="hindi", language="Hindi"),
            self.document_result(chunk_id="kannada", language="Kannada"),
        ])
        chain = build_retrieval_chain(
            model=object(),
            knowledge_embeddings=object(),
            document_retriever=retriever,
        )
        with patch("knowledge_base.retrieve_knowledge", return_value=[]):
            for language in ("English", "Marathi", "Hindi", "Kannada"):
                with self.subTest(language=language):
                    result = chain.invoke({
                        "question": "How should I inspect my tomato leaves?",
                        "language": language,
                        "intent": "crop_health",
                    })
                    self.assertEqual(result["language"], language)
                    self.assertEqual(len(result["evidence"]), 1)
                    self.assertEqual(result["evidence"][0]["language"], language)

    def test_document_chunks_are_deduplicated_without_reordering(self) -> None:
        retriever = FakeDocumentRetriever([
            self.document_result(
                chunk_id="first",
                document_id="same-doc",
                section_heading="Symptoms",
            ),
            self.document_result(
                chunk_id="duplicate",
                document_id="same-doc",
                section_heading="Symptoms",
            ),
            self.document_result(
                chunk_id="other-section",
                document_id="same-doc",
                section_heading="Treatment",
            ),
            self.document_result(chunk_id="no-id-1"),
            self.document_result(chunk_id="no-id-2"),
        ])
        chain = build_retrieval_chain(
            model=object(),
            knowledge_embeddings=object(),
            document_retriever=retriever,
        )
        with patch("knowledge_base.retrieve_knowledge", return_value=[]):
            result = chain.invoke({
                "question": "Tomato guidance",
                "language": "English",
            })

        self.assertEqual(
            [item["text"] for item in result["evidence"]],
            [
                "Document evidence first",
                "Document evidence other-section",
                "Document evidence no-id-1",
                "Document evidence no-id-2",
            ],
        )

    def test_same_document_id_from_distinct_sources_is_not_merged(self) -> None:
        first = self.document_result(
            chunk_id="first",
            document_id="reused-id",
            section_heading="Symptoms",
        )
        second = self.document_result(
            chunk_id="second",
            document_id="reused-id",
            section_heading="Symptoms",
        )
        first["metadata"].update({"source_url": "https://example.gov.in/a"})
        second["metadata"].update({"source_url": "https://example.gov.in/b"})
        retriever = FakeDocumentRetriever([first, second])
        chain = build_retrieval_chain(
            model=object(),
            knowledge_embeddings=object(),
            document_retriever=retriever,
        )
        with patch("knowledge_base.retrieve_knowledge", return_value=[]):
            result = chain.invoke({
                "question": "Tomato guidance",
                "language": "English",
            })

        self.assertEqual(len(result["evidence"]), 2)

    def test_document_retrieval_failure_retains_curated_evidence(self) -> None:
        curated = self.curated_evidence()

        class FailingRetriever(FakeDocumentRetriever):
            def retrieve(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
                del query, kwargs
                raise RuntimeError("temporary document store failure")

        chain = build_retrieval_chain(
            model=object(),
            knowledge_embeddings=object(),
            document_retriever=FailingRetriever([]),
        )
        with patch("knowledge_base.retrieve_knowledge", return_value=curated):
            result = chain.invoke({
                "question": "Why are tomato leaves yellow?",
                "language": "English",
                "intent": "crop_health",
            })

        self.assertEqual(result["evidence"], curated)

    def test_sample_ingestion_retrieval_and_response_evidence_end_to_end(self) -> None:
        backend = Path(__file__).resolve().parent
        sample_path = backend / "sample_documents" / "tomato_leaf_health.txt"
        with tempfile.TemporaryDirectory(prefix="farmsaathi-e2e-documents-") as root:
            root_path = Path(root)
            database_path = root_path / "document-chroma"
            unrelated_path = root_path / "cotton_guide.txt"
            unrelated_path.write_text(
                "Cotton-specific aphid scouting and plant guidance.",
                encoding="utf-8",
            )
            unrelated_path.with_suffix(".json").write_text(
                json.dumps({
                    "title": "Unrelated cotton document",
                    "organization": "Test source",
                    "language": "English",
                    "crop": "cotton",
                    "topic": "crop_health",
                }),
                encoding="utf-8",
            )
            store = ChromaDocumentStore(database_path)
            try:
                ingestion = ingest_documents(
                    [sample_path, unrelated_path],
                    store,
                    TomatoEmbeddingModel(),
                )
                self.assertEqual(ingestion["documents"], 2)
            finally:
                store.client.close()

            retriever = DocumentRetriever(
                database_path,
                model=TomatoEmbeddingModel(),
                max_distance=0.2,
            )
            try:
                curated = self.curated_evidence()
                context = {
                    "crop": "tomato",
                    "soil_type": "loamy soil",
                    "crop_age": "45 days",
                }
                with patch(
                    "knowledge_base.retrieve_knowledge",
                    return_value=curated,
                ) as retrieve_curated:
                    chain = build_retrieval_chain(
                        model=object(),
                        knowledge_embeddings=object(),
                        document_retriever=retriever,
                    )
                    result = chain.invoke({
                        "question": (
                            "Why are the older lower leaves of my tomato plant "
                            "turning yellow?"
                        ),
                        "language": "English",
                        "intent": "crop_health",
                        "context": context,
                    })

                    follow_up = chain.invoke({
                        "question": "What should I check first?",
                        "language": "English",
                        "intent": "crop_health",
                        "context": context,
                    })

                self.assertEqual(result["language"], "English")
                self.assertEqual(result["evidence"][0], curated[0])
                self.assertGreaterEqual(len(result["evidence"]), 2)
                document_evidence = result["evidence"][1:]
                self.assertTrue(document_evidence)
                self.assertTrue(
                    all(item["crop"] == "tomato" for item in document_evidence)
                )
                tomato_evidence = document_evidence[0]
                self.assertEqual(tomato_evidence["crop"], "tomato")
                self.assertEqual(
                    tomato_evidence["title"],
                    "Tomato Leaf Health: Field Observation Guide",
                )
                self.assertEqual(tomato_evidence["language"], "English")
                self.assertNotIn(
                    "cotton",
                    " ".join(item["text"] for item in document_evidence).casefold(),
                )
                self.assertEqual(follow_up["language"], "English")
                self.assertEqual(retrieve_curated.call_args_list[1].kwargs["context"], context)
            finally:
                retriever.close()

    def test_invalid_question_keeps_existing_error_and_skips_document_retrieval(self) -> None:
        retriever = FakeDocumentRetriever([])
        chain = build_retrieval_chain(
            model=object(),
            knowledge_embeddings=object(),
            document_retriever=retriever,
        )

        with self.assertRaisesRegex(ValueError, "non-empty question"):
            chain.invoke({"question": "  ", "language": "English"})

        self.assertEqual(retriever.queries, [])


if __name__ == "__main__":
    unittest.main()

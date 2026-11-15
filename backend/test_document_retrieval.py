"""Isolated tests for read-only FarmSaathi document retrieval."""

import tempfile
import unittest
from pathlib import Path

import chromadb

from document_retrieval import COLLECTION_NAME, DocumentRetriever


class QueryEmbeddingModel:
    def encode(self, text: str, convert_to_numpy: bool = True) -> list[float]:
        del convert_to_numpy
        folded = text.casefold()
        if "tomato" in folded or "leaf" in folded:
            return [1.0, 0.0, 0.0]
        if "rice" in folded or "irrigation" in folded:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class DocumentRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory(
            prefix="farmsaathi-retrieval-test-"
        )
        self.db_path = Path(self.directory.name)
        self.client = chromadb.PersistentClient(path=str(self.db_path))
        self.collection = self.client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.collection.add(
            ids=["tomato-leaf", "rice-irrigation"],
            documents=[
                "Tomato leaves may yellow due to several possible causes.",
                "Check rice-field water levels and avoid unnecessary water loss.",
            ],
            embeddings=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            metadatas=[
                {
                    "document_id": "doc-tomato",
                    "title": "Tomato field guide",
                    "organization": "Agriculture University",
                    "language": "English",
                    "crop": "tomato",
                    "topic": "crop_health",
                    "publication_date": "2025-01-15",
                    "source_url": "https://example.gov.in/tomato",
                    "section_heading": "Leaf symptoms",
                    "chunk_index": 0,
                },
                {
                    "document_id": "doc-rice",
                    "title": "Rice water management",
                    "organization": "Agriculture Department",
                    "language": "English",
                    "crop": "rice",
                    "topic": "irrigation",
                    "publication_date": "2024-06-01",
                    "source_url": "https://example.gov.in/rice",
                    "section_heading": "Water levels",
                    "chunk_index": 0,
                },
            ],
        )
        self.client.close()
        self.retriever = DocumentRetriever(
            self.db_path,
            model=QueryEmbeddingModel(),
            max_distance=0.2,
            top_k=5,
        )

    def tearDown(self) -> None:
        self.retriever.close()
        self.directory.cleanup()

    def test_relevant_query_returns_text_metadata_and_cosine_distance(self) -> None:
        results = self.retriever.retrieve("Why are my tomato leaves yellow?")

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result["id"], "tomato-leaf")
        self.assertIn("Tomato leaves", result["text"])
        self.assertEqual(result["metadata"]["crop"], "tomato")
        self.assertEqual(result["metadata"]["topic"], "crop_health")
        self.assertEqual(
            result["metadata"]["source_url"],
            "https://example.gov.in/tomato",
        )
        self.assertEqual(
            result["metadata"]["publication_date"],
            "2025-01-15",
        )
        self.assertLessEqual(result["cosine_distance"], 0.2)

    def test_empty_collection_returns_no_evidence(self) -> None:
        collection = self.retriever.client.get_collection(name=COLLECTION_NAME)
        collection.delete(ids=["tomato-leaf", "rice-irrigation"])

        self.assertEqual(self.retriever.retrieve("tomato leaves"), [])

    def test_unrelated_query_returns_no_evidence(self) -> None:
        self.assertEqual(self.retriever.retrieve("Who won the football match?"), [])

    def test_metadata_is_preserved_without_filtering_or_rewriting(self) -> None:
        results = self.retriever.retrieve(
            "Tomato leaf problem",
            max_distance=0.01,
        )

        self.assertEqual(
            results[0]["metadata"],
            {
                "document_id": "doc-tomato",
                "title": "Tomato field guide",
                "organization": "Agriculture University",
                "language": "English",
                "crop": "tomato",
                "topic": "crop_health",
                "publication_date": "2025-01-15",
                "source_url": "https://example.gov.in/tomato",
                "section_heading": "Leaf symptoms",
                "chunk_index": 0,
            },
        )

    def test_invalid_limits_and_empty_query_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.retriever.retrieve("tomato", max_distance=2.1)
        with self.assertRaises(ValueError):
            self.retriever.retrieve(" ")
        with self.assertRaises(ValueError):
            DocumentRetriever(
                self.db_path,
                model=QueryEmbeddingModel(),
                max_distance=float("nan"),
            )

    def test_missing_collection_returns_no_evidence(self) -> None:
        empty_directory = tempfile.TemporaryDirectory(
            prefix="farmsaathi-retrieval-empty-"
        )
        self.addCleanup(empty_directory.cleanup)
        client = chromadb.PersistentClient(path=empty_directory.name)
        client.create_collection(name="unrelated_collection")
        client.close()
        retriever = DocumentRetriever(
            empty_directory.name,
            model=QueryEmbeddingModel(),
        )
        self.addCleanup(retriever.close)

        self.assertEqual(retriever.retrieve("tomato leaves"), [])

    def test_production_curated_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "production.*chroma_db"):
            DocumentRetriever(
                Path(__file__).resolve().parent / "chroma_db",
                model=QueryEmbeddingModel(),
            )

    def test_missing_database_path_is_rejected_without_creating_it(self) -> None:
        missing_path = self.db_path / "missing"
        with self.assertRaisesRegex(FileNotFoundError, "Ingest documents"):
            DocumentRetriever(missing_path, model=QueryEmbeddingModel())
        self.assertFalse(missing_path.exists())


if __name__ == "__main__":
    unittest.main()

"""Offline tests for local document extraction and isolated Chroma ingestion."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from document_ingestion import (
    ExtractedDocument,
    chunk_document,
    extract_document,
    ingest_documents,
)
from knowledge_store import ChromaDocumentStore


class DeterministicEmbeddingModel:
    def encode(self, texts, convert_to_tensor=False):
        del convert_to_tensor
        return [
            [
                float((sum(text.encode("utf-8")) % 97) + 1),
                float(len(text) + 1),
                1.0,
            ]
            for text in texts
        ]


class DocumentExtractionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="farmsaathi-ingest-files-")
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_text_extraction_normalizes_text_and_reads_sidecar_metadata(self):
        source = self.root / "tomato_guide.txt"
        source.write_text(
            "Tomato guide\r\n\r\nCheck  soil   moisture before irrigation.",
            encoding="utf-8",
        )
        source.with_suffix(".json").write_text(
            json.dumps({
                "source_url": "https://example.gov.in/tomato",
                "title": "Tomato guide",
                "organization": "Agriculture Department",
                "language": "English",
                "crop": "tomato",
                "topic": "irrigation",
                "publication_date": "2025-06-01",
            }),
            encoding="utf-8",
        )

        document = extract_document(source)

        self.assertEqual(
            document.text,
            "Tomato guide\n\nCheck soil moisture before irrigation.",
        )
        self.assertEqual(document.metadata["source_url"], "https://example.gov.in/tomato")
        self.assertEqual(document.metadata["organization"], "Agriculture Department")
        self.assertEqual(document.metadata["publication_date"], "2025-06-01")

    def test_html_extracts_headings_metadata_and_omits_navigation(self):
        source = self.root / "guide.html"
        source.write_text(
            """<!doctype html>
            <html lang="en">
              <head>
                <title>Tomato advisory</title>
                <meta name="author" content="State Agriculture University">
                <meta name="date" content="2024-08-12">
                <link rel="canonical" href="https://example.gov.in/tomato">
              </head>
              <body>
                <nav>Home | Schemes</nav>
                <main><h1>Tomato advisory</h1>
                  <h2>Water management</h2>
                  <p>Check soil moisture before irrigation.</p>
                </main>
                <footer>Copyright navigation footer</footer>
              </body>
            </html>""",
            encoding="utf-8",
        )

        document = extract_document(source)

        self.assertIn("## Water management", document.text)
        self.assertIn("Check soil moisture before irrigation.", document.text)
        self.assertNotIn("Home | Schemes", document.text)
        self.assertNotIn("Copyright navigation footer", document.text)
        self.assertEqual(document.metadata["title"], "Tomato advisory")
        self.assertEqual(
            document.metadata["organization"],
            "State Agriculture University",
        )
        self.assertEqual(document.metadata["language"], "en")
        self.assertEqual(document.metadata["publication_date"], "2024-08-12")
        self.assertEqual(
            document.metadata["source_url"],
            "https://example.gov.in/tomato",
        )

    def test_pdf_extraction_uses_page_text_and_embedded_metadata(self):
        source = self.root / "guide.pdf"
        source.write_bytes(b"%PDF-test")
        fake_reader = SimpleNamespace(
            pages=[
                SimpleNamespace(
                    extract_text=lambda: (
                        "Tomato guide\nPage 1 of 2\nCheck soil moisture."
                    )
                ),
                SimpleNamespace(
                    extract_text=lambda: (
                        "Tomato guide\nPage 2 of 2\nAvoid waterlogging."
                    )
                ),
            ],
            metadata={
                "/Title": "Tomato guide",
                "/Author": "Agriculture University",
                "/Subject": "irrigation",
                "/CreationDate": "D:20250102030405Z",
            },
        )
        with patch.dict(
            "sys.modules",
            {"pypdf": SimpleNamespace(PdfReader=lambda _: fake_reader)},
        ):
            document = extract_document(source)

        self.assertIn("Tomato guide", document.text)
        self.assertIn("Check soil moisture.", document.text)
        self.assertIn("Avoid waterlogging.", document.text)
        self.assertNotIn("Page 1 of 2", document.text)
        self.assertEqual(document.metadata["title"], "Tomato guide")
        self.assertEqual(document.metadata["organization"], "Agriculture University")
        self.assertEqual(document.metadata["topic"], "irrigation")
        self.assertEqual(document.metadata["publication_date"], "2025-01-02")


class ChunkingAndStorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="farmsaathi-ingest-db-")
        self.store = ChromaDocumentStore(self.directory.name)
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(self.store.client.close)

    def test_chunking_preserves_headings_and_stable_ids(self):
        document = ExtractedDocument(
            "## Irrigation\n"
            + ("Check root-zone moisture before watering. Avoid waterlogging. " * 8)
            + "\n\n## Symptoms\n"
            + ("Observe older leaves and record changes. " * 8),
            {
                "title": "Field guide",
                "organization": "Agriculture University",
                "language": "English",
                "crop": "tomato",
                "topic": "crop_health",
                "publication_date": "2025-01-01",
                "source_url": "https://example.gov.in/guide",
            },
        )

        chunks = chunk_document(document, chunk_size=180, overlap=25)
        repeated = chunk_document(document, chunk_size=180, overlap=25)

        self.assertGreater(len(chunks), 2)
        self.assertEqual(
            [chunk["chunk_id"] for chunk in chunks],
            [chunk["chunk_id"] for chunk in repeated],
        )
        self.assertEqual(chunks[0]["section_heading"], "Irrigation")
        self.assertTrue(any(chunk["section_heading"] == "Symptoms" for chunk in chunks))
        self.assertTrue(all(len(chunk["text"]) <= 180 for chunk in chunks))
        self.assertEqual(chunks[0]["organization"], "Agriculture University")
        self.assertEqual(chunks[0]["source_url"], "https://example.gov.in/guide")

    def test_repeated_ingestion_keeps_same_ids_without_duplicates(self):
        source = Path(self.directory.name) / "crop_guide.txt"
        source.write_text(
            "## Irrigation\n"
            + ("Check moisture before watering. Avoid waterlogging. " * 7),
            encoding="utf-8",
        )
        source.with_suffix(".json").write_text(
            json.dumps({
                "title": "Crop guide",
                "organization": "Test agriculture office",
                "language": "English",
                "crop": "tomato",
                "topic": "irrigation",
                "publication_date": "2025-01-01",
                "source_url": "https://example.gov.in/crop-guide",
            }),
            encoding="utf-8",
        )
        model = DeterministicEmbeddingModel()

        first = ingest_documents(
            [source], self.store, model, chunk_size=180, overlap=20
        )
        first_ids = self.store.collection.get(include=[])["ids"]
        second = ingest_documents(
            [source], self.store, model, chunk_size=180, overlap=20
        )
        stored = self.store.collection.get(
            include=["documents", "metadatas", "embeddings"]
        )

        self.assertEqual(first, second)
        self.assertGreater(first["chunks"], 1)
        self.assertEqual(len(stored["ids"]), len(first_ids))
        self.assertEqual(set(stored["ids"]), set(first_ids))
        self.assertTrue(
            all(metadata["document_hash"] for metadata in stored["metadatas"])
        )
        self.assertTrue(
            all(metadata["publication_date"] == "2025-01-01" for metadata in stored["metadatas"])
        )
        self.assertEqual(len(stored["documents"]), first["chunks"])
        self.assertTrue(all("Check moisture" in text for text in stored["documents"]))

    def test_document_ingestion_does_not_change_curated_knowledge_collection(self):
        curated = self.store.client.get_or_create_collection("farm_knowledge")
        curated.upsert(
            ids=["curated-record"],
            documents=["Existing curated guidance"],
            embeddings=[[1.0, 0.0, 0.0]],
            metadatas=[{"language": "English"}],
        )
        chunks = chunk_document(
            ExtractedDocument("Check soil moisture before irrigation.", {}),
            chunk_size=180,
            overlap=20,
        )

        self.store.add_chunks(
            chunks,
            DeterministicEmbeddingModel().encode(
                [chunk["text"] for chunk in chunks]
            ),
        )

        preserved = curated.get(ids=["curated-record"], include=["documents"])
        self.assertEqual(preserved["documents"], ["Existing curated guidance"])
        self.assertEqual(curated.count(), 1)
        self.assertEqual(self.store.collection.count(), 1)

    def test_chunking_rejects_invalid_limits(self):
        document = ExtractedDocument("A guide.", {})
        with self.assertRaises(ValueError):
            chunk_document(document, chunk_size=99)
        with self.assertRaises(ValueError):
            chunk_document(document, chunk_size=100, overlap=100)


if __name__ == "__main__":
    unittest.main()

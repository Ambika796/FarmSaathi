"""Persistent ChromaDB storage for curated agricultural knowledge."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import chromadb


logger = logging.getLogger(__name__)
SCHEMA_VERSION = "1"


class ChromaKnowledgeStore:
    """Store model-generated embeddings without configuring another embedder."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.version_path = self.path / "knowledge_version.txt"
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            name="farm_knowledge",
            metadata={"hnsw:space": "cosine", "schema_version": SCHEMA_VERSION},
        )

    @staticmethod
    def document_id(item: dict[str, Any]) -> str:
        identity = {
            key: item.get(key) or ""
            for key in ("topic", "language", "source", "source_url")
        }
        serialized = json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return "farm-" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _metadata(item: dict[str, Any]) -> dict[str, str | int | float | bool]:
        metadata: dict[str, str | int | float | bool] = {}
        for key in (
            "topic",
            "language",
            "source",
            "source_url",
            "geographic_scope",
            "content_type",
            "source_note",
            "keywords",
        ):
            value = item.get(key)
            if value is None:
                if key == "source_url":
                    metadata[key] = ""
                continue
            if isinstance(value, (str, int, float, bool)):
                metadata[key] = value
            elif isinstance(value, (list, tuple)):
                metadata[key] = ", ".join(str(part) for part in value)
        return metadata

    @staticmethod
    def _vector(embedding: Any) -> list[float]:
        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()
        if embedding and isinstance(embedding[0], list):
            embedding = embedding[0]
        return [float(value) for value in embedding]

    def sync(
        self,
        records: Sequence[dict[str, Any]],
        embeddings: Sequence[Any],
    ) -> None:
        if len(records) != len(embeddings):
            raise ValueError("Each knowledge record must have one embedding.")

        ids = [self.document_id(item) for item in records]
        if len(ids) != len(set(ids)):
            raise ValueError("Knowledge records must have unique stable identities.")

        if records:
            self.collection.upsert(
                ids=ids,
                documents=[str(item.get("text") or "") for item in records],
                embeddings=[self._vector(vector) for vector in embeddings],
                metadatas=[self._metadata(item) for item in records],
            )

        existing_ids = set(self.collection.get(include=[])["ids"])
        stale_ids = existing_ids - set(ids)
        if stale_ids:
            self.collection.delete(ids=sorted(stale_ids))

        version_data = [
            {
                "id": document_id,
                "text": str(item.get("text") or ""),
                "metadata": self._metadata(item),
            }
            for document_id, item in zip(ids, records)
        ]
        version = hashlib.sha256(
            json.dumps(
                version_data,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.version_path.write_text(version, encoding="utf-8")

    def query_ids(self, embedding: Any, language: str) -> list[str] | None:
        """Return language-filtered candidates, or None when Chroma is unavailable."""
        try:
            count = self.collection.count()
            if count == 0:
                return []
            result = self.collection.query(
                query_embeddings=[self._vector(embedding)],
                n_results=count,
                where={"language": language},
                include=["distances"],
            )
            return result["ids"][0]
        except Exception:
            logger.exception("ChromaDB retrieval failed; using in-memory ranking.")
            return None


class ChromaDocumentStore:
    """Add new document chunks without modifying or deleting existing records."""

    COLLECTION_NAME = "farm_document_chunks"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "schema_version": SCHEMA_VERSION},
        )

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings: Sequence[Any],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each document chunk must have one embedding.")

        ids = [str(chunk["chunk_id"]) for chunk in chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("Document chunks must have unique stable IDs.")

        if not chunks:
            return

        existing_ids: set[str] = set()
        for offset in range(0, len(ids), 500):
            batch_ids = ids[offset : offset + 500]
            existing_ids.update(self.collection.get(ids=batch_ids, include=[])["ids"])

        new_records = [
            (chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
            if str(chunk["chunk_id"]) not in existing_ids
        ]
        if new_records:
            new_chunks, new_embeddings = zip(*new_records)
            self.collection.add(
                ids=[str(chunk["chunk_id"]) for chunk in new_chunks],
                documents=[str(chunk["text"]) for chunk in new_chunks],
                embeddings=[
                    ChromaKnowledgeStore._vector(vector)
                    for vector in new_embeddings
                ],
                metadatas=[self._chunk_metadata(chunk) for chunk in new_chunks],
            )

    @staticmethod
    def _chunk_metadata(
        chunk: dict[str, Any],
    ) -> dict[str, str | int | float | bool]:
        metadata: dict[str, str | int | float | bool] = {}
        for key in (
            "document_id",
            "document_hash",
            "source_url",
            "title",
            "organization",
            "language",
            "crop",
            "topic",
            "publication_date",
            "section_heading",
            "chunk_index",
        ):
            value = chunk.get(key)
            if value is not None:
                metadata[key] = value
        return metadata

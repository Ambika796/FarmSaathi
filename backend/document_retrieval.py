"""Read-only retrieval from FarmSaathi's ingested document-chunk collection."""

import math
from pathlib import Path
from typing import Any

import chromadb
from database_paths import resolve_document_database_path


EMBEDDING_MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
COLLECTION_NAME = "farm_document_chunks"


class DocumentRetriever:
    """Query only existing document chunks; this class never creates or edits data."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        model: Any | None = None,
        max_distance: float = 0.6,
        top_k: int = 5,
    ) -> None:
        if not math.isfinite(max_distance) or not 0 <= max_distance <= 2:
            raise ValueError("max_distance must be a finite number between 0 and 2.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.db_path = resolve_document_database_path(db_path)

        self.client = chromadb.PersistentClient(path=str(self.db_path))
        self.model = model if model is not None else self._load_cached_model()
        self.max_distance = float(max_distance)
        self.top_k = top_k

    @staticmethod
    def _load_cached_model() -> Any:
        try:
            from sentence_transformers import SentenceTransformer

            return SentenceTransformer(
                EMBEDDING_MODEL_NAME,
                local_files_only=True,
            )
        except (ImportError, OSError):
            import main

            cls = getattr(main, "SentenceTransformer", None)
            return cls(EMBEDDING_MODEL_NAME) if cls else None

    @staticmethod
    def _vector(embedding: Any) -> list[float]:
        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()
        if (
            isinstance(embedding, (list, tuple))
            and embedding
            and isinstance(embedding[0], (list, tuple))
        ):
            embedding = embedding[0]
        if not isinstance(embedding, (list, tuple)) or not embedding:
            raise ValueError("The embedding model returned an empty vector.")

        vector = [float(value) for value in embedding]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("The embedding model returned a non-finite vector.")
        return vector

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return qualifying text, metadata, and cosine distances in rank order."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        limit_distance = self.max_distance if max_distance is None else max_distance
        if not math.isfinite(limit_distance) or not 0 <= limit_distance <= 2:
            raise ValueError("max_distance must be a finite number between 0 and 2.")
        result_limit = self.top_k if top_k is None else top_k
        if result_limit < 1:
            raise ValueError("top_k must be at least 1.")

        collections = self.client.list_collections()
        if not any(collection.name == COLLECTION_NAME for collection in collections):
            return []

        collection = self.client.get_collection(name=COLLECTION_NAME)
        collection_count = collection.count()
        if collection_count == 0:
            return []

        query_embedding = self._vector(
            self.model.encode(query.strip(), convert_to_numpy=True)
        )
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(result_limit, collection_count),
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids")
        documents = result.get("documents")
        metadatas = result.get("metadatas")
        distances = result.get("distances")
        if not ids or not isinstance(ids[0], list):
            return []
        document_rows = documents[0] if documents and documents[0] else []
        metadata_rows = metadatas[0] if metadatas and metadatas[0] else []
        distance_rows = distances[0] if distances and distances[0] else []
        matches: list[dict[str, Any]] = []
        for index, chunk_id in enumerate(ids[0]):
            if index >= len(document_rows) or index >= len(distance_rows):
                continue
            try:
                distance = float(distance_rows[index])
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(distance):
                continue
            if distance > limit_distance:
                continue
            matches.append(
                {
                    "id": chunk_id,
                    "text": document_rows[index],
                    "metadata": (
                        metadata_rows[index]
                        if index < len(metadata_rows)
                        else {}
                    ) or {},
                    "cosine_distance": distance,
                }
            )
        return matches

    def close(self) -> None:
        """Release the persistent client without mutating its collections."""
        self.client.close()

    def __enter__(self) -> "DocumentRetriever":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

"""Path validation for isolated document databases."""

import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent
PRODUCTION_CURATED_DB_PATH = BACKEND_DIR / "chroma_db"


def resolve_document_database_path(
    value: str | Path,
    *,
    production_path: str | Path = PRODUCTION_CURATED_DB_PATH,
    require_existing: bool = True,
) -> Path:
    """Resolve an existing document database and reject the curated DB path."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(
            "Set FARMSAATHI_DOCUMENT_DB_PATH to an existing, separate ChromaDB directory."
        )

    raw_path = Path(value).expanduser()
    database_path = (raw_path if raw_path.is_absolute() else BACKEND_DIR / raw_path).resolve()
    raw_prod = Path(production_path).expanduser()
    protected_path = (raw_prod if raw_prod.is_absolute() else BACKEND_DIR / raw_prod).resolve()
    if os.path.normcase(str(database_path)) == os.path.normcase(str(protected_path)):
        raise ValueError(
            "FARMSAATHI_DOCUMENT_DB_PATH must not resolve to the production "
            "backend/chroma_db directory; choose a separate document database."
        )
    if require_existing and (
        not database_path.is_dir()
        or not (database_path / "chroma.sqlite3").is_file()
    ):
        raise FileNotFoundError(
            f"No existing ChromaDB database found at {database_path}. "
            "Ingest documents into a separate database first."
        )
    return database_path


def configured_document_database_path(
    enabled: bool,
    value: str | Path | None,
    *,
    production_path: str | Path = PRODUCTION_CURATED_DB_PATH,
) -> Path | None:
    """Validate opt-in configuration without requiring it when disabled."""
    if not enabled:
        return None
    if value is None or not str(value).strip():
        raise ValueError(
            "Document retrieval is enabled, but FARMSAATHI_DOCUMENT_DB_PATH is "
            "not configured. Set it to an existing, separate ChromaDB directory."
        )
    return resolve_document_database_path(value, production_path=production_path)
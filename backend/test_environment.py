"""Isolated database paths for tests that import the application."""

import atexit
import os
import sys
import tempfile
from pathlib import Path


_test_database_root = tempfile.TemporaryDirectory(prefix="farmsaathi-app-test-")
_test_database_path = Path(_test_database_root.name)
os.environ["FARMSAATHI_CONVERSATION_DB_PATH"] = str(
    _test_database_path / "conversations.sqlite3"
)
os.environ["FARMSAATHI_KNOWLEDGE_DB_PATH"] = str(
    _test_database_path / "curated-chroma"
)
os.environ["FARMSAATHI_DOCUMENT_RETRIEVAL"] = "false"
os.environ["FARMSAATHI_DOCUMENT_DB_PATH"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_MOCK_AI"] = "true"
for _variable in (
    "FARMSAATHI_WEATHER_API_URL",
    "FARMSAATHI_MANDI_API_URL",
    "FARMSAATHI_MANDI_API_KEY",
    "FARMSAATHI_SCHEMES_API_URL",
    "FARMSAATHI_SCHEMES_API_KEY",
):
    os.environ[_variable] = ""


def _close_test_databases() -> None:
    knowledge_base = sys.modules.get("knowledge_base")
    store = getattr(knowledge_base, "_knowledge_store", None)
    if store is not None:
        store.client.close()
    _test_database_root.cleanup()


atexit.register(_close_test_databases)
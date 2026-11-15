"""Safety checks for opt-in document database configuration."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from database_paths import (
    configured_document_database_path,
    resolve_document_database_path,
)


class DocumentDatabasePathTests(unittest.TestCase):
    def test_disabled_feature_does_not_require_a_database_path(self):
        self.assertIsNone(configured_document_database_path(False, None))

    def test_enabled_feature_requires_a_configured_path(self):
        with self.assertRaisesRegex(ValueError, "FARMSAATHI_DOCUMENT_DB_PATH"):
            configured_document_database_path(True, None)

    def test_enabled_feature_requires_an_existing_chroma_database(self):
        with tempfile.TemporaryDirectory(prefix="farmsaathi-missing-doc-db-") as root:
            missing_path = Path(root) / "not-created"
            with self.assertRaisesRegex(FileNotFoundError, "Ingest documents"):
                configured_document_database_path(True, missing_path)
            self.assertFalse(missing_path.exists())

    def test_production_database_is_rejected_with_case_variation(self):
        with tempfile.TemporaryDirectory(prefix="farmsaathi-path-check-") as root:
            production_path = Path(root) / "Production-Chroma"
            production_path.mkdir()
            case_variant = str(production_path).swapcase()

            with self.assertRaisesRegex(ValueError, "production.*chroma_db"):
                resolve_document_database_path(
                    case_variant,
                    production_path=production_path,
                )

    def test_valid_separate_database_is_accepted(self):
        with tempfile.TemporaryDirectory(prefix="farmsaathi-valid-doc-db-") as root:
            database_path = Path(root) / "document-chroma"
            database_path.mkdir()
            (database_path / "chroma.sqlite3").touch()

            configured = configured_document_database_path(True, database_path)

            self.assertEqual(configured, database_path.resolve())

    def test_relative_document_database_path_resolves_to_backend_dir_from_other_cwd(self):
        backend_dir = Path(__file__).resolve().parent
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="farmsaathi-other-cwd-") as other_cwd:
            try:
                os.chdir(other_cwd)
                resolved = resolve_document_database_path("custom_doc_db", require_existing=False)
                self.assertEqual(resolved, (backend_dir / "custom_doc_db").resolve())
                self.assertNotEqual(resolved, (Path(other_cwd) / "custom_doc_db").resolve())
            finally:
                os.chdir(old_cwd)

    def test_relative_production_path_rejected(self):
        with self.assertRaisesRegex(ValueError, "production.*chroma_db"):
            resolve_document_database_path("chroma_db", require_existing=False)

    def test_relative_conversation_store_path_anchored_from_other_cwd(self):
        from conversation_store import ConversationStore
        backend_dir = Path(__file__).resolve().parent
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="farmsaathi-other-cwd-") as other_cwd:
            try:
                os.chdir(other_cwd)
                with tempfile.TemporaryDirectory(dir=backend_dir) as rel_sub:
                    sub_name = Path(rel_sub).name
                    rel_db = f"{sub_name}/test_conv.db"
                    store = ConversationStore(database_path=rel_db)
                    self.assertEqual(store.database_path, (backend_dir / rel_db).resolve())
                    self.assertTrue(store.database_path.is_file())
            finally:
                os.chdir(old_cwd)

    def test_relative_knowledge_database_path_anchored_from_other_cwd(self):
        import knowledge_base

        backend_dir = Path(__file__).resolve().parent
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="farmsaathi-other-cwd-") as other_cwd:
            try:
                os.chdir(other_cwd)
                with (
                    patch.dict(os.environ, {"FARMSAATHI_KNOWLEDGE_DB_PATH": "custom_chroma_relative"}),
                    patch.object(knowledge_base, "_knowledge_store", None),
                    patch.object(knowledge_base, "ChromaKnowledgeStore") as mock_store,
                ):
                    model = Mock()
                    model.encode.return_value = []
                    knowledge_base.build_knowledge_embeddings(model)

                mock_store.assert_called_once_with(
                    (backend_dir / "custom_chroma_relative").resolve()
                )
            finally:
                os.chdir(old_cwd)

    def test_absolute_knowledge_database_path_is_passed_to_store(self):
        import knowledge_base

        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="farmsaathi-absolute-doc-db-") as root:
            absolute_path = (Path(root) / "custom_chroma").resolve()
            try:
                os.chdir(root)
                with (
                    patch.dict(
                        os.environ,
                        {"FARMSAATHI_KNOWLEDGE_DB_PATH": str(absolute_path)},
                    ),
                    patch.object(knowledge_base, "_knowledge_store", None),
                    patch.object(knowledge_base, "ChromaKnowledgeStore") as mock_store,
                ):
                    model = Mock()
                    model.encode.return_value = []
                    knowledge_base.build_knowledge_embeddings(model)

                mock_store.assert_called_once_with(absolute_path)
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

try:
    from sentence_transformers import SentenceTransformer
except (ImportError, OSError):
    from main import SentenceTransformer

import knowledge_base as kb


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class CuratedRetrievalSafeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SentenceTransformer(
            MODEL_NAME,
            local_files_only=True,
        )
        # Passing store=None prevents build_knowledge_embeddings from
        # creating the production Chroma store when the module is fresh.
        class NoOpStore:
            def sync(self, records, embeddings):
                pass

        cls.embeddings = kb.build_knowledge_embeddings(
            cls.model, store=NoOpStore()
        )

    def retrieve(self, question, language, intent):
        # Ensure the retrieval function cannot access a persistent store.
        with patch.object(kb, "_knowledge_store", None):
            return kb.retrieve_knowledge(
                question,
                language,
                self.model,
                self.embeddings,
                top_k=2,
                intent=intent,
            )

    def test_english_irrigation_retrieval(self):
        results = self.retrieve(
            "When should I irrigate cotton?",
            "English",
            "irrigation",
        )
        self.assertTrue(results)
        self.assertEqual(results[0]["language"], "English")
        self.assertEqual(results[0]["topic"], "irrigation")

    def test_hindi_crop_health_retrieval(self):
        results = self.retrieve(
            "मेरी फसल के पत्ते पीले हो रहे हैं",
            "Hindi",
            "crop_health",
        )
        self.assertTrue(results)
        self.assertEqual(results[0]["language"], "Hindi")
        self.assertEqual(results[0]["topic"], "crop_health")

    def test_marathi_irrigation_retrieval(self):
        results = self.retrieve(
            "माझ्या पिकाला पाणी कधी द्यावे?",
            "Marathi",
            "irrigation",
        )
        self.assertTrue(results)
        self.assertEqual(results[0]["language"], "Marathi")
        self.assertEqual(results[0]["topic"], "irrigation")

    def test_kannada_pest_management_retrieval(self):
        results = self.retrieve(
            "ಬೆಳೆ ಮೇಲೆ ಕೀಟಗಳಿದ್ದರೆ ಏನು ಮಾಡಬೇಕು?",
            "Kannada",
            "pest_management",
        )
        self.assertTrue(results)
        self.assertEqual(results[0]["language"], "Kannada")
        self.assertEqual(results[0]["topic"], "pest_management")



    def test_tomato_crop_health_excludes_cotton_specific_aphid_evidence(self):
        results = self.retrieve(
            "My tomato plant's older lower leaves are turning yellow. Why?",
            "English",
            "crop_health",
        )

        cotton_aphid_results = [
            item
            for item in results
            if "cotton aphid"
            in (
                str(item.get("source", ""))
                + " "
                + str(item.get("text", ""))
            ).lower()
        ]

        self.assertEqual(
            cotton_aphid_results,
            [],
            "Cotton-specific aphid evidence should not be returned "
            "for a tomato crop-health question.",
        )



    def test_irrelevant_question_returns_no_evidence(self):
        results = self.retrieve(
            "Explain nebulae, spacecraft, and quantum computing.",
            "English",
            "crop_advisory",
        )
        self.assertEqual(results, [])

    def test_unsupported_language_returns_no_evidence(self):
        results = self.retrieve(
            "When should I irrigate cotton?",
            "French",
            "irrigation",
        )
        self.assertEqual(results, [])

    def test_empty_question_is_rejected_by_chain(self):
        chain = kb.build_retrieval_chain(
            self.model,
            self.embeddings,
            top_k=2,
        )
        with self.assertRaisesRegex(ValueError, "non-empty question"):
            chain.invoke({
                "question": " ",
                "language": "English",
            })


if __name__ == "__main__":
    unittest.main()

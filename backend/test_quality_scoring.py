"""Regression and unit tests for response quality scoring and review requirements."""

import unittest
from quality_scoring import score_response


class QualityScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.generic_fertilizer_evidence = [
            {
                "topic": "fertilizer",
                "language": "English",
                "text": (
                    "Select fertilizer based on crop requirements and soil-test results. "
                    "Follow locally recommended application rates and timing. "
                    "Avoid excessive fertilizer use, which may harm crops and the environment."
                ),
                "source": "General fertilizer guidance",
                "source_url": None,
                "similarity": 0.572,
            }
        ]

        cls.matching_tomato_evidence = [
            {
                "topic": "crop_health",
                "language": "English",
                "text": "Yellowing of older lower leaves on tomato indicates nitrogen deficiency.",
                "source": "Tamil Nadu Agricultural University (TNAU) Agritech Portal",
                "source_url": "https://agritech.tnau.ac.in/crop_protection/tomato_diseases.html",
                "crop": "tomato",
                "document_id": "doc-tomato-leaf-yellowing",
                "similarity": 0.85,
            }
        ]

    def test_generic_fertilizer_evidence_for_wheat_requires_human_review(self) -> None:
        """Generic fertilizer evidence for wheat must reduce confidence and trigger review."""
        quality = score_response(
            evidence=self.generic_fertilizer_evidence,
            language="English",
            intent="fertilizer",
            crop="wheat",
        )

        self.assertTrue(quality["review_required"])
        self.assertEqual(quality["level"], "low")
        self.assertLess(quality["score"], quality["review_threshold"])
        self.assertFalse(quality["factors"]["crop_match"])

    def test_matching_tomato_evidence_with_valid_source_does_not_require_review(self) -> None:
        """Relevant crop-matched evidence with valid source maintains high confidence."""
        quality = score_response(
            evidence=self.matching_tomato_evidence,
            language="English",
            intent="crop_health",
            crop="tomato",
        )

        self.assertFalse(quality["review_required"])
        self.assertEqual(quality["level"], "high")
        self.assertGreaterEqual(quality["score"], 0.80)
        self.assertTrue(quality["factors"]["crop_match"])

    def test_backward_compatible_when_crop_not_supplied(self) -> None:
        """Omitting the crop argument preserves original scoring and metadata behavior."""
        quality = score_response(
            evidence=self.generic_fertilizer_evidence,
            language="English",
            intent="fertilizer",
        )

        self.assertEqual(quality["score"], 0.829)
        self.assertEqual(quality["level"], "high")
        self.assertFalse(quality["review_required"])
        self.assertTrue(quality["factors"]["crop_match"])

    def test_backward_compatible_when_crop_is_none(self) -> None:
        """Explicitly passing crop=None preserves original scoring without penalties."""
        quality = score_response(
            evidence=self.generic_fertilizer_evidence,
            language="English",
            intent="fertilizer",
            crop=None,
        )

        self.assertEqual(quality["score"], 0.829)
        self.assertEqual(quality["level"], "high")
        self.assertFalse(quality["review_required"])
        self.assertTrue(quality["factors"]["crop_match"])

    def test_live_specialist_success_preserves_high_confidence_with_remembered_crop(self) -> None:
        """Live weather/data success is not penalized by a remembered crop entity."""
        quality = score_response(
            evidence=[],
            language="English",
            intent="weather",
            live_status="success",
            crop="wheat",
        )

        self.assertFalse(quality["review_required"])
        self.assertEqual(quality["level"], "high")
        self.assertGreaterEqual(quality["score"], 0.80)
        self.assertTrue(quality["factors"]["crop_match"])

    def test_mismatched_crop_evidence_requires_human_review(self) -> None:
        """Evidence for a different crop (e.g. tomato) when wheat was requested triggers review."""
        quality = score_response(
            evidence=self.matching_tomato_evidence,
            language="English",
            intent="crop_health",
            crop="wheat",
        )

        self.assertTrue(quality["review_required"])
        self.assertEqual(quality["level"], "low")
        self.assertLess(quality["score"], quality["review_threshold"])
        self.assertFalse(quality["factors"]["crop_match"])


if __name__ == "__main__":
    unittest.main()

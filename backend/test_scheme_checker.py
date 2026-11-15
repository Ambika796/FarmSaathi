"""Unit tests for the rule-based Government Scheme Pre-Checker (PM-KISAN and PMFBY)."""

import unittest

from scheme_checker import (
    PORTAL_PMFBY,
    PORTAL_PM_KISAN,
    SCHEME_PMFBY,
    SCHEME_PM_KISAN,
    STATUS_NEED_MORE_INFO,
    STATUS_POTENTIALLY_ELIGIBLE,
    STATUS_POTENTIALLY_INELIGIBLE,
    STATUS_UNABLE_TO_DETERMINE,
    check_pmfby_eligibility,
    check_pm_kisan_eligibility,
    detect_scheme_name,
    extract_scheme_answers_from_text,
    format_scheme_response,
)


class SchemeDetectionTests(unittest.TestCase):
    def test_detect_scheme_keywords(self) -> None:
        self.assertEqual(detect_scheme_name("Am I eligible for PM-KISAN?"), SCHEME_PM_KISAN)
        self.assertEqual(detect_scheme_name("मला पीएम किसान योजनेची माहिती हवी आहे"), SCHEME_PM_KISAN)
        self.assertEqual(detect_scheme_name("PMFBY crop insurance eligibility"), SCHEME_PMFBY)
        self.assertEqual(detect_scheme_name("फसल बीमा योजना के नियम"), SCHEME_PMFBY)
        self.assertEqual(detect_scheme_name("ಬೆಳೆ ವಿಮೆ ಅರ್ಹತೆ ಏನು?"), SCHEME_PMFBY)
        self.assertIsNone(detect_scheme_name("How to water wheat?"))


class PMKisanEligibilityTests(unittest.TestCase):
    def test_positive_case_eligible_landowning_farmer(self) -> None:
        """Landowning farmer with no exclusion criteria is potentially eligible."""
        answers = {
            "owns_cultivable_land": True,
            "is_institutional_landholder": False,
            "is_constitutional_or_govt": False,
            "is_income_tax_payer": False,
            "has_pension_ge_10k": False,
            "is_registered_professional": False,
        }
        res = check_pm_kisan_eligibility(answers, language="English")
        self.assertEqual(res.status, STATUS_POTENTIALLY_ELIGIBLE)
        self.assertIn("meet the preliminary criteria", res.reason)
        self.assertEqual(res.official_portal, PORTAL_PM_KISAN)
        self.assertIn("Never share Aadhaar", res.disclaimer)

    def test_negative_case_landless_tenant_farmer(self) -> None:
        """Tenant farmers and agricultural laborers without land ownership are excluded."""
        answers = {"owns_cultivable_land": False}
        res = check_pm_kisan_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("landholding farmer families", res.reason)

    def test_negative_case_government_employee(self) -> None:
        """Serving or retired government employees (excluding Class IV/MTS) are excluded."""
        answers = {
            "owns_cultivable_land": True,
            "is_constitutional_or_govt": True,
        }
        res = check_pm_kisan_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("government officers and employees", res.reason)

    def test_negative_case_income_tax_payer(self) -> None:
        """Income tax payers in last assessment year are excluded."""
        answers = {
            "owns_cultivable_land": True,
            "is_income_tax_payer": True,
        }
        res = check_pm_kisan_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("Income Tax", res.reason)

    def test_negative_case_high_pension(self) -> None:
        """Pensioners with monthly pension >= 10,000 are excluded."""
        answers = {
            "owns_cultivable_land": True,
            "has_pension_ge_10k": True,
        }
        res = check_pm_kisan_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("10,000", res.reason)

    def test_negative_case_institutional_and_professional(self) -> None:
        """Institutional landholders and registered professionals (doctors, lawyers, etc.) are excluded."""
        res1 = check_pm_kisan_eligibility({"is_institutional_landholder": True})
        self.assertEqual(res1.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("Institutional landholders", res1.reason)

        res2 = check_pm_kisan_eligibility({"is_registered_professional": True})
        self.assertEqual(res2.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("Professionals", res2.reason)

    def test_incomplete_case_returns_only_needed_questions(self) -> None:
        """When user provides no details, only the minimal necessary questions are asked."""
        res = check_pm_kisan_eligibility({})
        self.assertEqual(res.status, STATUS_NEED_MORE_INFO)
        self.assertTrue(len(res.next_questions) <= 2)
        # Verify it NEVER asks for Aadhaar or bank details
        for q in res.next_questions:
            self.assertNotIn("aadhaar", q.lower())
            self.assertNotIn("bank", q.lower())
            self.assertNotIn("account number", q.lower())

    def test_uncertain_disputed_land_title(self) -> None:
        """When ownership or land title is in dispute, status is unable_to_determine."""
        answers = {
            "owns_cultivable_land": True,
            "title_disputed": True,
        }
        res = check_pm_kisan_eligibility(answers)
        self.assertEqual(res.status, STATUS_UNABLE_TO_DETERMINE)
        self.assertIn("disputed or uncertain", res.reason)


class PMFBYEligibilityTests(unittest.TestCase):
    def test_positive_case_notified_crop_and_deadline_active(self) -> None:
        """Notified crop in notified district with insurable interest applied before deadline is eligible."""
        answers = {
            "crop": "cotton",
            "district": "Solapur",
            "has_insurable_interest": True,
            "enrolled_before_deadline": True,
        }
        res = check_pmfby_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_ELIGIBLE)
        self.assertIn("Cotton", res.reason)
        self.assertEqual(res.official_portal, PORTAL_PMFBY)

    def test_negative_case_no_insurable_interest(self) -> None:
        """Farmer with no insurable interest is excluded."""
        answers = {
            "crop": "cotton",
            "district": "Solapur",
            "has_insurable_interest": False,
            "enrolled_before_deadline": True,
        }
        res = check_pmfby_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("insurable interest", res.reason)

    def test_negative_case_deadline_passed(self) -> None:
        """Applying after enrollment deadline renders application ineligible for the season."""
        answers = {
            "crop": "wheat",
            "district": "Pune",
            "has_insurable_interest": True,
            "enrolled_before_deadline": False,
        }
        res = check_pmfby_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("cut-off", res.reason)

    def test_negative_case_non_notified_crop(self) -> None:
        """Non-notified crop in the district cannot receive coverage under PMFBY."""
        answers = {
            "crop": "exotic_berry",
            "district": "Solapur",
            "is_notified_crop_area": False,
        }
        res = check_pmfby_eligibility(answers)
        self.assertEqual(res.status, STATUS_POTENTIALLY_INELIGIBLE)
        self.assertIn("not notified", res.reason)

    def test_incomplete_case_asks_crop_and_timing_only(self) -> None:
        """When query lacks crop or district, asks targeted questions."""
        res = check_pmfby_eligibility({})
        self.assertEqual(res.status, STATUS_NEED_MORE_INFO)
        self.assertTrue(len(res.next_questions) <= 3)

    def test_uncertain_notification_status(self) -> None:
        """When notification status is ambiguous, returns unable_to_determine."""
        answers = {
            "crop": "cotton",
            "district": "Remote_Area",
            "uncertain_notification": True,
        }
        res = check_pmfby_eligibility(answers)
        self.assertEqual(res.status, STATUS_UNABLE_TO_DETERMINE)
        self.assertIn("Unable to determine", res.reason)


class FormattingAndExtractionTests(unittest.TestCase):
    def test_extract_facts_from_query(self) -> None:
        facts = extract_scheme_answers_from_text(
            "I own 3 acres of land, not a govt employee and don't pay tax",
            SCHEME_PM_KISAN,
        )
        self.assertTrue(facts.get("owns_cultivable_land"))
        self.assertFalse(facts.get("is_constitutional_or_govt"))
        self.assertFalse(facts.get("is_income_tax_payer"))

    def test_multilingual_formatting_hindi_and_marathi(self) -> None:
        res = check_pm_kisan_eligibility({"owns_cultivable_land": False}, language="Marathi")
        msg = format_scheme_response(res, language="Marathi")
        self.assertIn("पीएम-किसान नियमांनुसार", msg)
        self.assertIn("https://pmkisan.gov.in/", msg)
        self.assertIn("महत्त्वाचे", msg)

        res_hi = check_pm_kisan_eligibility({"owns_cultivable_land": False}, language="Hindi")
        msg_hi = format_scheme_response(res_hi, language="Hindi")
        self.assertIn("पीएम-किसान नियमों के अनुसार", msg_hi)
        self.assertIn("महत्वपूर्ण", msg_hi)


if __name__ == "__main__":
    unittest.main()

"""Rule-based preliminary eligibility pre-checker for major Indian agricultural schemes.

Covers:
- PM-KISAN (Pradhan Mantri Kisan Samman Nidhi) under current operational guidelines.
- PMFBY (Pradhan Mantri Fasal Bima Yojana) under operational guidelines.

Features:
- Pure rule-based evaluation of criteria and exclusions.
- Asks only minimal necessary questions when information is incomplete.
- Clear status determination: potentially_eligible, potentially_ineligible, unable_to_determine.
- References official rules, provides links to official portals, and includes mandatory non-guarantee disclaimers.
- Zero collection of Aadhaar, bank accounts, or sensitive private data.
- Multilingual explanations for English, Hindi, Marathi, and Kannada.
"""

from dataclasses import dataclass
import re
from typing import Any

# Scheme Constants
SCHEME_PM_KISAN = "PM-KISAN"
SCHEME_PMFBY = "PMFBY"

STATUS_POTENTIALLY_ELIGIBLE = "potentially_eligible"
STATUS_POTENTIALLY_INELIGIBLE = "potentially_ineligible"
STATUS_UNABLE_TO_DETERMINE = "unable_to_determine"
STATUS_NEED_MORE_INFO = "need_more_info"

PORTAL_PM_KISAN = "https://pmkisan.gov.in/"
PORTAL_PMFBY = "https://pmfby.gov.in/"

_DISCLAIMERS = {
    "English": (
        "Important: This is a preliminary rule-based check only. Final eligibility "
        "and benefit disbursement is determined exclusively by the appropriate government "
        "department or portal. Never share Aadhaar, OTP, or banking credentials."
    ),
    "Hindi": (
        "महत्वपूर्ण: यह केवल एक प्रारंभिक नियम-आधारित जांच है। अंतिम पात्रता और लाभ "
        "का निर्धारण केवल संबंधित सरकारी विभाग या पोर्टल द्वारा किया जाता है। आधार, ओटीपी "
        "या बैंक विवरण कभी साझा न करें।"
    ),
    "Marathi": (
        "महत्त्वाचे: ही केवळ प्राथमिक नियमाधारित तपासणी आहे. अंतिम पात्रता आणि लाभ "
        "केवळ संबंधित शासकीय विभाग किंवा पोर्टलद्वारे निश्चित केले जातात. आधार, ओटीपी किंवा "
        "बँक तपशील कधीही सामायिक करू नका."
    ),
    "Kannada": (
        "ಪ್ರಮುಖ ಸೂಚನೆ: ಇದು ಪ್ರಾಥಮಿಕ ನಿಯಮ-ಆಧಾರಿತ ಪರಿಶೀಲನೆ ಮಾತ್ರ. ಅಂತಿಮ ಅರ್ಹತೆ ಮತ್ತು "
        "ಪ್ರಯೋಜನಗಳನ್ನು ಸಂಬಂಧಪಟ್ಟ ಸರ್ಕಾರಿ ಇಲಾಖೆ ಮಾತ್ರ ನಿರ್ಧರಿಸುತ್ತದೆ. ಆಧಾರ್, ಒಟಿಪಿ ಅಥವಾ "
        "ಬ್ಯಾಂಕ್ ವಿವರಗಳನ್ನು ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ."
    ),
}

_NOTIFIED_CROPS_REFERENCE = {
    "cotton", "wheat", "paddy", "rice", "maize", "soyabean", "soybean",
    "groundnut", "sugarcane", "onion", "tomato", "gram", "chickpea", "mustard",
    "bajara", "bajra", "jowar", "tur", "arhar", "moong", "urad",
}


@dataclass(frozen=True)
class SchemeCheckResult:
    scheme: str
    status: str
    reason: str
    official_portal: str
    missing_fields: tuple[str, ...] = ()
    next_questions: tuple[str, ...] = ()
    disclaimer: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheme": self.scheme,
            "status": self.status,
            "reason": self.reason,
            "official_portal": self.official_portal,
            "missing_fields": list(self.missing_fields),
            "next_questions": list(self.next_questions),
            "disclaimer": self.disclaimer,
        }


def detect_scheme_name(text: str) -> str | None:
    """Detect whether query refers to PM-KISAN, PMFBY, or general schemes."""
    if not isinstance(text, str):
        return None
    lower = text.casefold()
    if any(k in lower for k in [
        "pm kisan", "pm-kisan", "pmkisan", "kisan samman", "सम्मान निधि",
        "सन्मान निधी", "ಕಿಸಾನ್ ಸಮ್ಮಾನ್", "6000", "६०००", "पीएम किसान", "पीएम-किसान",
        "ಕಿಸಾನ್"
    ]):
        return SCHEME_PM_KISAN
    if any(k in lower for k in [
        "pmfby", "fasal bima", "crop insurance", "पीक विमा", "फसल बीमा",
        "ಬೆಳೆ ವಿಮೆ", "bima yojana", "insurance"
    ]):
        return SCHEME_PMFBY
    return None


def check_pm_kisan_eligibility(
    answers: dict[str, Any],
    language: str = "English",
) -> SchemeCheckResult:
    """Evaluate PM-KISAN preliminary eligibility based on official guidelines."""
    lang = language if language in _DISCLAIMERS else "English"
    disclaimer = _DISCLAIMERS[lang]

    owns_land = answers.get("owns_cultivable_land")
    is_institutional = answers.get("is_institutional_landholder")
    is_govt = answers.get("is_constitutional_or_govt")
    is_taxpayer = answers.get("is_income_tax_payer")
    has_high_pension = answers.get("has_pension_ge_10k")
    is_professional = answers.get("is_registered_professional")

    # 1. Check exclusions (Ineligibility conditions)
    if is_institutional is True:
        reasons = {
            "English": "Institutional landholders are excluded from PM-KISAN benefits under official guidelines.",
            "Hindi": "आधिकारिक दिशानिर्देशों के अनुसार संस्थागत भूमिधारक पीएम-किसान लाभ से बाहर हैं।",
            "Marathi": "अधिकृत मार्गदर्शक तत्त्वांनुसार संस्थात्मक जमीनधारक पीएम-किसान लाभातून वगळण्यात आले आहेत.",
            "Kannada": "ಅಧಿಕೃತ ಮಾರ್ಗಸೂಚಿಗಳ ಅಡಿಯಲ್ಲಿ ಸಾಂಸ್ಥಿಕ ಭೂಮಾಲೀಕರು ಪಿಎಂ-ಕಿಸಾನ್ ಯೋಜನೆಯಿಂದ ಹೊರಗುಳಿದಿದ್ದಾರೆ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    if is_govt is True:
        reasons = {
            "English": "Serving/retired government officers and employees (excluding Multi-Tasking Staff / Group D) and constitutional post holders are excluded.",
            "Hindi": "संवैधानिक पदधारक और सेवारत या सेवानिवृत्त सरकारी कर्मचारी (मल्टी-टास्किंग स्टाफ/ग्रुप डी को छोड़कर) योजना से बाहर हैं।",
            "Marathi": "घटनात्मक पदधारक आणि सेवेतील किंवा निवृत्त सरकारी कर्मचारी (गट ड/एमटीएस वगळून) योजनेतून वगळण्यात आले आहेत.",
            "Kannada": "ಸಾಂವಿಧಾನಿಕ ಹುದ್ದೆ ಹೊಂದಿರುವವರು ಮತ್ತು ಸರ್ಕಾರಿ ನೌಕರರು (ಗ್ರೂಪ್ ಡಿ/ಎಂಟಿಎಸ್ ಹೊರತುಪಡಿಸಿ) ಯೋಜನೆಯಿಂದ ಹೊರಗುಳಿದಿದ್ದಾರೆ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    if is_taxpayer is True:
        reasons = {
            "English": "Persons who paid Income Tax in the previous assessment year are excluded from PM-KISAN.",
            "Hindi": "पिछले मूल्यांकन वर्ष में आयकर का भुगतान करने वाले व्यक्ति पीएम-किसान से बाहर हैं।",
            "Marathi": "मागील कर आकारणी वर्षात आयकर भरलेल्या व्यक्तींना पीएम-किसान योजनेतून वगळण्यात आले आहे.",
            "Kannada": "ಹಿಂದಿನ ಮೌಲ್ಯಮಾಪನ ವರ್ಷದಲ್ಲಿ ಆದಾಯ ತೆರಿಗೆ ಪಾವತಿಸಿದ ವ್ಯಕ್ತಿಗಳು ಪಿಎಂ-ಕಿಸಾನ್‌ನಿಂದ ಹೊರಗುಳಿದಿದ್ದಾರೆ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    if has_high_pension is True:
        reasons = {
            "English": "Retired pensioners with a monthly pension of ₹10,000 or more (excluding Group D / MTS) are excluded.",
            "Hindi": "₹10,000 या अधिक मासिक पेंशन पाने वाले सेवानिवृत्त पेंशनभोगी (ग्रुप डी/एमटीएस को छोड़कर) बाहर हैं।",
            "Marathi": "दरमहा ₹१०,००० किंवा त्याहून अधिक पेन्शन घेणारे सेवानिवृत्त पेन्शनधारक (गट ड वगळून) वगळण्यात आले आहेत.",
            "Kannada": "ತಿಂಗಳಿಗೆ ₹10,000 ಅಥವಾ ಹೆಚ್ಚಿನ ಪಿಂಚಣಿ ಪಡೆಯುವ ನಿವೃತ್ತ ಪಿಂಚಣಿದಾರರು (ಗ್ರೂಪ್ ಡಿ ಹೊರತುಪಡಿಸಿ) ಹೊರಗುಳಿದಿದ್ದಾರೆ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    if is_professional is True:
        reasons = {
            "English": "Professionals (Doctors, Engineers, Lawyers, Chartered Accountants, Architects) registered with professional councils are excluded.",
            "Hindi": "पेशेवर निकायों में पंजीकृत डॉक्टर, इंजीनियर, वकील, सीए और वास्तुकार योजना से बाहर हैं।",
            "Marathi": "नोंदणीकृत डॉक्टर, अभियंते, वकील, सीए आणि वास्तुविशारद या योजनेतून वगळण्यात आले आहेत.",
            "Kannada": "ವೃತ್ತಿಪರ ಸಂಸ್ಥೆಗಳಲ್ಲಿ ನೋಂದಾಯಿತ ವೈದ್ಯರು, ಇಂಜಿನಿಯರ್‌ಗಳು, ವಕೀಲರು ಮತ್ತು ಸಿಎಗಳು ಹೊರಗುಳಿದಿದ್ದಾರೆ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    if owns_land is False:
        reasons = {
            "English": "Under PM-KISAN rules, only landholding farmer families with cultivable land in their names are eligible. Tenant farmers and landless laborers are not covered.",
            "Hindi": "पीएम-किसान नियमों के अनुसार, केवल अपने नाम पर कृषि योग्य भूमि रखने वाले किसान परिवार ही पात्र हैं। भूमिहीन या बटाईदार किसान शामिल नहीं हैं।",
            "Marathi": "पीएम-किसान नियमांनुसार, केवळ स्वतःच्या नावावर लागवडीयोग्य शेतजमीन असलेले शेतकरी कुटुंबच पात्र आहेत. भूमिहीन किंवा कुळ शेतकरी यात समाविष्ट नाहीत.",
            "Kannada": "ಪಿಎಂ-ಕಿಸಾನ್ ನಿಯಮಗಳ ಪ್ರಕಾರ, ತಮ್ಮ ಹೆಸರಿನಲ್ಲಿ ಸಾಗುವಳಿ ಭೂಮಿ ಹೊಂದಿರುವ ರೈತ ಕುಟುಂಬಗಳು ಮಾತ್ರ ಅರ್ಹರಾಗಿದ್ದಾರೆ. ಭೂಹೀನ ಕೃಷಿ ಕಾರ್ಮಿಕರು ಒಳಗೊಂಡಿಲ್ಲ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    # 2. Check Positive Eligibility
    exclusions_answered_false = [
        is_institutional is False,
        is_govt is False,
        is_taxpayer is False,
        has_high_pension is False,
        is_professional is False,
    ]
    if owns_land is True and any(exclusions_answered_false) and not any([
        is_institutional, is_govt, is_taxpayer, has_high_pension, is_professional
    ]):
        reasons = {
            "English": "You meet the preliminary criteria: landholding farmer family with cultivable land and no exclusion criteria (government post, income tax, or high pension) reported.",
            "Hindi": "आप प्रारंभिक शर्तों को पूरा करते हैं: कृषि योग्य भूमि धारक किसान परिवार और कोई बहिष्करण मानदंड (सरकारी नौकरी, आयकर या उच्च पेंशन) नहीं है।",
            "Marathi": "तुम्ही प्राथमिक निकष पूर्ण करत आहात: स्वतःच्या नावावर शेतजमीन असून कोणतेही वगळण्याचे निकष (सरकारी नोकरी, आयकर किंवा उच्च पेन्शन) नाहीत.",
            "Kannada": "ನೀವು ಪ್ರಾಥಮಿಕ ಮಾನದಂಡಗಳನ್ನು ಪೂರೈಸುತ್ತೀರಿ: ಸಾಗುವಳಿ ಭೂಮಿ ಹೊಂದಿರುವ ರೈತ ಕುಟುಂಬ ಮತ್ತು ಯಾವುದೇ ಹೊರಗಿಡುವಿಕೆ ನಿಯಮಗಳು ಅನ್ವಯಿಸುವುದಿಲ್ಲ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_POTENTIALLY_ELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    # 3. Uncertain / Conflicting cases
    if answers.get("title_disputed") is True or answers.get("uncertain_ownership") is True:
        reasons = {
            "English": "Land title ownership is disputed or uncertain. Cultivable land records must be clearly registered in the farmer's name.",
            "Hindi": "भूमि स्वामित्व विवादित या अनिश्चित है। कृषि भूमि राजस्व रिकॉर्ड में किसान के नाम पर स्पष्ट रूप से दर्ज होनी चाहिए।",
            "Marathi": "जमिनीची मालकी वादग्रस्त किंवा अनिश्चित आहे. शेतजमीन महसूल नोंदींमध्ये शेतकऱ्याच्या नावावर स्पष्ट असणे आवश्यक आहे.",
            "Kannada": "ಭೂಮಿಯ ಮಾಲೀಕತ್ವ ಅನಿಶ್ಚಿತವಾಗಿದೆ. ಕೃಷಿ ಭೂಮಿಯು ಕಂದಾಯ ದಾಖಲೆಗಳಲ್ಲಿ ರೈತರ ಹೆಸರಿನಲ್ಲಿ ಸ್ಪಷ್ಟವಾಗಿರಬೇಕು.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PM_KISAN,
            status=STATUS_UNABLE_TO_DETERMINE,
            reason=reasons[lang],
            official_portal=PORTAL_PM_KISAN,
            disclaimer=disclaimer,
        )

    # 4. Incomplete information — ask only the missing questions needed
    missing = []
    questions = []
    if owns_land is None:
        missing.append("owns_cultivable_land")
        q1 = {
            "English": "Do you or your family own cultivable agricultural land in your name?",
            "Hindi": "क्या आपके या आपके परिवार के नाम पर कृषि योग्य भूमि है?",
            "Marathi": "तुमच्या किंवा तुमच्या कुटुंबाच्या नावावर लागवडीयोग्य शेतजमीन आहे का?",
            "Kannada": "ನಿಮ್ಮ ಅಥವಾ ನಿಮ್ಮ ಕುಟುಂಬದ ಹೆಸರಿನಲ್ಲಿ ಸಾಗುವಳಿ ಕೃಷಿ ಭೂಮಿ ಇದೆಯೇ?",
        }
        questions.append(q1[lang])

    missing.append("exclusion_criteria")
    q2 = {
        "English": "Does any family member hold a government post, pay income tax, or receive a monthly pension of ₹10,000 or more?",
        "Hindi": "क्या परिवार का कोई सदस्य सरकारी पद पर है, आयकर देता है, या ₹10,000 से अधिक मासिक पेंशन पाता है?",
        "Marathi": "कुटुंबातील कोणीही सरकारी पदावर आहे का, आयकर भरतो का, किंवा दरमहा ₹१०,००० किंवा अधिक पेन्शन घेतो का?",
        "Kannada": "ಕುಟುಂಬದ ಯಾರಾದರೂ ಸರ್ಕಾರಿ ಹುದ್ದೆಯಲ್ಲಿದ್ದಾರೆಯೇ, ಆದಾಯ ತೆರಿಗೆ ಪಾವತಿಸುತ್ತಾರೆಯೇ, ಅಥವಾ ₹10,000ಕ್ಕಿಂತ ಹೆಚ್ಚು ಪಿಂಚಣಿ ಪಡೆಯುತ್ತಿದ್ದಾರೆಯೇ?",
    }
    questions.append(q2[lang])

    reasons = {
        "English": "Additional preliminary information is needed to evaluate PM-KISAN eligibility.",
        "Hindi": "पीएम-किसान पात्रता का मूल्यांकन करने के लिए अतिरिक्त जानकारी की आवश्यकता है।",
        "Marathi": "पीएम-किसान पात्रतेचे मूल्यांकन करण्यासाठी अतिरिक्त माहिती आवश्यक आहे.",
        "Kannada": "ಪಿಎಂ-ಕಿಸಾನ್ ಅರ್ಹತೆಯನ್ನು ನಿರ್ಣಯಿಸಲು ಹೆಚ್ಚುವರಿ ಮಾಹಿತಿ ಅಗತ್ಯವಿದೆ.",
    }
    return SchemeCheckResult(
        scheme=SCHEME_PM_KISAN,
        status=STATUS_NEED_MORE_INFO,
        reason=reasons[lang],
        official_portal=PORTAL_PM_KISAN,
        missing_fields=tuple(missing),
        next_questions=tuple(questions),
        disclaimer=disclaimer,
    )


def check_pmfby_eligibility(
    answers: dict[str, Any],
    language: str = "English",
) -> SchemeCheckResult:
    """Evaluate PMFBY preliminary eligibility based on operational guidelines."""
    lang = language if language in _DISCLAIMERS else "English"
    disclaimer = _DISCLAIMERS[lang]

    crop = str(answers.get("crop") or "").strip().casefold()
    district = str(answers.get("district") or answers.get("market") or "").strip()
    has_insurable_interest = answers.get("has_insurable_interest")
    enrolled_before_deadline = answers.get("enrolled_before_deadline")
    is_notified_crop_area = answers.get("is_notified_crop_area")

    # 1. Negative rules
    if has_insurable_interest is False:
        reasons = {
            "English": "Under PMFBY guidelines, a farmer must have insurable interest in the cultivated crop (as landowning farmer, tenant, or recognized sharecropper).",
            "Hindi": "पीएमएफबीवाई दिशानिर्देशों के तहत, किसान का फसल में बीमा योग्य हित (मालिक, किरायेदार या बटाईदार के रूप में) होना आवश्यक है।",
            "Marathi": "पीएमएफबीवाय मार्गदर्शक तत्त्वांनुसार, शेतकऱ्याचा पिकात विमायोग्य हितसंबंध (मालक, कुळ किंवा बटाईदार म्हणून) असणे आवश्यक आहे.",
            "Kannada": "ಪಿಎಂಎಫ್‌ಬಿವೈ ಮಾರ್ಗಸೂಚಿಗಳ ಅಡಿಯಲ್ಲಿ, ರೈತರು ಬೆಳೆಸಿದ ಬೆಳೆಯಲ್ಲಿ ವಿಮಾ ಹಿತಾಸಕ್ತಿಯನ್ನು (ಮಾಲೀಕ ಅಥವಾ ಗೇಣಿದಾರರಾಗಿ) ಹೊಂದಿರಬೇಕು.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PMFBY,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PMFBY,
            disclaimer=disclaimer,
        )

    if enrolled_before_deadline is False:
        reasons = {
            "English": "Under PMFBY guidelines, enrollment cut-off deadlines (e.g. July 31 for Kharif, December 31 for Rabi, or state-notified dates) are strict. Applications cannot be accepted after the cut-off date.",
            "Hindi": "पीएमएफबीवाई के तहत नामांकन की अंतिम तिथि (जैसे खरीफ के लिए 31 जुलाई, रबी के लिए 31 दिसंबर) अनिवार्य है। समय सीमा समाप्त होने के बाद आवेदन स्वीकार नहीं किए जा सकते।",
            "Marathi": "पीएमएफबीवाय अंतर्गत नोंदणीची अंतिम मुदत (उदा. खरीपसाठी ३१ जुलै, रब्बीसाठी ३१ डिसेंबर) सक्तीची आहे. मुदत संपल्यानंतर अर्ज स्वीकारले जात नाहीत.",
            "Kannada": "ಪಿಎಂಎಫ್‌ಬಿವೈ ಅಡಿಯಲ್ಲಿ ನೋಂದಣಿ ಗಡುವು (ಉದಾ. ಮುಂಗಾರಿಗೆ ಜುಲೈ 31, ಹಿಂಗಾರಿಗೆ ಡಿಸೆಂಬರ್ 31) ಕಡ್ಡಾಯವಾಗಿದೆ. ಗಡುವಿನ ನಂತರ ಅರ್ಜಿಗಳನ್ನು ಸ್ವೀಕರಿಸಲಾಗುವುದಿಲ್ಲ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PMFBY,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PMFBY,
            disclaimer=disclaimer,
        )

    if is_notified_crop_area is False:
        reasons = {
            "English": "The crop is not notified for insurance in your district/taluka for this season. PMFBY only covers state-notified crops in notified defined areas.",
            "Hindi": "यह फसल आपके जिले में इस मौसम के लिए अधिसूचित नहीं है। पीएमएफबीवाई केवल अधिसूचित क्षेत्रों में अधिसूचित फसलों को कवर करता है।",
            "Marathi": "हे पीक या हंगामात तुमच्या जिल्ह्यात अधिसूचित नाही. पीएमएफबीवाय केवळ अधिसूचित क्षेत्रातील अधिसूचित पिकांना संरक्षण देते.",
            "Kannada": "ಈ ಋತುವಿನಲ್ಲಿ ನಿಮ್ಮ ಜಿಲ್ಲೆಯಲ್ಲಿ ಈ ಬೆಳೆ ಅಧಿಸೂಚಿತವಾಗಿಲ್ಲ. ಪಿಎಂಎಫ್‌ಬಿವೈ ಕೇವಲ ಅಧಿಸೂಚಿತ ಪ್ರದೇಶಗಳಲ್ಲಿ ಅಧಿಸೂಚಿತ ಬೆಳೆಗಳನ್ನು ಮಾತ್ರ ಒಳಗೊಳ್ಳುತ್ತದೆ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PMFBY,
            status=STATUS_POTENTIALLY_INELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PMFBY,
            disclaimer=disclaimer,
        )

    # 2. Positive rule
    is_notified_candidate = (
        is_notified_crop_area is True
        or (crop in _NOTIFIED_CROPS_REFERENCE and bool(district))
    )
    if (
        is_notified_candidate
        and has_insurable_interest is True
        and enrolled_before_deadline is True
    ):
        reasons = {
            "English": f"You meet preliminary criteria for PMFBY: cultivating an eligible crop ({crop.title()}) in a defined agricultural district with insurable interest, applying before the seasonal cut-off deadline.",
            "Hindi": f"आप पीएमएफबीवाई की प्रारंभिक शर्तें पूरी करते हैं: अधिसूचित फसल ({crop.title()}) की खेती, बीमा योग्य हित और समय सीमा से पहले आवेदन।",
            "Marathi": f"तुम्ही पीएमएफबीवायचे प्राथमिक निकष पूर्ण करत आहात: अधिसूचित पीक ({crop.title()}), विमायोग्य हितसंबंध आणि अंतिम मुदतीपूर्वी अर्ज.",
            "Kannada": f"ನೀವು ಪಿಎಂಎಫ್‌ಬಿವೈ ಪ್ರಾಥಮಿಕ ಮಾನದಂಡಗಳನ್ನು ಪೂರೈಸುತ್ತೀರಿ: ಅಧಿಸೂಚಿತ ಬೆಳೆ ({crop.title()}), ವಿಮಾ ಹಿತಾಸಕ್ತಿ ಮತ್ತು ಅಂತಿಮ ದಿನಾಂಕದ ಮೊದಲು ಅರ್ಜಿ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PMFBY,
            status=STATUS_POTENTIALLY_ELIGIBLE,
            reason=reasons[lang],
            official_portal=PORTAL_PMFBY,
            disclaimer=disclaimer,
        )

    # 3. Uncertain case
    if answers.get("uncertain_notification") is True:
        reasons = {
            "English": "Unable to determine notification status. Check whether your specific village/taluka and crop are officially notified on the PMFBY portal.",
            "Hindi": "अधिसूचना स्थिति निर्धारित करने में असमर्थ। पीएमएफबीवाई पोर्टल पर जांचें कि आपका गांव/तालुका और फसल अधिसूचित है या नहीं।",
            "Marathi": "अधिसूचना स्थिती निश्चित करणे शक्य नाही. पीएमएफबीवाय पोर्टलवर तुमचे गाव/तालुका आणि पीक अधिसूचित आहे का ते तपासा.",
            "Kannada": "ಅಧಿಸೂಚನೆ ಸ್ಥಿತಿಯನ್ನು ನಿರ್ಧರಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ. ನಿಮ್ಮ ಗ್ರಾಮ ಮತ್ತು ಬೆಳೆ ಅಧಿಸೂಚಿತವಾಗಿದೆಯೇ ಎಂದು ಪಿಎಂಎಫ್‌ಬಿವೈ ಪೋರ್ಟಲ್‌ನಲ್ಲಿ ಪರಿಶೀಲಿಸಿ.",
        }
        return SchemeCheckResult(
            scheme=SCHEME_PMFBY,
            status=STATUS_UNABLE_TO_DETERMINE,
            reason=reasons[lang],
            official_portal=PORTAL_PMFBY,
            disclaimer=disclaimer,
        )

    # 4. Incomplete information — ask only the missing questions
    missing = []
    questions = []
    if not crop or not district:
        missing.append("crop_and_district")
        q1 = {
            "English": "Which crop are you growing, and in which district and state?",
            "Hindi": "आप कौन सी फसल उगा रहे हैं, और किस जिले और राज्य में?",
            "Marathi": "तुम्ही कोणते पीक घेत आहात आणि कोणत्या जिल्ह्यात व राज्यात?",
            "Kannada": "ನೀವು ಯಾವ ಬೆಳೆಯನ್ನು ಬೆಳೆಯುತ್ತಿದ್ದೀರಿ ಮತ್ತು ಯಾವ ಜಿಲ್ಲೆ ಹಾಗೂ ರಾಜ್ಯದಲ್ಲಿ?",
        }
        questions.append(q1[lang])

    if has_insurable_interest is None:
        missing.append("insurable_interest")
        q2 = {
            "English": "Are you cultivating the land as an owner, tenant, or sharecropper?",
            "Hindi": "क्या आप मालिक, किरायेदार या बटाईदार के रूप में खेती कर रहे हैं?",
            "Marathi": "तुम्ही जमीन मालक, कुळ किंवा बटाईदार म्हणून शेती करत आहात का?",
            "Kannada": "ನೀವು ಜಮೀನಿನ ಮಾಲೀಕರಾಗಿ, ಗೇಣಿದಾರರಾಗಿ ಅಥವಾ ಪಾಲುದಾರರಾಗಿ ಕೃಷಿ ಮಾಡುತ್ತಿದ್ದೀರಾ?",
        }
        questions.append(q2[lang])

    if enrolled_before_deadline is None:
        missing.append("enrollment_deadline")
        q3 = {
            "English": "Are you applying before the seasonal cut-off date (e.g., July 31 for Kharif, December 31 for Rabi)?",
            "Hindi": "क्या आप मौसमी अंतिम तिथि (जैसे खरीफ के लिए 31 जुलाई, रबी के लिए 31 दिसंबर) से पहले आवेदन कर रहे हैं?",
            "Marathi": "तुम्ही हंगामाच्या अंतिम तारखेपूर्वी (उदा. खरीपसाठी ३१ जुलै, रब्बीसाठी ३१ डिसेंबर) अर्ज करत आहात का?",
            "Kannada": "ನೀವು ಋತುವಿನ ಕೊನೆಯ ದಿನಾಂಕದ ಮೊದಲು (ಉದಾ. ಮುಂಗಾರಿಗೆ ಜುಲೈ 31, ಹಿಂಗಾರಿಗೆ ಡಿಸೆಂಬರ್ 31) ಅರ್ಜಿ ಸಲ್ಲಿಸುತ್ತಿದ್ದೀರಾ?",
        }
        questions.append(q3[lang])

    reasons = {
        "English": "Additional crop, location, or enrollment timing details are required to evaluate PMFBY crop insurance eligibility.",
        "Hindi": "पीएमएफबीवाई फसल बीमा पात्रता जांचने के लिए फसल, स्थान या समय सीमा का विवरण आवश्यक है।",
        "Marathi": "पीएमएफबीवाय पीक विमा पात्रतेची तपासणी करण्यासाठी पीक, स्थान किंवा मुदतीचा तपशील आवश्यक आहे.",
        "Kannada": "ಪಿಎಂಎಫ್‌ಬಿವೈ ಬೆಳೆ ವಿಮೆ ಅರ್ಹತೆಯನ್ನು ಪರಿಶೀಲಿಸಲು ಬೆಳೆ, ಸ್ಥಳ ಅಥವಾ ಸಮಯದ ವಿವರಗಳು ಅಗತ್ಯವಿದೆ.",
    }
    return SchemeCheckResult(
        scheme=SCHEME_PMFBY,
        status=STATUS_NEED_MORE_INFO,
        reason=reasons[lang],
        official_portal=PORTAL_PMFBY,
        missing_fields=tuple(missing),
        next_questions=tuple(questions),
        disclaimer=disclaimer,
    )


def extract_scheme_answers_from_text(text: str, scheme: str) -> dict[str, Any]:
    """Extract preliminary facts from conversational user queries."""
    lower = text.casefold()
    answers: dict[str, Any] = {}

    if scheme == SCHEME_PM_KISAN:
        # Land ownership cues
        if any(w in lower for w in ["own land", "own the land", "have land", "my land", "acre", "हेक्टर", "एकड़", "जमीन आहे", "जमीन है", "ಭೂಮಿ ಇದೆ", "own cultivable"]):
            answers["owns_cultivable_land"] = True
        elif any(w in lower for w in ["no land", "landless", "tenant farmer", "don't own land", "जमीन नाही", "जमीन नहीं", "ಭೂಮಿ ಇಲ್ಲ"]):
            answers["owns_cultivable_land"] = False

        # Exclusions: govt job
        if any(neg in lower for neg in ["nobody", "no one", "no govt", "not a govt", "not govt", "no government", "सरकारी नाही", "सरकारी नहीं", "ಸರ್ಕಾರಿ ಅಲ್ಲ"]):
            if any(g in lower for g in ["govt", "government", "सरकारी", "ಸರ್ಕಾರಿ"]):
                answers["is_constitutional_or_govt"] = False
        elif any(w in lower for w in ["govt job", "government employee", "सरकारी नोकरी", "सरकारी कर्मचारी", "ಸರ್ಕಾರಿ ನೌಕರ"]):
            answers["is_constitutional_or_govt"] = True

        # Exclusions: tax
        if any(neg in lower for neg in ["nobody", "no one", "no tax", "don't pay", "not pay", "doesn't pay", "no income tax", "कर नहीं", "टॅक्स नाही", "ತೆರಿಗೆ ಇಲ್ಲ"]):
            if any(t in lower for t in ["tax", "आयकर", "टॅक्स", "ತೆರಿಗೆ"]):
                answers["is_income_tax_payer"] = False
        elif any(w in lower for w in ["pay tax", "pays tax", "income tax", "आयकर", "इन्कम टॅक्स", "ತೆರಿಗೆ"]):
            answers["is_income_tax_payer"] = True

        # Exclusions: pension >= 10k
        if any(w in lower for w in ["pension", "पेन्शन", "ಪಿಂಚಣಿ"]):
            if any(w in lower for w in ["20000", "25000", "15000", "10000", "above 10000"]):
                answers["has_pension_ge_10k"] = True
            elif any(w in lower for w in ["no pension", "not getting pension", "पेन्शन नाही"]):
                answers["has_pension_ge_10k"] = False

        # Exclusions: professional
        if any(w in lower for w in ["doctor", "engineer", "lawyer", "advocate", "chartered accountant", "वकील", "डॉक्टर"]):
            answers["is_registered_professional"] = True

        # Exclusions: institutional
        if any(w in lower for w in ["trust", "institution", "company land", "संस्था"]):
            answers["is_institutional_landholder"] = True

        # Uncertain cues
        if any(w in lower for w in ["dispute", "court case", "not clear", "वादग्रस्त", "विवाद", "ವಿವಾದ"]):
            answers["title_disputed"] = True

    elif scheme == SCHEME_PMFBY:
        # Crop detection
        for crop in _NOTIFIED_CROPS_REFERENCE:
            if crop in lower:
                answers["crop"] = crop
                break

        # District / State
        for loc in ["solapur", "pune", "nagpur", "nashik", "ahmednagar", "amravati", "aurangabad", "belagavi", "dharwad"]:
            if loc in lower:
                answers["district"] = loc.title()
                break

        # Insurable interest
        if any(w in lower for w in ["cultivating", "growing", "owner", "own land", "own the land", "tenant", "sharecropper", "शेती करतो", "शेतकरी", "ಬೆಳೆಯುತ್ತಿದ್ದೇನೆ"]):
            answers["has_insurable_interest"] = True
        elif any(w in lower for w in ["no interest", "not growing", "शेती करत नाही"]):
            answers["has_insurable_interest"] = False

        # Deadline
        if any(w in lower for w in [
            "before deadline", "before the deadline", "within deadline", "within time",
            "in time", "before cutoff", "before the cutoff", "वेळेत", "मुदतीपूर्वी",
            "समय सीमा से पहले", "ಗಡುವಿನ ಮೊದಲು"
        ]):
            answers["enrolled_before_deadline"] = True
        elif any(w in lower for w in [
            "deadline passed", "after cutoff", "after the cutoff", "after deadline",
            "after the deadline", "late", "missed deadline", "मुदत संपली", "तारीख निकल गई", "ಗಡುವು ಮುಗಿದಿದೆ"
        ]):
            answers["enrolled_before_deadline"] = False

        # Notification
        if any(w in lower for w in ["not notified", "not covered", "अधिसूचित नाही", "ಅಧಿಸೂಚಿತವಲ್ಲ"]):
            answers["is_notified_crop_area"] = False
        elif any(w in lower for w in ["notified", "covered", "अधिसूचित", "ಅಧಿಸೂಚಿತ"]):
            answers["is_notified_crop_area"] = True

    return answers


def format_scheme_response(result: SchemeCheckResult, language: str = "English") -> str:
    """Format SchemeCheckResult into a structured, readable message."""
    lang = language if language in _DISCLAIMERS else "English"

    status_labels = {
        STATUS_POTENTIALLY_ELIGIBLE: {
            "English": "Status: Potentially Eligible (Preliminary)",
            "Hindi": "स्थिति: संभावित रूप से पात्र (प्रारंभिक)",
            "Marathi": "स्थिती: संभाव्य पात्र (प्राथमिक)",
            "Kannada": "ಸ್ಥಿತಿ: ಸಂಭಾವ್ಯ ಅರ್ಹತೆ (ಪ್ರಾಥಮಿಕ)",
        },
        STATUS_POTENTIALLY_INELIGIBLE: {
            "English": "Status: Potentially Ineligible Based on Current Rules",
            "Hindi": "स्थिति: वर्तमान नियमों के अनुसार संभावित रूप से अपात्र",
            "Marathi": "स्थिती: सध्याच्या नियमांनुसार संभाव्य अपात्र",
            "Kannada": "ಸ್ಥಿತಿ: ಪ್ರಸ್ತುತ ನಿಯಮಗಳ ಆಧಾರದ ಮೇಲೆ ಸಂಭಾವ್ಯ ಅನರ್ಹತೆ",
        },
        STATUS_UNABLE_TO_DETERMINE: {
            "English": "Status: Unable to Determine Preliminary Eligibility",
            "Hindi": "स्थिति: प्रारंभिक पात्रता निर्धारित करने में असमर्थ",
            "Marathi": "स्थिती: प्राथमिक पात्रता निश्चित करणे शक्य नाही",
            "Kannada": "ಸ್ಥಿತಿ: ಪ್ರಾಥಮಿಕ ಅರ್ಹತೆಯನ್ನು ನಿರ್ಧರಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ",
        },
        STATUS_NEED_MORE_INFO: {
            "English": f"Preliminary Check for {result.scheme}: Missing Information",
            "Hindi": f"{result.scheme} के लिए प्रारंभिक जांच: अतिरिक्त जानकारी आवश्यक",
            "Marathi": f"{result.scheme} साठी प्राथमिक तपासणी: अधिक माहिती आवश्यक",
            "Kannada": f"{result.scheme} ಗಾಗಿ ಪ್ರಾಥಮಿಕ ಪರಿಶೀಲನೆ: ಹೆಚ್ಚಿನ ಮಾಹಿತಿ ಅಗತ್ಯವಿದೆ",
        },
    }

    portal_labels = {
        "English": f"Official Portal: {result.official_portal}",
        "Hindi": f"आधिकारिक पोर्टल: {result.official_portal}",
        "Marathi": f"अधिकृत पोर्टल: {result.official_portal}",
        "Kannada": f"ಅಧಿಕೃತ ಪೋರ್ಟಲ್: {result.official_portal}",
    }

    parts = [
        f"**{result.scheme} Preliminary Eligibility Pre-Checker**",
        status_labels.get(result.status, {}).get(lang, result.status),
        result.reason,
    ]

    if result.next_questions:
        questions_heading = {
            "English": "Please provide the following details to complete the check:",
            "Hindi": "जांच पूरी करने के लिए कृपया निम्नलिखित विवरण दें:",
            "Marathi": "तपासणी पूर्ण करण्यासाठी कृपया खालील माहिती द्या:",
            "Kannada": "ಪರಿಶೀಲನೆ ಪೂರ್ಣಗೊಳಿಸಲು ದಯವಿಟ್ಟು ಈ ಕೆಳಗಿನ ವಿವರಗಳನ್ನು ನೀಡಿ:",
        }
        parts.append(questions_heading[lang])
        for i, q in enumerate(result.next_questions, 1):
            parts.append(f"{i}. {q}")

    parts.append(portal_labels[lang])
    parts.append(f"> {result.disclaimer}")
    return "\n\n".join(parts)


from __future__ import annotations
import logging
import os
import re
from pathlib import Path
from typing import Any

try:
    from langchain_core.runnables import RunnableLambda
except ImportError:
    class RunnableLambda:
        def __init__(self, func):
            self.func = func
        def invoke(self, input_val, *args, **kwargs):
            return self.func(input_val, *args, **kwargs)
        def __call__(self, *args, **kwargs):
            return self.func(*args, **kwargs)
USE_MOCK_AI = os.getenv("USE_MOCK_AI", "true").strip().lower() == "true"
if not USE_MOCK_AI:
    try:
        from sentence_transformers import util
    except (ImportError, OSError):
        util = None
else:
    util = None

if util is None:
    import numpy as np
    class MockUtil:
        @staticmethod
        def cos_sim(a, b):
            a_arr = np.asarray(a, dtype=np.float32)
            b_arr = np.asarray(b, dtype=np.float32)
            if a_arr.ndim == 1:
                a_arr = a_arr[np.newaxis, :]
            if b_arr.ndim == 1:
                b_arr = b_arr[np.newaxis, :]
            norm_a = np.linalg.norm(a_arr, axis=1, keepdims=True) + 1e-9
            norm_b = np.linalg.norm(b_arr, axis=1, keepdims=True) + 1e-9
            return np.dot(a_arr / norm_a, (b_arr / norm_b).T)
    util = MockUtil
from agricultural_nlp import _CROP_ALIASES
from document_evidence_adapter import retrieve_document_evidence


logger = logging.getLogger(__name__)
_knowledge_store = None


# Initial curated knowledge base for FarmSaathi.
# This is a starter dataset, not a substitute for local agricultural advice.

KNOWLEDGE_BASE = [
    {
        "topic": "irrigation",
        "language": "English",
        "text": (
            "Check soil moisture before irrigation. Consider crop type, "
            "growth stage, soil type, rainfall, and weather. Avoid "
            "overwatering and waterlogging."
        ),
        "source": "General agricultural guidance",
        "source_url": None,
    },
    {
        "topic": "irrigation",
        "language": "Marathi",
        "text": (
            "सिंचनापूर्वी मातीतील ओलावा तपासा. पीक, वाढीची अवस्था, "
            "मातीचा प्रकार, पाऊस आणि हवामान यांचा विचार करा. "
            "जास्त पाणी देणे आणि शेतात पाणी साचणे टाळा."
        ),
        "source": "सामान्य कृषी मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "irrigation",
        "language": "Hindi",
        "text": (
            "सिंचाई से पहले मिट्टी की नमी जाँचें। फसल, विकास की अवस्था, "
            "मिट्टी, वर्षा और मौसम पर विचार करें। अधिक सिंचाई और "
            "खेत में पानी जमा होने से बचें।"
        ),
        "source": "सामान्य कृषि मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "crop_health",
        "language": "English",
        "text": (
            "Inspect leaves, stems, and fruits for spots, discoloration, "
            "insects, or wilting. Record when symptoms began. A photograph "
            "and crop details can help with identification. Do not confirm "
            "a disease without sufficient evidence."
        ),
        "source": "General crop-health guidance",
        "source_url": None,
    },
    {
        "topic": "crop_health",
        "language": "Marathi",
        "text": (
            "पाने, खोड आणि फळांवरील डाग, रंगबदल, कीड किंवा कोमेजणे "
            "तपासा. लक्षणे कधी सुरू झाली ते नोंदवा. पिकाची माहिती "
            "आणि छायाचित्र ओळखण्यात मदत करू शकतात. पुरावा नसताना "
            "रोग निश्चित समजू नका."
        ),
        "source": "सामान्य पीक-आरोग्य मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "crop_health",
        "language": "Hindi",
        "text": (
            "पत्तों, तनों और फलों पर धब्बे, रंग बदलना, कीड़े या मुरझाना "
            "जाँचें। लक्षण कब शुरू हुए, यह लिखें। फसल की जानकारी और "
            "फोटो पहचान में मदद कर सकते हैं। पर्याप्त प्रमाण के बिना "
            "बीमारी की पुष्टि न करें।"
        ),
        "source": "सामान्य फसल-स्वास्थ्य मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "soil_health",
        "language": "English",
        "text": (
            "A soil test can identify soil pH and nutrient levels. "
            "Use the results to plan soil amendments and fertilizer. "
            "Organic matter such as well-decomposed compost may help "
            "improve soil structure when appropriate."
        ),
        "source": "General soil-health guidance",
        "source_url": None,
    },
    {
        "topic": "soil_health",
        "language": "Marathi",
        "text": (
            "माती परीक्षणातून मातीचा pH आणि पोषक घटक समजू शकतात. "
            "अहवालानुसार माती सुधारणा आणि खतांचे नियोजन करा. "
            "योग्य असल्यास चांगले कुजलेले कंपोस्ट मातीची रचना "
            "सुधारण्यास मदत करू शकते."
        ),
        "source": "सामान्य मृदा-आरोग्य मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "soil_health",
        "language": "Hindi",
        "text": (
            "मिट्टी की जाँच से pH और पोषक तत्वों का पता चल सकता है। "
            "रिपोर्ट के आधार पर मिट्टी सुधार और खाद की योजना बनाएँ। "
            "उचित होने पर अच्छी तरह सड़ी हुई कम्पोस्ट मिट्टी की "
            "संरचना सुधारने में मदद कर सकती है।"
        ),
        "source": "सामान्य मृदा-स्वास्थ्य मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "fertilizer",
        "language": "English",
        "text": (
            "Select fertilizer based on crop requirements and soil-test "
            "results. Follow locally recommended application rates and "
            "timing. Avoid excessive fertilizer use, which may harm crops "
            "and the environment."
        ),
        "source": "General fertilizer guidance",
        "source_url": None,
    },
    {
        "topic": "fertilizer",
        "language": "Marathi",
        "text": (
            "पिकाची गरज आणि माती परीक्षणाच्या अहवालानुसार खत निवडा. "
            "स्थानिक शिफारस केलेले प्रमाण आणि वेळ पाळा. जास्त खत "
            "वापरणे टाळा; त्यामुळे पिकांचे आणि पर्यावरणाचे नुकसान होऊ शकते."
        ),
        "source": "सामान्य खत व्यवस्थापन मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "fertilizer",
        "language": "Hindi",
        "text": (
            "फसल की जरूरत और मिट्टी की जाँच के आधार पर खाद चुनें। "
            "स्थानीय अनुशंसित मात्रा और समय का पालन करें। अधिक खाद "
            "का उपयोग फसल और पर्यावरण को नुकसान पहुँचा सकता है।"
        ),
        "source": "सामान्य उर्वरक मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "irrigation",
        "language": "Kannada",
        "text": (
            "ನೀರಾವರಿಗೆ ಮೊದಲು ಮಣ್ಣಿನ ತೇವಾಂಶವನ್ನು ಪರಿಶೀಲಿಸಿ. ಬೆಳೆ, ಬೆಳವಣಿಗೆಯ "
            "ಹಂತ, ಮಣ್ಣಿನ ವಿಧ, ಮಳೆ ಮತ್ತು ಹವಾಮಾನವನ್ನು ಪರಿಗಣಿಸಿ. ಅತಿಯಾದ ನೀರು "
            "ಮತ್ತು ನೀರು ನಿಲ್ಲುವುದನ್ನು ತಪ್ಪಿಸಿ."
        ),
        "source": "ಸಾಮಾನ್ಯ ಕೃಷಿ ಮಾರ್ಗದರ್ಶನ",
        "source_url": None,
    },
    {
        "topic": "crop_health",
        "language": "Kannada",
        "text": (
            "ಎಲೆ, ಕಾಂಡ ಮತ್ತು ಹಣ್ಣುಗಳಲ್ಲಿ ಕಲೆ, ಬಣ್ಣ ಬದಲಾವಣೆ, ಕೀಟ ಅಥವಾ ಬಾಡುವಿಕೆ "
            "ಇದೆಯೇ ಪರಿಶೀಲಿಸಿ. ಲಕ್ಷಣಗಳು ಯಾವಾಗ ಪ್ರಾರಂಭವಾದವು ಎಂದು ದಾಖಲಿಸಿ. "
            "ಸಾಕಷ್ಟು ಸಾಕ್ಷ್ಯವಿಲ್ಲದೆ ರೋಗವನ್ನು ಖಚಿತಪಡಿಸಬೇಡಿ."
        ),
        "source": "ಸಾಮಾನ್ಯ ಬೆಳೆ ಆರೋಗ್ಯ ಮಾರ್ಗದರ್ಶನ",
        "source_url": None,
    },
    {
        "topic": "soil_health",
        "language": "Kannada",
        "text": (
            "ಮಣ್ಣಿನ ಪರೀಕ್ಷೆಯಿಂದ pH ಮತ್ತು ಪೋಷಕಾಂಶಗಳ ಮಟ್ಟ ತಿಳಿಯಬಹುದು. "
            "ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶ ಮತ್ತು ಬೆಳೆ ಅವಶ್ಯಕತೆಗಳ ಆಧಾರದ ಮೇಲೆ ಮಣ್ಣಿನ "
            "ಸುಧಾರಣೆ ಮತ್ತು ಗೊಬ್ಬರವನ್ನು ಯೋಜಿಸಿ."
        ),
        "source": "ಸಾಮಾನ್ಯ ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಮಾರ್ಗದರ್ಶನ",
        "source_url": None,
    },
    {
        "topic": "fertilizer",
        "language": "Kannada",
        "text": (
            "ಬೆಳೆ ಅವಶ್ಯಕತೆ ಮತ್ತು ಮಣ್ಣಿನ ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶದ ಆಧಾರದ ಮೇಲೆ "
            "ಗೊಬ್ಬರವನ್ನು ಆಯ್ಕೆಮಾಡಿ. ಸ್ಥಳೀಯವಾಗಿ ಶಿಫಾರಸು ಮಾಡಿದ ಪ್ರಮಾಣ ಮತ್ತು "
            "ಸಮಯವನ್ನು ಅನುಸರಿಸಿ; ಅತಿಯಾದ ಬಳಕೆಯನ್ನು ತಪ್ಪಿಸಿ."
        ),
        "source": "ಸಾಮಾನ್ಯ ಗೊಬ್ಬರ ನಿರ್ವಹಣಾ ಮಾರ್ಗದರ್ಶನ",
        "source_url": None,
    },
    {
        "topic": "pest_management",
        "language": "English",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "Inspect the whole plant and both sides of leaves; note the pest, "
            "affected area, and when damage began. Confirm the pest before "
            "choosing a control method. Follow current local agricultural "
            "advice and the product label; do not guess pesticide doses."
        ),
        "source": "General pest-management guidance; consult local agricultural experts",
        "source_url": None,
    },
    {
        "topic": "pest_management",
        "language": "Hindi",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "पौधे और पत्तियों के दोनों तरफ जाँचें; कीट, प्रभावित हिस्सा और "
            "नुकसान शुरू होने का समय लिखें। नियंत्रण का तरीका चुनने से पहले "
            "कीट की पहचान की पुष्टि करें। स्थानीय कृषि सलाह और उत्पाद के "
            "लेबल का पालन करें; कीटनाशक की मात्रा का अनुमान न लगाएँ।"
        ),
        "source": "सामान्य कीट-प्रबंधन मार्गदर्शन; स्थानीय कृषि विशेषज्ञ से सलाह लें",
        "source_url": None,
    },
    {
        "topic": "pest_management",
        "language": "Marathi",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "संपूर्ण झाड आणि पानांच्या दोन्ही बाजू तपासा; कीड, बाधित भाग आणि "
            "नुकसान कधी सुरू झाले ते नोंदवा. नियंत्रणाची पद्धत निवडण्यापूर्वी "
            "किडीची ओळख निश्चित करा. स्थानिक कृषी सल्ला आणि उत्पादनाचे "
            "लेबल पाळा; कीटकनाशकाचे प्रमाण अंदाजाने ठरवू नका."
        ),
        "source": "सामान्य कीड-व्यवस्थापन मार्गदर्शन; स्थानिक कृषी तज्ज्ञांचा सल्ला घ्या",
        "source_url": None,
    },
    {
        "topic": "pest_management",
        "language": "Kannada",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "ಸಂಪೂರ್ಣ ಸಸ್ಯ ಮತ್ತು ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳನ್ನು ಪರಿಶೀಲಿಸಿ; ಕೀಟ, "
            "ಹಾನಿಗೊಳಗಾದ ಭಾಗ ಮತ್ತು ಹಾನಿ ಯಾವಾಗ ಪ್ರಾರಂಭವಾಯಿತು ಎಂದು ದಾಖಲಿಸಿ. "
            "ನಿಯಂತ್ರಣ ವಿಧಾನ ಆಯ್ಕೆ ಮಾಡುವ ಮೊದಲು ಕೀಟವನ್ನು ಗುರುತಿಸಿ. ಸ್ಥಳೀಯ "
            "ಕೃಷಿ ಸಲಹೆ ಮತ್ತು ಉತ್ಪನ್ನದ ಲೇಬಲ್ ಅನುಸರಿಸಿ; ಕೀಟನಾಶಕದ ಪ್ರಮಾಣವನ್ನು "
            "ಊಹಿಸಬೇಡಿ."
        ),
        "source": "ಸಾಮಾನ್ಯ ಕೀಟ ನಿರ್ವಹಣಾ ಮಾರ್ಗದರ್ಶನ; ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ",
        "source_url": None,
    },
    {
        "topic": "pest_management",
        "language": "English",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "For cotton, Tamil Nadu Agricultural University describes cotton "
            "aphid damage as leaves shiny with honeydew or darkened by sooty "
            "mould; severe attack can cause crumpling and downward curling. "
            "These signs can support identification but do not confirm a "
            "diagnosis. This summary excludes the source's pesticide advice; "
            "ask a local agricultural expert for current control guidance."
        ),
        "source": "Tamil Nadu Agricultural University (TNAU) Agritech Portal — Cotton Aphid",
        "source_url": (
            "https://agritech.tnau.ac.in/crop_protection/cotton/"
            "crop_prot_crop_insectpest%20_cotton_11.html"
        ),
        "geographic_scope": "Tamil Nadu; diagnostic reference",
        "content_type": "symptom summary",
        "source_note": (
            "Summarizes the listed cotton aphid damage symptoms only; "
            "does not include pesticide recommendations."
        ),
        "keywords": (
            "cotton aphid aphids honeydew sooty mould mold shiny leaves "
            "crumpling downward curling leaf curl"
        ),
    },
    {
        "topic": "pest_management",
        "language": "Hindi",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "कपास में तमिलनाडु कृषि विश्वविद्यालय के अनुसार एफिड से प्रभावित "
            "पत्तियाँ हनीड्यू के कारण चमकदार या कालिख जैसी फफूंद से गहरी दिख "
            "सकती हैं; गंभीर प्रकोप में पत्तियाँ सिकुड़ और नीचे की ओर मुड़ "
            "सकती हैं। ये संकेत पहचान में मदद करते हैं, पर निदान की पुष्टि "
            "नहीं करते। इस सारांश में स्रोत की कीटनाशक सलाह शामिल नहीं है; "
            "वर्तमान नियंत्रण के लिए स्थानीय कृषि विशेषज्ञ से पूछें।"
        ),
        "source": "तमिलनाडु कृषि विश्वविद्यालय (TNAU) Agritech Portal — कपास एफिड",
        "source_url": (
            "https://agritech.tnau.ac.in/crop_protection/cotton/"
            "crop_prot_crop_insectpest%20_cotton_11.html"
        ),
        "geographic_scope": "तमिलनाडु; लक्षण पहचान संदर्भ",
        "content_type": "लक्षण सारांश",
        "source_note": "स्रोत के लक्षणों का सार; कीटनाशक की मात्रा या सलाह शामिल नहीं है।",
        "keywords": (
            "cotton aphid कपास एफिड मावा हनीड्यू चिपचिपा रस कालिख पत्तियाँ मुड़ना"
        ),
    },
    {
        "topic": "pest_management",
        "language": "Marathi",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "कापसावरील माव्यामुळे पानांवर हनीड्यूमुळे चमकदार थर किंवा "
            "काळ्या बुरशीमुळे काळेपणा दिसू शकतो, असे तमिळनाडू कृषी "
            "विद्यापीठाच्या माहितीत नमूद आहे; तीव्र प्रादुर्भावात पाने "
            "आकसून खाली वाकू शकतात. ही लक्षणे ओळखीस मदत करतात, पण निदान "
            "निश्चित करत नाहीत. या सारांशात स्रोताची कीटकनाशकविषयक माहिती "
            "समाविष्ट नाही; सध्याच्या उपायांसाठी स्थानिक कृषी तज्ज्ञांचा सल्ला घ्या."
        ),
        "source": "तमिळनाडू कृषी विद्यापीठ (TNAU) Agritech Portal — कापूस मावा",
        "source_url": (
            "https://agritech.tnau.ac.in/crop_protection/cotton/"
            "crop_prot_crop_insectpest%20_cotton_11.html"
        ),
        "geographic_scope": "तमिळनाडू; लक्षण ओळख संदर्भ",
        "content_type": "लक्षणांचा सारांश",
        "source_note": "स्रोतामधील लक्षणांचा सार; कीटकनाशक सल्ला समाविष्ट नाही.",
        "keywords": (
            "cotton aphid कापूस मावा हनीड्यू चिकट रस काळी बुरशी पाने वाकणे"
        ),
    },
    {
        "topic": "pest_management",
        "language": "Kannada",
        "intents": ("pest_management", "crop_health"),
        "text": (
            "ಹತ್ತಿಯಲ್ಲಿ ಗಿಡಹೇನು ಹಾನಿಯಿಂದ ಎಲೆಗಳ ಮೇಲೆ ಜೇನುಸ್ರಾವದಿಂದ ಹೊಳಪು "
            "ಅಥವಾ ಕಪ್ಪು ಮಸಿ ಶಿಲೀಂಧ್ರ ಕಾಣಬಹುದು ಎಂದು ತಮಿಳುನಾಡು ಕೃಷಿ "
            "ವಿಶ್ವವಿದ್ಯಾಲಯದ ಮಾಹಿತಿ ತಿಳಿಸುತ್ತದೆ; ತೀವ್ರ ಹಾನಿಯಲ್ಲಿ ಎಲೆಗಳು "
            "ಸುಕ್ಕುಗಟ್ಟಿಕೊಂಡು ಕೆಳಕ್ಕೆ ಮುದುಡಬಹುದು. ಈ ಲಕ್ಷಣಗಳು ಗುರುತಿಸಲು "
            "ಸಹಾಯ ಮಾಡುತ್ತವೆ, ಆದರೆ ರೋಗನಿರ್ಣಯವನ್ನು ಖಚಿತಪಡಿಸುವುದಿಲ್ಲ. ಈ "
            "ಸಾರಾಂಶದಲ್ಲಿ ಕೀಟನಾಶಕ ಸಲಹೆ ಸೇರಿಲ್ಲ; ಪ್ರಸ್ತುತ ನಿಯಂತ್ರಣಕ್ಕಾಗಿ "
            "ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ."
        ),
        "source": "ತಮಿಳುನಾಡು ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯ (TNAU) Agritech Portal — ಹತ್ತಿ ಗಿಡಹೇನು",
        "source_url": (
            "https://agritech.tnau.ac.in/crop_protection/cotton/"
            "crop_prot_crop_insectpest%20_cotton_11.html"
        ),
        "geographic_scope": "ತಮಿಳುನಾಡು; ಲಕ್ಷಣ ಗುರುತಿಸುವಿಕೆ ಉಲ್ಲೇಖ",
        "content_type": "ಲಕ್ಷಣಗಳ ಸಾರಾಂಶ",
        "source_note": "ಮೂಲದಲ್ಲಿನ ಲಕ್ಷಣಗಳ ಸಾರಾಂಶ ಮಾತ್ರ; ಕೀಟನಾಶಕ ಸಲಹೆ ಇಲ್ಲ.",
        "keywords": (
            "cotton aphid ಹತ್ತಿ ಗಿಡಹೇನು ಜೇನುಸ್ರಾವ ಕಪ್ಪು ಮಸಿ "
            "ಎಲೆಗಳು ಸುಕ್ಕು ಕೆಳಕ್ಕೆ ಮುದುಡಿಕೆ"
        ),
    },
    {
        "topic": "government_schemes",
        "language": "English",
        "text": (
            "Scheme eligibility, application steps, and benefits can change. "
            "Check current PM-KISAN information and your application status "
            "on the official portal. For other schemes, use the relevant "
            "official central or state government portal."
        ),
        "source": "PM-KISAN official portal",
        "source_url": "https://pmkisan.gov.in/",
    },
    {
        "topic": "government_schemes",
        "language": "Hindi",
        "text": (
            "योजना की पात्रता, आवेदन प्रक्रिया और लाभ बदल सकते हैं। PM-KISAN "
            "की वर्तमान जानकारी और आवेदन की स्थिति आधिकारिक पोर्टल पर जाँचें। "
            "अन्य योजनाओं के लिए संबंधित केंद्र या राज्य सरकार के आधिकारिक "
            "पोर्टल का उपयोग करें।"
        ),
        "source": "PM-KISAN आधिकारिक पोर्टल",
        "source_url": "https://pmkisan.gov.in/",
    },
    {
        "topic": "government_schemes",
        "language": "Marathi",
        "text": (
            "योजनेची पात्रता, अर्जाची प्रक्रिया आणि लाभ बदलू शकतात. PM-KISAN "
            "ची सध्याची माहिती आणि अर्जाची स्थिती अधिकृत पोर्टलवर तपासा. "
            "इतर योजनांसाठी संबंधित केंद्र किंवा राज्य सरकारचे अधिकृत "
            "पोर्टल वापरा."
        ),
        "source": "PM-KISAN अधिकृत पोर्टल",
        "source_url": "https://pmkisan.gov.in/",
    },
    {
        "topic": "government_schemes",
        "language": "Kannada",
        "text": (
            "ಯೋಜನೆಯ ಅರ್ಹತೆ, ಅರ್ಜಿ ವಿಧಾನ ಮತ್ತು ಪ್ರಯೋಜನಗಳು ಬದಲಾಗಬಹುದು. "
            "PM-KISAN ನ ಪ್ರಸ್ತುತ ಮಾಹಿತಿ ಮತ್ತು ಅರ್ಜಿ ಸ್ಥಿತಿಯನ್ನು ಅಧಿಕೃತ "
            "ಪೋರ್ಟಲ್‌ನಲ್ಲಿ ಪರಿಶೀಲಿಸಿ. ಇತರ ಯೋಜನೆಗಳಿಗಾಗಿ ಸಂಬಂಧಿತ ಕೇಂದ್ರ ಅಥವಾ "
            "ರಾಜ್ಯ ಸರ್ಕಾರದ ಅಧಿಕೃತ ಪೋರ್ಟಲ್ ಬಳಸಿ."
        ),
        "source": "PM-KISAN ಅಧಿಕೃತ ಪೋರ್ಟಲ್",
        "source_url": "https://pmkisan.gov.in/",
    },
    {
        "topic": "government_schemes",
        "language": "English",
        "text": (
            "The Government of India's Kisan Call Centre official portal is "
            "linked here. Consult it for any published contact or service "
            "information; this entry does not verify current contact details, "
            "availability, or advice."
        ),
        "source": "Kisan Call Centre official portal",
        "source_url": "https://dackkms.gov.in/",
        "source_note": (
            "The portal redirected to sign-in during verification; current "
            "service details were not reviewed."
        ),
    },
    {
        "topic": "government_schemes",
        "language": "Hindi",
        "text": (
            "भारत सरकार के किसान कॉल सेंटर का आधिकारिक पोर्टल यहाँ दिया गया "
            "है। प्रकाशित संपर्क या सेवा जानकारी के लिए पोर्टल देखें; इस "
            "प्रविष्टि में वर्तमान संपर्क विवरण, उपलब्धता या सलाह की पुष्टि "
            "नहीं की गई है।"
        ),
        "source": "किसान कॉल सेंटर आधिकारिक पोर्टल",
        "source_url": "https://dackkms.gov.in/",
        "source_note": (
            "सत्यापन के समय पोर्टल साइन-इन पृष्ठ पर गया; वर्तमान सेवा विवरण "
            "की समीक्षा नहीं की गई।"
        ),
    },
    {
        "topic": "government_schemes",
        "language": "Marathi",
        "text": (
            "भारत सरकारच्या किसान कॉल सेंटरचे अधिकृत पोर्टल येथे दिले आहे. "
            "प्रकाशित संपर्क किंवा सेवा माहितीसाठी पोर्टल पाहा; या नोंदीत "
            "सध्याचे संपर्क तपशील, उपलब्धता किंवा सल्ल्याची पुष्टी केलेली नाही."
        ),
        "source": "किसान कॉल सेंटर अधिकृत पोर्टल",
        "source_url": "https://dackkms.gov.in/",
        "source_note": (
            "पडताळणीदरम्यान पोर्टल साइन-इन पृष्ठावर गेले; सध्याच्या सेवा "
            "तपशीलांची समीक्षा केलेली नाही."
        ),
    },
    {
        "topic": "government_schemes",
        "language": "Kannada",
        "text": (
            "ಭಾರತ ಸರ್ಕಾರದ ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್‌ನ ಅಧಿಕೃತ ಪೋರ್ಟಲ್ ಅನ್ನು ಇಲ್ಲಿ "
            "ಸೇರಿಸಲಾಗಿದೆ. ಪ್ರಕಟಿತ ಸಂಪರ್ಕ ಅಥವಾ ಸೇವಾ ಮಾಹಿತಿಗಾಗಿ ಪೋರ್ಟಲ್ ನೋಡಿ; "
            "ಈ ದಾಖಲೆಯಲ್ಲಿ ಪ್ರಸ್ತುತ ಸಂಪರ್ಕ ವಿವರಗಳು, ಲಭ್ಯತೆ ಅಥವಾ ಸಲಹೆಯನ್ನು "
            "ಪರಿಶೀಲಿಸಿಲ್ಲ."
        ),
        "source": "ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ ಅಧಿಕೃತ ಪೋರ್ಟಲ್",
        "source_url": "https://dackkms.gov.in/",
        "source_note": (
            "ಪರಿಶೀಲನೆಯ ಸಮಯದಲ್ಲಿ ಪೋರ್ಟಲ್ ಸೈನ್-ಇನ್ ಪುಟಕ್ಕೆ ಮರುನಿರ್ದೇಶಿಸಿತು; "
            "ಪ್ರಸ್ತುತ ಸೇವಾ ವಿವರಗಳನ್ನು ಪರಿಶೀಲಿಸಿಲ್ಲ."
        ),
    },
    {
        "topic": "crop_advisory",
        "language": "English",
        "text": (
            "Crop and variety selection depends on the local season, soil, "
            "water availability, and locally recommended varieties. Share your "
            "district, planting season, soil-test results, and irrigation access; "
            "confirm the final choice with a local agricultural extension worker."
        ),
        "source": "General crop-advisory guidance",
        "source_url": None,
    },
    {
        "topic": "crop_advisory",
        "language": "Hindi",
        "text": (
            "फसल और किस्म का चयन स्थानीय मौसम, मिट्टी, पानी की उपलब्धता और "
            "स्थानीय अनुशंसित किस्मों पर निर्भर करता है। अपना जिला, बुवाई का "
            "समय, मिट्टी-जाँच के नतीजे और सिंचाई की उपलब्धता बताएँ; अंतिम चयन "
            "स्थानीय कृषि विस्तार कर्मचारी से सत्यापित करें।"
        ),
        "source": "सामान्य फसल सलाह",
        "source_url": None,
    },
    {
        "topic": "crop_advisory",
        "language": "Marathi",
        "text": (
            "पीक आणि वाणाची निवड स्थानिक हंगाम, माती, पाण्याची उपलब्धता आणि "
            "स्थानिक शिफारशींवर अवलंबून असते. तुमचा जिल्हा, पेरणीचा हंगाम, "
            "माती परीक्षणाचा अहवाल आणि सिंचनाची उपलब्धता सांगा; अंतिम निवड "
            "स्थानिक कृषी विस्तार अधिकाऱ्यांकडून तपासून घ्या."
        ),
        "source": "सामान्य पीक-सल्ला मार्गदर्शन",
        "source_url": None,
    },
    {
        "topic": "crop_advisory",
        "language": "Kannada",
        "text": (
            "ಬೆಳೆ ಮತ್ತು ತಳಿಯ ಆಯ್ಕೆ ಸ್ಥಳೀಯ ಹಂಗಾಮು, ಮಣ್ಣು, ನೀರಿನ ಲಭ್ಯತೆ ಮತ್ತು "
            "ಸ್ಥಳೀಯ ಶಿಫಾರಸುಗಳ ಮೇಲೆ ಅವಲಂಬಿತವಾಗಿದೆ. ನಿಮ್ಮ ಜಿಲ್ಲೆ, ಬಿತ್ತನೆ ಕಾಲ, "
            "ಮಣ್ಣಿನ ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶ ಮತ್ತು ನೀರಾವರಿ ಲಭ್ಯತೆಯನ್ನು ತಿಳಿಸಿ; ಅಂತಿಮ "
            "ಆಯ್ಕೆಯನ್ನು ಸ್ಥಳೀಯ ಕೃಷಿ ವಿಸ್ತರಣಾ ಕಾರ್ಯಕರ್ತರಿಂದ ಪರಿಶೀಲಿಸಿ."
        ),
        "source": "ಸಾಮಾನ್ಯ ಬೆಳೆ ಸಲಹೆ",
        "source_url": None,
    },
]


def build_knowledge_embeddings(model, store=None):
    """Create embeddings and refresh persistent ChromaDB records at startup."""
    documents = [
        f"{str(item.get('topic') or 'general').replace('_', ' ')}. "
        f"{item.get('text') or ''} "
        f"{item.get('keywords', '')}"
        for item in KNOWLEDGE_BASE
    ]

    if not documents:
        embeddings = []
    else:
        embeddings = model.encode(
            documents,
            convert_to_tensor=True,
        )

    global _knowledge_store
    if store is not None:
        active_store = store
    elif _knowledge_store is not None:
        active_store = _knowledge_store
    else:
        try:
            from knowledge_store import ChromaKnowledgeStore
            backend_dir = Path(__file__).resolve().parent
            configured_path = os.getenv("FARMSAATHI_KNOWLEDGE_DB_PATH")
            _knowledge_store = ChromaKnowledgeStore(
                ((Path(configured_path).expanduser() if Path(configured_path).expanduser().is_absolute() else backend_dir / Path(configured_path).expanduser()).resolve())
                if configured_path
                else (backend_dir / "chroma_db").resolve()
            )
            active_store = _knowledge_store
        except Exception:
            logger.exception(
                "Could not initialize persistent ChromaDB; "
                "using in-memory knowledge embeddings."
            )
            active_store = None

    if active_store is not None:
        try:
            active_store.sync(KNOWLEDGE_BASE, embeddings)
        except Exception:
            logger.exception(
                "Could not refresh persistent ChromaDB; "
                "using in-memory knowledge embeddings."
            )

    return embeddings


def _extract_crops(text: str) -> set[str]:
    text_lower = text.casefold()
    found = set()
    for crop_name, aliases in _CROP_ALIASES.items():
        if any(alias in text_lower for alias in aliases):
            found.add(crop_name)
    return found


def retrieve_knowledge(
    question,
    language,
    model,
    knowledge_embeddings,
    top_k=2,
    intent=None,
    context=None,
):
    """Retrieve the most relevant knowledge in the selected language."""

    matching_indices = [
        index
        for index, item in enumerate(KNOWLEDGE_BASE)
        if str(item.get("language") or "").strip().lower()
        == str(language or "").strip().lower()
    ]

    if not matching_indices:
        return []

    context_text = " ".join(
        f"{str(key).replace('_', ' ')}: {value}"
        for key, value in (context or {}).items()
        if value
    )
    retrieval_query = f"{question} {context_text}".strip()
    # The NumPy fallback embeddings are deterministic but not semantic.
    # Use language-aware lexical matching instead of random cosine scores.
    if getattr(model, "is_mock", False):
        query = retrieval_query.casefold()

        topic_terms = {
            ("English", "irrigation"): ("irrigat", "water", "soil moisture"),
            ("Marathi", "irrigation"): ("पाणी", "पिक", "सिंचन", "ओलावा"),
            ("Hindi", "irrigation"): ("पानी", "सिंचाई", "फसल", "मिट्टी"),
            ("English", "crop_health"): ("yellow", "leaf", "leaves", "spot", "wilting", "disease"),
            ("Hindi", "crop_health"): ("पत्त", "पीले", "पीला", "मुरझ", "धब्बे", "कीड़े"),
            ("Marathi", "crop_health"): ("पान", "पिवळ", "डाग", "कीड", "कोमेज"),
            ("Kannada", "crop_health"): ("ಎಲೆ", "ಹಳದಿ", "ಕಲೆ", "ಒಣಗ"),
            ("English", "pest_management"): ("pest", "insect", "aphid", "bug", "cotton"),
            ("Hindi", "pest_management"): ("कीट", "कीड़े", "मावा", "कपास"),
            ("Marathi", "pest_management"): ("कीड", "किड", "मावा", "कापूस"),
            ("Kannada", "pest_management"): ("ಕೀಟ", "ಹತ್ತಿ", "ಗಿಡಹೇನು", "ಹಾನಿ"),
            ("English", "soil_health"): ("soil", "nutrient", "ph", "salinity"),
            ("Hindi", "soil_health"): ("मिट्टी", "मृदा", "उर्वरक", "पीएच"),
            ("Marathi", "soil_health"): ("माती", "जमीन", "सुपीक", "पीएच"),
            ("Kannada", "soil_health"): ("ಮಣ್ಣು", "ಫಲವತ್ತತೆ", "ಪೋಷಕಾಂಶ"),
            ("English", "fertilizer"): ("fertilizer", "fertiliser", "nutrient", "nitrogen"),
            ("Hindi", "fertilizer"): ("खाद", "उर्वरक", "नाइट्रोजन"),
            ("Marathi", "fertilizer"): ("खत", "नत्र", "पोषक"),
            ("Kannada", "fertilizer"): ("ಗೊಬ್ಬರ", "ಪೋಷಕಾಂಶ", "ಸಾರಜನಕ"),
            ("Hindi", "government_schemes"): ("योजना", "किसान", "सरकारी", "सब्सिडी"),
            ("English", "government_schemes"): ("scheme", "subsidy", "government", "farmer", "pm-kisan", "pmkisan", "kisan"),
            ("Marathi", "government_schemes"): ("योजना", "शेतकरी", "अनुदान"),
            ("Kannada", "government_schemes"): ("ಯೋಜನೆ", "ರೈತ", "ಸಹಾಯಧನ"),
            ("English", "crop_advisory"): ("crop", "farming", "farm", "agriculture"),
            ("Hindi", "crop_advisory"): ("फसल", "खेती", "कृषि"),
            ("Marathi", "crop_advisory"): ("पीक", "शेती", "कृषी"),
            ("Kannada", "crop_advisory"): ("ಬೆಳೆ", "ಕೃಷಿ", "ರೈತ"),
        }

        ranked = []
        for index in matching_indices:
            item = KNOWLEDGE_BASE[index]
            item_language = item.get("language", "")
            item_topic = item.get("topic", "")
            aliases = topic_terms.get((item_language, item_topic), ())

            text = " ".join(
                str(item.get(field) or "")
                for field in ("topic", "text", "keywords")
            ).casefold()

            alias_hits = sum(1 for term in aliases if term in query)
            text_hits = sum(1 for term in aliases if term in text and term in query)

            intent_match = bool(
                intent
                and (
                    item_topic == intent
                    or intent in (item.get("intents") or ())
                )
            )

            # Prefer the verified cotton-aphid record when the conversation
            # context identifies both cotton and aphids.
            item_keywords = str(item.get("keywords") or "").casefold()
            cotton_aphid_context = (
                "cotton" in query
                and "aphid" in query
            )
            verified_cotton_aphid = (
                cotton_aphid_context
                and "cotton aphid" in item_keywords
            )

            # Require query evidence or an explicit crop-and-pest context.
            if alias_hits == 0 and text_hits == 0 and not verified_cotton_aphid:
                continue

            score = 0.45 + min(alias_hits, 3) * 0.12
            if intent_match:
                score += 0.18
            if cotton_aphid_context and "cotton aphid" in item_keywords:
                score += 0.50

            ranked.append((score, index))

        ranked.sort(key=lambda result: result[0], reverse=True)

        return [
            {
                "topic": KNOWLEDGE_BASE[index].get("topic", "general"),
                "language": KNOWLEDGE_BASE[index].get("language", ""),
                "text": KNOWLEDGE_BASE[index].get("text", ""),
                "source": KNOWLEDGE_BASE[index].get("source"),
                "source_url": KNOWLEDGE_BASE[index].get("source_url"),
                "geographic_scope": KNOWLEDGE_BASE[index].get("geographic_scope"),
                "content_type": KNOWLEDGE_BASE[index].get("content_type"),
                "source_note": KNOWLEDGE_BASE[index].get("source_note"),
                "similarity": round(score, 3),
            }
            for score, index in ranked[:top_k]
        ]
    if knowledge_embeddings is None:
        return []

    question_embedding = model.encode(
        retrieval_query,
        convert_to_tensor=True,
    )

    if _knowledge_store is not None:
        stored_language = KNOWLEDGE_BASE[matching_indices[0]].get("language", language)
        candidate_ids = _knowledge_store.query_ids(
            question_embedding,
            stored_language,
        )
        if candidate_ids is not None:
            candidates = set(candidate_ids)
            matching_indices = [
                index
                for index in matching_indices
                if _knowledge_store.document_id(KNOWLEDGE_BASE[index]) in candidates
            ]
            if not matching_indices:
                return []

    semantic_scores = util.cos_sim(
        question_embedding,
        knowledge_embeddings[matching_indices],
    )[0]

    query_terms = {
        token
        for token in re.findall(r"[\w]+", retrieval_query.casefold())
        if len(token) > 2
    }
    query_crops = _extract_crops(retrieval_query)
    ranked = []
    for position, original_index in enumerate(matching_indices):
        item = KNOWLEDGE_BASE[original_index]
        keywords = item.get("keywords") or ""
        if isinstance(keywords, (list, tuple)):
            keywords = " ".join(str(keyword) for keyword in keywords)
        document_terms = {
            token
            for token in re.findall(
                r"[\w]+",
                f"{item.get('topic') or ''} {item.get('text') or ''} "
                f"{keywords}".casefold(),
            )
            if len(token) > 2
        }
        overlap = (
            len(query_terms & document_terms) / len(query_terms)
            if query_terms
            else 0.0
        )
        semantic = semantic_scores[position].item()
        intent_match = bool(
            intent
            and (
                item.get("topic") == intent
                or intent in (item.get("intents") or ())
            )
        )
        score = 0.76 * semantic + 0.16 * overlap
        if intent_match:
            score += 0.12
        elif intent:
            score -= 0.10
        if keywords:
            keyword_terms = set(
                re.findall(r"[\w]+", str(keywords).casefold())
            )
            if query_terms & keyword_terms:
                score += 0.03
        doc_crops = _extract_crops(f"{item.get('text') or ''} {keywords}")
        if query_crops and doc_crops and not (query_crops & doc_crops):
            score -= 0.25
        elif query_crops and doc_crops and (query_crops & doc_crops):
            score += 0.05
        ranked.append((score, original_index))

    ranked.sort(key=lambda result: result[0], reverse=True)

    results = []

    for score, original_index in ranked[:top_k]:

        if score < 0.25:
            continue

        item = KNOWLEDGE_BASE[original_index]

        results.append({
            "topic": item.get("topic", "general"),
            "language": item.get("language", ""),
            "text": item.get("text", ""),
            "source": item.get("source"),
            "source_url": item.get("source_url"),
            "geographic_scope": item.get("geographic_scope"),
            "content_type": item.get("content_type"),
            "source_note": item.get("source_note"),
            "similarity": round(score, 3),
        })

    return results


def build_retrieval_chain(
    model: Any,
    knowledge_embeddings: Any,
    top_k: int = 2,
    *,
    document_retriever: DocumentRetriever | None = None,
):
    """Build a LangChain retrieval step over the existing ranked Chroma corpus."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    def retrieve(inputs: dict[str, Any]) -> dict[str, Any]:
        question = inputs.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A non-empty question is required for retrieval.")
        language = inputs.get("language", "English")
        if not isinstance(language, str):
            raise ValueError("language must be a string.")
        intent = inputs.get("intent")
        if intent is not None and not isinstance(intent, str):
            raise ValueError("intent must be a string or None.")
        context = inputs.get("context")
        if context is not None and not isinstance(context, dict):
            raise ValueError("context must be a mapping or None.")

        curated_evidence = retrieve_knowledge(
            question=question,
            language=language,
            model=model,
            knowledge_embeddings=knowledge_embeddings,
            top_k=top_k,
            intent=intent,
            context=context,
        )
        if document_retriever is None:
            evidence = curated_evidence
        else:
            try:
                document_evidence = retrieve_document_evidence(
                    document_retriever,
                    question,
                    language,
                    intent,
                )
            except Exception:
                logger.exception(
                    "Document retrieval failed; returning curated evidence only."
                )
                document_evidence = []
            seen_document_chunks: set[tuple[str, ...]] = set()
            unique_document_evidence = []
            for item in document_evidence:
                document_id = item.get("document_id")
                dedupe_key = (
                    str(document_id or ""),
                    str(item.get("source_url") or ""),
                    str(item.get("source") or ""),
                    str(item.get("title") or ""),
                    str(item.get("crop") or ""),
                    str(item.get("topic") or ""),
                    str(item.get("section_heading") or ""),
                    str(item.get("text") or "") if not document_id else "",
                )
                if dedupe_key in seen_document_chunks:
                    continue
                seen_document_chunks.add(dedupe_key)
                unique_document_evidence.append(item)
            evidence = [*curated_evidence, *unique_document_evidence]

        return {**inputs, "evidence": evidence}

    return RunnableLambda(retrieve)

"""Language normalization and lightweight agricultural entity extraction."""

import logging
import os
import re
from typing import Any


logger = logging.getLogger(__name__)

LANGUAGES = ("English", "Hindi", "Kannada", "Marathi")

_HINDI_HINTS = (
    "मुझे", "मेरी", "मेरा", "फसल", "मिट्टी", "पानी", "खाद", "किसान",
    "कैसे", "कहाँ", "कब",
)
_MARATHI_HINTS = (
    "माझ्या", "माझे", "माझी", "मला", "आहे", "पिकाला", "शेती",
    "माती", "पाणी", "खत", "कसे", "कशी", "कुठे",
)

_CROP_ALIASES = {
    "cotton": ("cotton", "कपास", "कापूस", "ಹತ್ತಿ"),
    "maize": ("maize", "corn", "मक्का", "मका", "ಮೆಕ್ಕೆಜೋಳ"),
    "rice": ("rice", "paddy", "धान", "तांदूळ", "ಅಕ್ಕಿ", "ಭತ್ತ"),
    "sugarcane": ("sugarcane", "गन्ना", "ऊस", "ಕಬ್ಬು"),
    "tomato": ("tomato", "टमाटर", "टोमॅटो", "ಟೊಮೇಟೊ"),
    "wheat": ("wheat", "गेहूँ", "गहू", "ಗೋಧಿ"),
    "soybean": ("soybean", "सोयाबीन", "सोयाबीन", "ಸೋಯಾಬೀನ್"),
    "chilli": ("chilli", "chili", "मिर्च", "मिरची", "ಮೆಣಸಿನಕಾಯಿ"),
    "onion": ("onion", "प्याज", "कांदा", "ಈರುಳ್ಳಿ"),
    "potato": ("potato", "आलू", "बटाटा", "ಆಲೂಗಡ್ಡೆ"),
    "groundnut": ("groundnut", "peanut", "मूंगफली", "भुईमूग", "ಕಡಲೆಕಾಯಿ"),
    "grape": ("grape", "grapes", "अंगूर", "द्राक्ष", "ದ್ರಾಕ್ಷಿ"),
    "banana": ("banana", "केला", "केळी", "ಬಾಳೆ"),
    "pigeon pea": ("pigeon pea", "तूर", "अरहर", "ತೊಗರಿ"),
    "chickpea": ("chickpea", "chickpeas", "चना", "हरभरा", "ಕಡಲೆ"),
    "millet": ("millet", "बाजरा", "ज्वारी", "ರಾಗಿ", "ಸಜ್ಜೆ"),
}

_SOIL_ALIASES = {
    "sandy": ("sandy", "sand", "रेतीली", "वाळूमिश्रित", "ಮರಳು"),
    "clay": ("clay", "चिकनी", "चिकणमाती", "ಜೇಡಿಮಣ್ಣು"),
    "loamy": ("loamy", "दोमट", "पोयट्याची", "ಲೋಮಿ"),
    "black": (
        "black soil",
        "काली मिट्टी",
        "काळी माती",
        "ಕಪ್ಪು ಮಣ್ಣು",
        "ಕಪ್ಪು ಮಣ್ಣಿನಲ್ಲಿ",
    ),
    "red": ("red soil", "लाल मिट्टी", "लाल माती", "ಕೆಂಪು ಮಣ್ಣು"),
    "alluvial": ("alluvial", "जलोढ़", "गाळाची", "ಮೆಕ್ಕಲು"),
}

_PESTS = {
    "aphid": ("aphid", "aphids", "एफिड", "मावा", "ಗಿಡಹೇನು"),
    "bollworm": ("bollworm", "boll worm", "बॉलवर्म", "बोंडअळी", "ಕಾಯಿ ಕೊರಕ"),
    "whitefly": ("whitefly", "white fly", "सफेद मक्खी", "पांढरी माशी", "ಬಿಳಿ ನೊಣ"),
    "thrips": ("thrips", "थ्रिप्स", "फुलकिडे", "ಥ್ರಿಪ್ಸ್"),
    "mite": ("mite", "mites", "माइट", "कोळी", "ಹುಳ"),
    "mealybug": ("mealybug", "mealy bug", "मिलीबग", "पिठ्या ढेकूण", "ಮೀಲಿಬಗ್"),
}

_SYMPTOMS = {
    "yellowing": ("yellow", "yellowing", "पीले", "पिवळी", "ಹಳದಿ"),
    "leaf_spots": (
        "leaf spot", "spots on leaves", "brown spots", "dark spots",
        "धब्बे", "डाग", "ಚುಕ್ಕೆ",
    ),
    "wilting": ("wilting", "wilt", "मुरझा", "कोमेज", "ಬಾಡು"),
    "leaf_curl": (
        "leaf curl", "leaf curling", "curling leaves", "curled leaves",
        "पत्ती मुड़", "पाने वाकड", "ಎಲೆ ಮುರು",
    ),
    "rot": ("rot", "rotting", "सड़न", "कुज", "ಕೊಳೆತ"),
    "stunted_growth": ("stunted", "poor growth", "विकास रुक", "वाढ खुंट", "ಕುಂಠಿತ ಬೆಳವಣಿಗೆ"),
    "honeydew": ("honeydew", "sooty mould", "sooty mold", "चिपचिपा रस", "ಜೇನುಸ್ರಾವ"),
}

_IRRIGATION_NEEDS = {
    "dry_soil": ("dry soil", "soil is dry", "सूखी मिट्टी", "कोरडी माती", "ಒಣ ಮಣ್ಣು"),
    "waterlogging": ("waterlogging", "waterlogged", "पानी जमा", "पाणी साच", "ನೀರು ನಿಲ್ಲು"),
    "drip_irrigation": ("drip irrigation", "ड्रिप सिंचाई", "ठिबक सिंचन", "ಹನಿ ನೀರಾವರಿ"),
}

_FERTILIZERS = {
    "urea": ("urea", "यूरिया", "युरिया", "ಯೂರಿಯಾ"),
    "DAP": ("dap", "डैप", "डीएपी", "ಡಿಎಪಿ"),
    "NPK": ("npk", "एनपीके", "ಎನ್‌ಪಿಕೆ"),
    "compost": ("compost", "कम्पोस्ट", "कंपोस्ट", "ಕಂಪೋಸ್ಟ್"),
    "manure": ("manure", "गोबर की खाद", "शेणखत", "ಸಗಣಿ ಗೊಬ್ಬರ"),
    "vermicompost": ("vermicompost", "वर्मीकम्पोस्ट", "गांडूळ खत", "ಎರೆಹುಳು ಗೊಬ್ಬರ"),
}


def normalize_language(language: str | None) -> str:
    """Return a supported canonical language name."""
    aliases = {
        "en": "English",
        "en-in": "English",
        "english": "English",
        "hi": "Hindi",
        "hi-in": "Hindi",
        "hindi": "Hindi",
        "kn": "Kannada",
        "kn-in": "Kannada",
        "kannada": "Kannada",
        "mr": "Marathi",
        "mr-in": "Marathi",
        "marathi": "Marathi",
    }
    return aliases.get((language or "").strip().casefold(), "English")


def detect_language(question: str, selected_language: str = "English") -> str:
    """Detect supported Indian languages from their native scripts and cues."""
    text = question.strip()
    if not text:
        return normalize_language(selected_language)

    if re.search(r"[\u0c80-\u0cff]", text):
        return "Kannada"

    devanagari = bool(re.search(r"[\u0900-\u097f]", text))
    folded = text.casefold()
    if devanagari:
        if any(hint in folded for hint in _MARATHI_HINTS):
            return "Marathi"
        if any(hint in folded for hint in _HINDI_HINTS):
            return "Hindi"
        selected = normalize_language(selected_language)
        return selected if selected in {"Hindi", "Marathi"} else "Hindi"

    return normalize_language(selected_language)


def _find_alias(text: str, aliases: dict[str, tuple[str, ...]]) -> str | None:
    folded = text.casefold()
    matches: list[tuple[int, int, str]] = []
    for canonical, values in aliases.items():
        for value in values:
            alias = value.casefold()
            if re.fullmatch(r"[a-z0-9 ]+", alias):
                match = re.search(
                    r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                    folded,
                )
                if match:
                    matches.append((match.start(), len(alias), canonical))
            else:
                position = folded.rfind(alias)
                if position >= 0:
                    matches.append((position, len(alias), canonical))

    return max(matches)[2] if matches else None


def _extract_crop(text: str) -> str | None:
    crop = _find_alias(text, _CROP_ALIASES)
    if crop:
        return crop

    patterns = (
        r"\b(?:my crop is|the crop is|crop is|i am growing|i grow)\s+"
        r"([a-z][a-z -]{1,30}?)"
        r"(?=\s+(?:in|on|with|under)\s+(?:(?:[a-z -]+\s+)?soil\b|sandy\b|clay\b|loamy\b|alluvial\b)|\s*,?\s*(?:and\s+)?(?:(?:my|the)\s+)?soil(?:\s+type)?\s+is\b|[,;.!?]|$)",
        r"(?:मेरी फसल|मेरा फसल|फसल)\s+(?:का नाम\s+|है\s+)([^\s,।.!?]+)",
        r"(?:माझे पीक|माझे पिक|पीक)\s+(?:आहे\s+|:)([^\s,।.!?]+)",
        r"(?:ನನ್ನ ಬೆಳೆ|ಬೆಳೆ)\s+(?:(?:ಹೆಸರು|ಆಗಿದೆ)\s+|:)([^\s,।.!?]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            candidate = re.sub(
                r"\s+(?:in|on|with|under)\s+(?:.*?\bsoil\b|sandy\b|clay\b|loamy\b|alluvial\b).*$",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip(" .,!?:;")
            if candidate and not is_crop_age_only(candidate):
                return candidate
    return None


def is_crop_age_only(text: str) -> bool:
    """Return whether text describes an age without naming a crop."""
    return (
        _extract_crop_age(text) is not None
        and _find_alias(text, _CROP_ALIASES) is None
    )


def _extract_crop_age(text: str) -> str | None:
    match = re.search(
        r"\b(\d+)\s*(days?|weeks?|months?)\b",
        text,
        re.IGNORECASE,
    )
    if match:
        unit = match.group(2).casefold()
        normalized_unit = "day" if unit.startswith("day") else (
            "week" if unit.startswith("week") else "month"
        )
        return f"{match.group(1)} {normalized_unit}{'s' if match.group(1) != '1' else ''}"

    match = re.search(
        r"(\d+)\s*(दिन|दिनों|दिवस|दिवसांपासून|आठवडे|आठवडा|सप्ताह|"
        r"महिने|महिना|ದಿನ|ದಿನಗಳಿಂದ|ದಿನಗಳು|ವಾರ|ವಾರಗಳು|ತಿಂಗಳು|ತಿಂಗಳಿನಿಂದ)",
        text,
    )
    if not match:
        return None
    unit = match.group(2)
    if unit in {
        "दिन", "दिनों", "दिवस", "दिवसांपासून",
        "ದಿನ", "ದಿನಗಳಿಂದ", "ದಿನಗಳು",
    }:
        normalized_unit = "day"
    elif unit in {"आठवडे", "आठवडा", "सप्ताह", "ವಾರ", "ವಾರಗಳು"}:
        normalized_unit = "week"
    else:
        normalized_unit = "month"
    return f"{match.group(1)} {normalized_unit}{'s' if match.group(1) != '1' else ''}"


def _extract_symptom(text: str) -> str | None:
    older_lower_yellowing = re.search(
        r"\b(?:older\s+lower|lower\s+older|old\s+lower|lower)\s+leaves?\b"
        r".{0,40}\byellow\w*\b"
        r"|\byellow\w*.{0,40}\b"
        r"(?:older\s+lower|lower\s+older|old\s+lower|lower)\s+leaves?\b",
        text,
        re.IGNORECASE,
    )
    if older_lower_yellowing:
        return "yellowing of older lower leaves"
    return _find_alias(text, _SYMPTOMS)


def _extract_soil(text: str) -> str | None:
    soil = _find_alias(text, _SOIL_ALIASES)
    if soil:
        return f"{soil} soil"
    match = re.search(
        r"\b(?:my soil(?: type)? is|the soil is|soil is)\s+"
        r"([a-z][a-z -]{1,30}?)(?=[,;.!?]|$)",
        text,
        re.IGNORECASE,
    )
    return match.group(1).strip() if match else None


def extract_agricultural_entities(text: str) -> dict[str, str | None]:
    """Extract canonical crop, soil, age, pest, symptom, fertilizer, and irrigation entities."""
    return {
        "crop": _extract_crop(text),
        "soil_type": _extract_soil(text),
        "crop_age": _extract_crop_age(text),
        "pest": _find_alias(text, _PESTS),
        "disease_symptom": _extract_symptom(text),
        "irrigation_need": _find_alias(text, _IRRIGATION_NEEDS),
        "fertilizer": _find_alias(text, _FERTILIZERS),
    }


def classify_with_huggingface(
    text: str,
    candidate_labels: list[str],
) -> tuple[str, float] | None:
    """Use an optional Hugging Face zero-shot model when explicitly configured."""
    model_name = os.getenv("FARMSAATHI_INTENT_MODEL", "").strip()
    if not model_name:
        return None

    configured_model = getattr(classify_with_huggingface, "_model_name", None)
    if configured_model != model_name:
        setattr(classify_with_huggingface, "_classifier", None)
        setattr(classify_with_huggingface, "_unavailable_model", None)
        setattr(classify_with_huggingface, "_model_name", model_name)

    if getattr(classify_with_huggingface, "_unavailable_model", None) == model_name:
        return None

    try:
        classifier: Any = getattr(classify_with_huggingface, "_classifier", None)
        if classifier is None:
            from transformers import pipeline

            classifier = pipeline(
                "zero-shot-classification",
                model=model_name,
                model_kwargs={"local_files_only": True},
            )
            setattr(classify_with_huggingface, "_classifier", classifier)

        result = classifier(
            text,
            candidate_labels=candidate_labels,
            hypothesis_template="This farmer is asking about {}.",
            multi_label=False,
        )
        return str(result["labels"][0]), float(result["scores"][0])
    except Exception:
        setattr(classify_with_huggingface, "_unavailable_model", model_name)
        logger.warning(
            "Local Hugging Face intent model %r failed; "
            "falling back to the multilingual embedding classifier.",
            model_name,
            exc_info=True,
        )
        return None

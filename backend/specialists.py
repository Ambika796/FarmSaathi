"""Intent-specialist response shaping for agricultural and live-data routes."""

import json
from dataclasses import asdict, dataclass
from typing import Any

from live_data import (
    LiveDataResult,
    extract_mandi_entities,
    get_mandi_prices,
    get_scheme_information,
    get_weather,
)
from scheme_checker import (
    PORTAL_PMFBY,
    PORTAL_PM_KISAN,
    SCHEME_PMFBY,
    SCHEME_PM_KISAN,
    check_pmfby_eligibility,
    check_pm_kisan_eligibility,
    detect_scheme_name,
    extract_scheme_answers_from_text,
    format_scheme_response,
)


SUPPORTED_SPECIALISTS = {
    "crop_advisory",
    "crop_health",
    "pest_management",
    "soil_health",
    "irrigation",
    "fertilizer",
    "market_prices",
    "weather",
    "government_schemes",
}


@dataclass(frozen=True)
class SpecialistResponse:
    intent: str
    message: str
    source: str | None = None
    source_url: str | None = None
    live_data_status: str | None = None
    retrieved_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_LIMITATION = {
    "English": (
        "I do not have sufficiently relevant verified guidance for this question. "
        "Please share the crop, growth stage, location, and observed symptoms, or "
        "consult a local agricultural extension worker."
    ),
    "Hindi": (
        "इस प्रश्न के लिए मेरे पास पर्याप्त प्रासंगिक सत्यापित जानकारी नहीं है। "
        "कृपया फसल, विकास अवस्था, स्थान और लक्षण बताएँ या स्थानीय कृषि विस्तार "
        "कर्मचारी से सलाह लें।"
    ),
    "Marathi": (
        "या प्रश्नासाठी माझ्याकडे पुरेसे संबंधित पडताळलेले मार्गदर्शन नाही. "
        "कृपया पीक, वाढीची अवस्था, ठिकाण आणि दिसणारी लक्षणे सांगा किंवा स्थानिक "
        "कृषी विस्तार अधिकाऱ्यांचा सल्ला घ्या."
    ),
    "Kannada": (
        "ಈ ಪ್ರಶ್ನೆಗೆ ಸಾಕಷ್ಟು ಸಂಬಂಧಿತ ಪರಿಶೀಲಿತ ಮಾರ್ಗದರ್ಶನ ನನ್ನ ಬಳಿ ಇಲ್ಲ. "
        "ದಯವಿಟ್ಟು ಬೆಳೆ, ಬೆಳವಣಿಗೆಯ ಹಂತ, ಸ್ಥಳ ಮತ್ತು ಲಕ್ಷಣಗಳನ್ನು ತಿಳಿಸಿ ಅಥವಾ ಸ್ಥಳೀಯ "
        "ಕೃಷಿ ವಿಸ್ತರಣಾ ಕಾರ್ಯಕರ್ತರನ್ನು ಸಂಪರ್ಕಿಸಿ."
    ),
}

_LIVE_UNAVAILABLE = {
    "English": "I cannot verify current live data right now.",
    "Hindi": "मैं अभी वर्तमान लाइव जानकारी की पुष्टि नहीं कर सकता।",
    "Marathi": "मी सध्याच्या थेट माहितीची आत्ता पडताळणी करू शकत नाही.",
    "Kannada": "ಪ್ರಸ್ತುತ ನೇರ ಮಾಹಿತಿಯನ್ನು ಈಗ ಪರಿಶೀಲಿಸಲು ಸಾಧ್ಯವಾಗುತ್ತಿಲ್ಲ.",
}

_LIVE_LIMITATIONS = {
    "market_prices": {
        "English": "Live mandi data is unavailable or not configured. I will not guess prices; share a commodity, state, and market, or check the official mandi portal.",
        "Hindi": "लाइव मंडी डेटा उपलब्ध या कॉन्फ़िगर नहीं है। मैं भाव का अनुमान नहीं लगाऊँगा; फसल, राज्य और मंडी बताएँ या आधिकारिक मंडी पोर्टल देखें।",
        "Marathi": "थेट मंडी माहिती उपलब्ध किंवा कॉन्फिगर केलेली नाही. मी भावाचा अंदाज देणार नाही; पीक, राज्य आणि बाजार सांगा किंवा अधिकृत मंडी पोर्टल तपासा.",
        "Kannada": "ನೇರ ಮಾರುಕಟ್ಟೆ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ ಅಥವಾ ಸಂರಚಿಸಲಾಗಿಲ್ಲ. ಬೆಲೆಯನ್ನು ಊಹಿಸುವುದಿಲ್ಲ; ಬೆಳೆ, ರಾಜ್ಯ ಮತ್ತು ಮಾರುಕಟ್ಟೆಯನ್ನು ತಿಳಿಸಿ ಅಥವಾ ಅಧಿಕೃತ ಪೋರ್ಟಲ್ ನೋಡಿ.",
    },
    "weather": {
        "English": "A current forecast is unavailable or not configured. I will not guess weather conditions; provide field coordinates and check a current weather service.",
        "Hindi": "वर्तमान पूर्वानुमान उपलब्ध या कॉन्फ़िगर नहीं है। मैं मौसम का अनुमान नहीं लगाऊँगा; खेत के निर्देशांक दें और वर्तमान मौसम सेवा देखें।",
        "Marathi": "सध्याचा हवामान अंदाज उपलब्ध किंवा कॉन्फिगर केलेला नाही. मी हवामानाचा अंदाज लावणार नाही; शेताचे निर्देशांक द्या आणि अद्ययावत हवामान सेवा तपासा.",
        "Kannada": "ಪ್ರಸ್ತುತ ಮುನ್ಸೂಚನೆ ಲಭ್ಯವಿಲ್ಲ ಅಥವಾ ಸಂರಚಿಸಲಾಗಿಲ್ಲ. ಹವಾಮಾನವನ್ನು ಊಹಿಸುವುದಿಲ್ಲ; ಹೊಲದ ನಿರ್ದೇಶಾಂಕಗಳನ್ನು ನೀಡಿ ಮತ್ತು ಪ್ರಸ್ತುತ ಹವಾಮಾನ ಸೇವೆಯನ್ನು ಪರಿಶೀಲಿಸಿ.",
    },
}

_LIVE_HEADINGS = {
    "market_prices": {
        "English": "Official mandi records",
        "Hindi": "आधिकारिक मंडी रिकॉर्ड",
        "Marathi": "अधिकृत मंडी नोंदी",
        "Kannada": "ಅಧಿಕೃತ ಮಾರುಕಟ್ಟೆ ದಾಖಲೆಗಳು",
    },
    "weather": {
        "English": "Open-Meteo forecast",
        "Hindi": "Open-Meteo पूर्वानुमान",
        "Marathi": "Open-Meteo हवामान अंदाज",
        "Kannada": "Open-Meteo ಮುನ್ಸೂಚನೆ",
    },
}

_WEATHER_LOCATION_PROMPTS = {
    "English": "To provide accurate weather and irrigation advice, please share your village or district name.",
    "Hindi": "सटीक मौसम और सिंचाई सलाह के लिए, कृपया अपने गाँव या जिले का नाम बताएँ।",
    "Marathi": "अचूक हवामान आणि सिंचन सल्ला मिळवण्यासाठी, कृपया तुमच्या गावाचे किंवा जिल्ह्याचे नाव सांगा.",
    "Kannada": "ನಿಖರವಾದ ಹವಾಮಾನ ಮತ್ತು ನೀರಾವರಿ ಸಲಹೆಗಾಗಿ, ದಯವಿಟ್ಟು ನಿಮ್ಮ ಗ್ರಾಮ ಅಥವಾ ಜಿಲ್ಲೆಯ ಹೆಸರನ್ನು ತಿಳಿಸಿ.",
}


def generate_weather_irrigation_advice(
    weather_data: dict[str, Any],
    crop: str | None = None,
    soil_type: str | None = None,
    crop_age: str | None = None,
    language: str = "English",
) -> str:
    """Generate agronomic irrigation recommendations based on real weather data and crop profile."""
    if not isinstance(weather_data, dict):
        return ""

    current = weather_data.get("current") or weather_data.get("current_weather") or {}
    daily = weather_data.get("daily") or {}

    temp = current.get("temperature_2m", current.get("temperature"))
    humidity = current.get("relative_humidity_2m")
    precip_now = current.get("precipitation", 0.0)

    rain_probs = daily.get("precipitation_probability_max") or []
    precip_sums = daily.get("precipitation_sum") or []
    temp_maxes = daily.get("temperature_2m_max") or []

    max_rain_prob = max([p for p in rain_probs if isinstance(p, (int, float))], default=0)
    total_forecast_rain = sum([s for s in precip_sums if isinstance(s, (int, float))])
    max_forecast_temp = max([t for t in temp_maxes if isinstance(t, (int, float))], default=temp or 30.0)

    is_rainy_now = isinstance(precip_now, (int, float)) and precip_now > 0.5
    is_rain_expected = max_rain_prob >= 40 or total_forecast_rain >= 2.5
    is_hot_dry = (
        (isinstance(temp, (int, float)) and temp >= 32.0)
        or max_forecast_temp >= 33.0
        or (isinstance(humidity, (int, float)) and humidity <= 40)
    )

    crop_name = crop or "crop"
    soil_name = soil_type or "soil"
    age_str = f", {crop_age}" if crop_age else ""

    is_tomato = any(k in crop_name.lower() for k in ["tomato", "टमाटर", "टोमॅटो", "ಟೊಮ್ಯಾಟೊ"])
    is_black_soil = any(k in soil_name.lower() for k in ["black", "काळी", "काली", "ಕಪ್ಪು"])

    lang = language if language in ("English", "Hindi", "Marathi", "Kannada") else "English"

    if lang == "Hindi":
        crop_disp = "टमाटर" if is_tomato else crop_name
        soil_disp = "काली" if is_black_soil else soil_name
        if is_rainy_now or is_rain_expected:
            rec = (
                f"वर्षा की संभावना (अधिकतम {max_rain_prob}%, कुल {total_forecast_rain:.1f} मिमी) के कारण अभी सिंचाई स्थगित करें। "
                f"{soil_disp} मिट्टी में जलधारण क्षमता अधिक होती है, जिससे 20 दिन की युवा पौध में जलभराव और जड़ सड़न का खतरा बढ़ जाता है। "
                "खेत में जल निकासी नालियाँ खुली रखें।"
            )
        elif is_hot_dry:
            rec = (
                f"वर्तमान तापमान ({temp}°C) अधिक है। "
                f"{soil_disp} मिट्टी में 20 दिन की {crop_disp} फसल को सुबह या शाम के समय हल्की (ड्रिप) सिंचाई दें। "
                "भारी पानी भरने से बचें ताकि मिट्टी में हवा का संचार बना रहे।"
            )
        else:
            rec = (
                f"{soil_disp} मिट्टी की ऊपरी 2-3 इंच सतह की नमी जांचने के बाद ही आवश्यकतानुसार हल्की सिंचाई करें। "
                "जड़ों के पास नमी बनाए रखें, अधिक पानी न दें।"
            )
        advice = (
            f"\n\nसिंचाई सलाह ({crop_disp}{age_str}, {soil_disp} मिट्टी):\n"
            f"- मौसम स्थिति: तापमान {temp}°C, आर्द्रता {humidity}%, वर्षा {precip_now} मिमी (पूर्वानुमान अधिकतम बारिश संभावना {max_rain_prob}%)\n"
            f"- अनुशंसा: {rec}"
        )
    elif lang == "Marathi":
        crop_disp = "टोमॅटो" if is_tomato else crop_name
        soil_disp = "काळी" if is_black_soil else soil_name
        if is_rainy_now or is_rain_expected:
            rec = (
                f"पावसाची शक्यता (कमाल {max_rain_prob}%, एकूण {total_forecast_rain:.1f} मिमी) असल्याने सध्या सिंचन थांबवा. "
                f"{soil_disp} जमिनीत पाणी धरून ठेवण्याची क्षमता जास्त असल्याने 20 दिवसांच्या कोवळ्या रोपांमध्ये पाणी साचून मुळे कुजण्याचा धोका असतो. "
                "शेतातील पाण्याचा निचरा व्यवस्थित ठेवा."
            )
        elif is_hot_dry:
            rec = (
                f"सध्याचे तापमान ({temp}°C) जास्त आहे. "
                f"{soil_disp} जमिनीत 20 दिवसांच्या {crop_disp} पिकाला सकाळी किंवा संध्याकाळी हलके (ठिबक) पाणी द्या. "
                "जास्त पाणी साचू देऊ नका जेणेकरून मुळांना पुरेसा ऑक्सिजन मिळेल."
            )
        else:
            rec = (
                f"{soil_disp} जमिनीतील वरच्या 2-3 इंच थरातील ओलावा तपासूनच गरजेनुसार हलके पाणी द्या. "
                "वाफसा स्थिती राखा, अतिरिक्त पाणी देणे टाळा."
            )
        advice = (
            f"\n\nसिंचन सल्ला ({crop_disp}{age_str}, {soil_disp} जमीन):\n"
            f"- हवामान स्थिती: तापमान {temp}°C, आर्द्रता {humidity}%, पाऊस {precip_now} मिमी (पुढील अंदाज कमाल पाऊस शक्यता {max_rain_prob}%)\n"
            f"- शिफारस: {rec}"
        )
    elif lang == "Kannada":
        crop_disp = "ಟೊಮ್ಯಾಟೊ" if is_tomato else crop_name
        soil_disp = "ಕಪ್ಪು" if is_black_soil else soil_name
        if is_rainy_now or is_rain_expected:
            rec = (
                f"ಮಳೆಯ ಸಂಭವನೀಯತೆ (ಗರಿಷ್ಠ {max_rain_prob}%, ಒಟ್ಟು {total_forecast_rain:.1f} ಮಿಮೀ) ಇರುವುದರಿಂದ ಸದ್ಯಕ್ಕೆ ನೀರಾವರಿಯನ್ನು ಮುಂದೂಡಿ. "
                f"{soil_disp} ಮಣ್ಣು ತೇವಾಂಶವನ್ನು ಹೆಚ್ಚು ಹಿಡಿದಿಟ್ಟುಕೊಳ್ಳುವುದರಿಂದ 20 ದಿನದ ಎಳೆಯ ಸಸಿಗಳ ಬೇರು ಕೊಳೆತ ರೋಗಕ್ಕೆ ತುತ್ತಾಗಬಹುದು. "
                "ಹೊಲದಲ್ಲಿ ನೀರು ಸರಾಗವಾಗಿ ಹರಿದುಹೋಗಲು ಕಾಲುವೆಗಳನ್ನು ತೆರವುಗೊಳಿಸಿ."
            )
        elif is_hot_dry:
            rec = (
                f"ಪ್ರಸ್ತುತ ತಾಪಮಾನ ({temp}°C) ಹೆಚ್ಚಾಗಿದೆ. "
                f"{soil_disp} ಮಣ್ಣಿನಲ್ಲಿ 20 ದಿನದ {crop_disp} ಬೆಳೆಗೆ ಮುಂಜಾನೆ ಅಥವಾ ಸಂಜೆ ವೇಳೆ ಲಘು (ಹನಿ) ನೀರಾವರಿ ನೀಡಿ. "
                "ಅತಿಯಾಗಿ ನೀರು ನಿಲ್ಲದಂತೆ ಎಚ್ಚರವಹಿಸಿ."
            )
        else:
            rec = (
                f"{soil_disp} ಮಣ್ಣಿನ ಮೇಲಿನ 2-3 ಇಂಚು ತೇವಾಂಶವನ್ನು ಪರೀಕ್ಷಿಸಿ ಅಗತ್ಯವಿದ್ದಲ್ಲಿ ಮಾತ್ರ ಲಘು ನೀರು ಹಾಯಿಸಿ. "
                "ಬೇರುಗಳ ವಲಯದಲ್ಲಿ ತೇವಾಂಶ ಸಮತೋಲನದಲ್ಲಿರಲಿ."
            )
        advice = (
            f"\n\nನೀರಾವರಿ ಸಲಹೆ ({crop_disp}{age_str}, {soil_disp} ಮಣ್ಣು):\n"
            f"- ಹವಾಮಾನ ಸ್ಥಿತಿ: ತಾಪಮಾನ {temp}°C, ತೇವಾಂಶ {humidity}%, ಮಳೆ {precip_now} ಮಿಮೀ (ಮುನ್ಸೂಚನೆ ಮಳೆ ಸಂಭವನೀಯತೆ {max_rain_prob}%)\n"
            f"- ಶಿಫಾರಸು: {rec}"
        )
    else:  # English
        crop_disp = crop_name.title()
        soil_disp = soil_type.title() if soil_type else "Field Soil"
        if is_rainy_now or is_rain_expected:
            rec = (
                f"Postpone irrigation due to expected rainfall (Max probability {max_rain_prob}%, total forecast {total_forecast_rain:.1f} mm). "
                f"{soil_disp} has high water retention and poor drainage when saturated; "
                f"20-day-old young {crop_disp.lower()} seedlings are vulnerable to waterlogging, damping-off, and root rot. "
                "Ensure field drainage furrows are clear to prevent standing water."
            )
        elif is_hot_dry:
            rec = (
                f"Temperatures are warm ({temp}°C). Provide light, targeted irrigation (preferably drip) "
                f"during early morning or late evening for your 20-day-old {crop_disp.lower()} crop. "
                f"Avoid heavy flood irrigation in {soil_disp.lower()} to prevent soil compaction and root suffocation."
            )
        else:
            rec = (
                f"Check the top 2 inches of {soil_disp.lower()} before applying water. "
                f"Because black soil retains subsoil moisture, irrigate lightly only if the root zone feels dry."
            )
        advice = (
            f"\n\nIrrigation Guidance for {crop_disp} ({crop_age or 'vegetative stage'}, {soil_disp}):\n"
            f"- Weather Conditions: Temperature {temp}°C, Humidity {humidity}%, Precipitation {precip_now}mm (Forecast Rain Probability: {max_rain_prob}%)\n"
            f"- Recommendation: {rec}"
        )

    return advice


def _language(language: str) -> str:
    return language if language in _LIMITATION else "English"


def _format_live_data(result: LiveDataResult, language: str) -> str:
    if not result.data:
        return _LIVE_UNAVAILABLE[_language(language)]
    if isinstance(result.data, list):
        rendered = json.dumps(result.data, ensure_ascii=False, indent=2)
    else:
        details = result.data.get("current") or result.data.get("current_weather")
        if isinstance(details, dict) and isinstance(result.data.get("daily"), dict):
            rendered = json.dumps(
                {"current": details, "daily": result.data["daily"]},
                ensure_ascii=False,
                indent=2,
            )
        elif isinstance(details, dict):
            rendered = json.dumps(details, ensure_ascii=False, indent=2)
        else:
            rendered = json.dumps(result.data, ensure_ascii=False, indent=2)
    return f"{_LIVE_UNAVAILABLE[_language(language)]}\n{rendered}" if result.status != "success" else rendered


async def route_specialist(
    intent: str,
    language: str,
    draft_answer: str,
    evidence: list[dict[str, Any]],
    request_context: dict[str, Any] | None = None,
) -> SpecialistResponse:
    context = request_context or {}
    language = _language(language)
    if intent not in SUPPORTED_SPECIALISTS:
        return SpecialistResponse(intent=intent, message=draft_answer)

    if intent == "market_prices":
        commodity = context.get("commodity") or context.get("crop")
        state = context.get("state")
        market = context.get("market")
        if not commodity or not (state and market):
            q_comm, q_state, q_market = extract_mandi_entities(context.get("query"))
            commodity = commodity or q_comm
            state = state or q_state
            market = market or q_market
        result = await get_mandi_prices(
            commodity,
            state=state,
            market=market,
        )
        if result.status == "success":
            heading = _LIVE_HEADINGS["market_prices"][language]
            message = f"{heading} ({result.retrieved_at} UTC):\n{_format_live_data(result, language)}"
        else:
            message = _LIVE_LIMITATIONS["market_prices"][language]
        return SpecialistResponse(
            intent=intent,
            message=message,
            source=result.source,
            source_url=result.source_url,
            live_data_status=result.status,
            retrieved_at=result.retrieved_at,
        )

    if intent == "weather":
        crop = context.get("crop")
        soil_type = context.get("soil_type")
        crop_age = context.get("crop_age")
        location = context.get("location")
        latitude = context.get("latitude")
        longitude = context.get("longitude")

        result = await get_weather(
            latitude,
            longitude,
            location=location,
        )
        if result.status == "success":
            heading = _LIVE_HEADINGS["weather"][language]
            base_weather = f"{heading} ({result.retrieved_at} UTC):\n{_format_live_data(result, language)}"
            if crop or soil_type or crop_age:
                irrigation_advice = generate_weather_irrigation_advice(
                    result.data,
                    crop=crop,
                    soil_type=soil_type,
                    crop_age=crop_age,
                    language=language,
                )
                message = f"{base_weather}{irrigation_advice}"
            else:
                message = base_weather
        elif result.status == "location_required":
            message = _WEATHER_LOCATION_PROMPTS[language]
        else:
            message = _LIVE_LIMITATIONS["weather"][language]
        return SpecialistResponse(
            intent=intent,
            message=message,
            source=result.source,
            source_url=result.source_url,
            live_data_status=result.status,
            retrieved_at=result.retrieved_at,
        )

    if intent == "government_schemes":
        query_text = str(context.get("query") or "")
        detected_scheme = context.get("active_scheme") or detect_scheme_name(query_text)
        if not detected_scheme:
            lower_q = query_text.casefold()
            if any(k in lower_q for k in ["crop", "insurance", "bima", "विमा", "बीमा", "ವಿಮೆ", "pmfby"]):
                detected_scheme = SCHEME_PMFBY
            elif any(k in lower_q for k in ["land", "acre", "tax", "govt", "job", "pension", "doctor", "kisan", "किसान", "जमीन", "शेती", "टॅक्स"]):
                detected_scheme = SCHEME_PM_KISAN

        # Rule-based preliminary pre-checker for PM-KISAN
        if detected_scheme == SCHEME_PM_KISAN:
            extracted_answers = extract_scheme_answers_from_text(query_text, SCHEME_PM_KISAN)
            merged_answers = {**(context.get("scheme_answers") or {}), **extracted_answers}
            check_result = check_pm_kisan_eligibility(merged_answers, language=language)
            message = format_scheme_response(check_result, language=language)
            return SpecialistResponse(
                intent=intent,
                message=message,
                source="PM-KISAN Operational Guidelines",
                source_url=PORTAL_PM_KISAN,
                live_data_status="preliminary_check",
            )

        # Rule-based preliminary pre-checker for PMFBY
        if detected_scheme == SCHEME_PMFBY:
            extracted_answers = extract_scheme_answers_from_text(query_text, SCHEME_PMFBY)
            if context.get("crop") and "crop" not in extracted_answers:
                extracted_answers["crop"] = context.get("crop")
            merged_answers = {**(context.get("scheme_answers") or {}), **extracted_answers}
            check_result = check_pmfby_eligibility(merged_answers, language=language)
            message = format_scheme_response(check_result, language=language)
            return SpecialistResponse(
                intent=intent,
                message=message,
                source="PMFBY Operational Guidelines",
                source_url=PORTAL_PMFBY,
                live_data_status="preliminary_check",
            )

        result = await get_scheme_information(query_text)
        if result.status == "success":
            message = (
                f"Configured scheme information ({result.retrieved_at} UTC):\n"
                f"{_format_live_data(result, language)}"
            )
            return SpecialistResponse(
                intent=intent,
                message=message,
                source=result.source,
                source_url=result.source_url,
                live_data_status=result.status,
                retrieved_at=result.retrieved_at,
            )
        if evidence:
            current_note = {
                "English": "Current eligibility and benefits were not verified by a live service.",
                "Hindi": "वर्तमान पात्रता और लाभ की लाइव सेवा से पुष्टि नहीं हुई है।",
                "Marathi": "सध्याची पात्रता आणि लाभ थेट सेवेद्वारे पडताळलेले नाहीत.",
                "Kannada": "ಪ್ರಸ್ತುತ ಅರ್ಹತೆ ಮತ್ತು ಪ್ರಯೋಜನಗಳನ್ನು ನೇರ ಸೇವೆಯಿಂದ ಪರಿಶೀಲಿಸಲಾಗಿಲ್ಲ.",
            }
            return SpecialistResponse(
                intent=intent,
                message=f"{draft_answer}\n\n{current_note[language]}",
                source=evidence[0].get("source"),
                source_url=evidence[0].get("source_url"),
                live_data_status=result.status,
            )
        return SpecialistResponse(
            intent=intent,
            message=f"{_LIMITATION[language]} {_LIVE_UNAVAILABLE[language]}",
            live_data_status=result.status,
        )

    if evidence:
        return SpecialistResponse(
            intent=intent,
            message=draft_answer,
            source=evidence[0].get("source"),
            source_url=evidence[0].get("source_url"),
        )
    return SpecialistResponse(
        intent=intent,
        message=_LIMITATION[language],
    )

"""Optional, server-side adapters for official agricultural data sources."""

import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
import httpx

# Ensure environment variables from backend/.env are loaded when live_data is imported
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

logger = logging.getLogger(__name__)
REQUEST_TIMEOUT_SECONDS = 10.0
DEFAULT_REQUEST_HEADERS = {
    "User-Agent": "FarmSaathi/1.0 (Smart Farming Assistant; https://data.gov.in)",
    "Accept": "application/json, text/plain, */*",
}


@dataclass(frozen=True)
class LiveDataResult:
    status: str
    data: dict[str, Any] | list[Any] | None = None
    source: str | None = None
    source_url: str | None = None
    retrieved_at: str | None = None
    message: str | None = None


def _configured_https_url(variable: str, allowed_suffixes: tuple[str, ...]) -> str | None:
    url = os.getenv(variable, "").strip()
    if not url:
        return None
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    if (
        parsed.scheme != "https"
        or not hostname
        or not any(
            hostname == suffix.lstrip(".")
            or hostname.endswith(f".{suffix.lstrip('.')}")
            for suffix in allowed_suffixes
        )
        or parsed.username
        or parsed.password
        or parsed.query
    ):
        logger.warning("Ignoring invalid or non-official URL in %s.", variable)
        return None
    return url


async def _request_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any] | list[Any] | None:
    merged_headers = dict(DEFAULT_REQUEST_HEADERS)
    if headers:
        merged_headers.update(headers)

    async def request(active_client: httpx.AsyncClient):
        response = await active_client.get(url, params=params, headers=merged_headers)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, (dict, list)):
            raise ValueError("The configured data service returned invalid JSON.")
        return payload

    try:
        if client is not None:
            return await request(client)
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as active_client:
            return await request(active_client)
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("Live data request failed (%s).", type(error).__name__)
        return None


def _retrieved_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_COMMODITY_NORMALIZATION = {
    "cotton": "Cotton",
    "कपास": "Cotton",
    "कापूस": "Cotton",
    "कापसाचा": "Cotton",
    "कापसाचे": "Cotton",
    "हत्ती": "Cotton",
    "wheat": "Wheat",
    "गेहूँ": "Wheat",
    "गेहू": "Wheat",
    "गहू": "Wheat",
    "गव्हाचा": "Wheat",
    "गव्हाचे": "Wheat",
    "गोधी": "Wheat",
    "tomato": "Tomato",
    "टमाटर": "Tomato",
    "टोमॅटो": "Tomato",
    "टोमॅटोचा": "Tomato",
    "onion": "Onion",
    "प्याज": "Onion",
    "कांदा": "Onion",
    "कांद्याचा": "Onion",
    "potato": "Potato",
    "आलू": "Potato",
    "बटाटा": "Potato",
    "बटाट्याचा": "Potato",
    "soybean": "Soyabean",
    "soyabean": "Soyabean",
    "सोयाबीन": "Soyabean",
    "maize": "Maize",
    "corn": "Maize",
    "मक्का": "Maize",
    "मका": "Maize",
    "sugarcane": "Sugarcane",
    "गन्ना": "Sugarcane",
    "ऊस": "Sugarcane",
    "उसाचा": "Sugarcane",
    "groundnut": "Groundnut",
    "peanut": "Groundnut",
    "मूंगफली": "Groundnut",
    "भुईमूग": "Groundnut",
    "banana": "Banana",
    "केला": "Banana",
    "केळी": "Banana",
}

_INDIAN_STATES = {
    "andhra pradesh": "Andhra Pradesh",
    "आंध्र प्रदेश": "Andhra Pradesh",
    "assam": "Assam",
    "असम": "Assam",
    "bihar": "Bihar",
    "बिहार": "Bihar",
    "chhattisgarh": "Chhattisgarh",
    "छत्तीसगढ़": "Chhattisgarh",
    "goa": "Goa",
    "गोवा": "Goa",
    "gujarat": "Gujarat",
    "गुजरात": "Gujarat",
    "haryana": "Haryana",
    "हरियाणा": "Haryana",
    "himachal pradesh": "Himachal Pradesh",
    "हिमाचल प्रदेश": "Himachal Pradesh",
    "jharkhand": "Jharkhand",
    "झारखंड": "Jharkhand",
    "karnataka": "Karnataka",
    "कर्नाटक": "Karnataka",
    "kerala": "Kerala",
    "केरल": "Kerala",
    "madhya pradesh": "Madhya Pradesh",
    "मध्य प्रदेश": "Madhya Pradesh",
    "maharashtra": "Maharashtra",
    "महाराष्ट्र": "Maharashtra",
    "महाराष्ट्रात": "Maharashtra",
    "punjab": "Punjab",
    "पंजाब": "Punjab",
    "rajasthan": "Rajasthan",
    "राजस्थान": "Rajasthan",
    "tamil nadu": "Tamil Nadu",
    "तमिलनाडु": "Tamil Nadu",
    "telangana": "Telangana",
    "तेलंगाना": "Telangana",
    "uttar pradesh": "Uttar Pradesh",
    "उत्तर प्रदेश": "Uttar Pradesh",
    "uttarakhand": "Uttarakhand",
    "उत्तराखंड": "Uttarakhand",
    "west bengal": "West Bengal",
    "पश्चिम बंगाल": "West Bengal",
}

_KNOWN_MARKETS = {
    "solapur": "Solapur",
    "सोलापुर": "Solapur",
    "सोलापूर": "Solapur",
    "सोलापुरात": "Solapur",
    "pune": "Pune",
    "पुणे": "Pune",
    "पुण्यात": "Pune",
    "nagpur": "Nagpur",
    "नागपुर": "Nagpur",
    "नागपूर": "Nagpur",
    "nashik": "Nashik",
    "nasik": "Nashik",
    "नाशिक": "Nashik",
    "mumbai": "Mumbai",
    "मुंबई": "Mumbai",
    "kolhapur": "Kolhapur",
    "कोल्हापुर": "Kolhapur",
    "कोल्हापूर": "Kolhapur",
    "baramati": "Baramati",
    "बारामती": "Baramati",
    "sangli": "Sangli",
    "सांगली": "Sangli",
    "satara": "Satara",
    "सातारा": "Satara",
    "latur": "Latur",
    "लातूर": "Latur",
    "akola": "Akola",
    "अकोला": "Akola",
    "rajkot": "Rajkot",
    "राजकोट": "Rajkot",
    "surat": "Surat",
    "सूरत": "Surat",
    "ahmedabad": "Ahmedabad",
    "अहमदाबाद": "Ahmedabad",
    "indore": "Indore",
    "इंदौर": "Indore",
    "bhopal": "Bhopal",
    "भोपाल": "Bhopal",
    "jaipur": "Jaipur",
    "जयपुर": "Jaipur",
    "kota": "Kota",
    "कोटा": "Kota",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hubli": "Hubli",
    "hubballi": "Hubballi",
    "belagavi": "Belagavi",
}

_PREPOSITIONS_RE = r"^(?:in|at|near|for|from|to|into|on|around)\s+"


def normalize_commodity(commodity: str | None) -> str | None:
    if not isinstance(commodity, str):
        return None
    cleaned = commodity.strip()
    if not cleaned:
        return None
    return _COMMODITY_NORMALIZATION.get(cleaned.casefold(), cleaned.title())


def extract_mandi_entities(text: str | None) -> tuple[str | None, str | None, str | None]:
    if not isinstance(text, str) or not text.strip():
        return (None, None, None)

    cleaned = text.strip()

    # 1. Commodity extraction
    extracted_commodity = None
    for alias, canonical in sorted(_COMMODITY_NORMALIZATION.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", cleaned, re.IGNORECASE):
            extracted_commodity = canonical
            break

    # 2. Location (State & Market) extraction
    extracted_state = None
    extracted_market = None

    # Check for "<Market>, <State>" pair (allowing optional prepositions)
    pair_match = re.search(
        r"(?:(?:in|at|near|for|around)\s+)?([A-Za-zऀ-ॿ]+(?:\s+[A-Za-zऀ-ॿ]+)?)\s*,\s*([A-Za-zऀ-ॿ]+(?:\s+[A-Za-zऀ-ॿ]+)?)",
        cleaned,
        re.IGNORECASE,
    )
    if pair_match:
        cand_market = re.sub(_PREPOSITIONS_RE, "", pair_match.group(1).strip(), flags=re.IGNORECASE).strip()
        cand_state = pair_match.group(2).strip()
        if cand_state.casefold() in _INDIAN_STATES:
            extracted_state = _INDIAN_STATES[cand_state.casefold()]
            extracted_market = _KNOWN_MARKETS.get(cand_market.casefold(), cand_market.title())

    # If no state yet, check if any state appears in text
    if not extracted_state:
        for state_alias, state_canonical in sorted(_INDIAN_STATES.items(), key=lambda x: len(x[0]), reverse=True):
            if re.search(r"(?<!\w)" + re.escape(state_alias) + r"(?!\w)", cleaned, re.IGNORECASE):
                extracted_state = state_canonical
                break

    # If no market yet, check if any known market appears in text
    if not extracted_market:
        for market_alias, market_canonical in sorted(_KNOWN_MARKETS.items(), key=lambda x: len(x[0]), reverse=True):
            if re.search(r"(?<!\w)" + re.escape(market_alias) + r"(?!\w)", cleaned, re.IGNORECASE):
                if market_canonical != extracted_state:
                    extracted_market = market_canonical
                    break

    # If market matches state, unset market
    if extracted_market and extracted_market == extracted_state:
        extracted_market = None

    return (extracted_commodity, extracted_state, extracted_market)


DEFAULT_MANDI_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"


def _resolve_mandi_api_url() -> str | None:
    """Resolve data.gov.in mandi API URL using FARMSAATHI_MANDI_API_URL or resource ID."""
    raw_url = os.getenv("FARMSAATHI_MANDI_API_URL")
    if raw_url is not None:
        if not raw_url.strip():
            return None
        return _configured_https_url("FARMSAATHI_MANDI_API_URL", ("data.gov.in",))

    resource_id = os.getenv("FARMSAATHI_MANDI_RESOURCE_ID", DEFAULT_MANDI_RESOURCE_ID).strip()
    if resource_id and re.match(r"^[0-9a-fA-F-]+$", resource_id):
        return f"https://api.data.gov.in/resource/{resource_id}"
    return None


def _validate_price_field(val: Any) -> str | None:
    """Validate that price is a positive number or numeric string."""
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        num = float(s)
        if num > 0:
            return str(int(num)) if num.is_integer() else f"{num:.2f}"
    except (ValueError, TypeError):
        return None
    return None


def validate_mandi_records(records: list[Any]) -> list[dict[str, Any]]:
    """Validate raw data.gov.in AGMARKNET daily records and ensure price and market fields are present."""
    validated: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        commodity = str(rec.get("commodity") or "").strip()
        market = str(rec.get("market") or "").strip()
        state = str(rec.get("state") or "").strip()
        district = str(rec.get("district") or "").strip()
        variety = str(rec.get("variety") or "").strip()
        arrival_date = str(rec.get("arrival_date") or rec.get("date") or "").strip()

        min_price = _validate_price_field(rec.get("min_price"))
        max_price = _validate_price_field(rec.get("max_price"))
        modal_price = _validate_price_field(rec.get("modal_price"))

        # Must have commodity and at least one valid price field
        if not commodity:
            continue
        if not (min_price or max_price or modal_price):
            continue

        validated.append({
            "state": state,
            "district": district,
            "market": market or district or (f"{state} Market" if state else "Mandi"),
            "commodity": commodity,
            "variety": variety or "Other",
            "arrival_date": arrival_date,
            "min_price": min_price or modal_price or "N/A",
            "max_price": max_price or modal_price or "N/A",
            "modal_price": modal_price or max_price or min_price,
        })
    return validated


async def get_mandi_prices(
    commodity: str | None,
    *,
    state: str | None = None,
    district: str | None = None,
    market: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> LiveDataResult:
    url = _resolve_mandi_api_url()
    api_key = os.getenv("FARMSAATHI_MANDI_API_KEY", "").strip()
    if not url or not api_key:
        return LiveDataResult(
            status="unconfigured",
            message="Configure the official data.gov.in endpoint and API key.",
        )
    commodity = commodity.strip() if isinstance(commodity, str) else None
    if not commodity:
        return LiveDataResult(
            status="invalid_request",
            message="A commodity is required to look up mandi prices.",
        )

    normalized_commodity = normalize_commodity(commodity) or commodity

    params = {
        "api-key": api_key,
        "format": "json",
        "limit": 10,
        "filters[commodity]": normalized_commodity,
    }
    normalized_market = None
    if isinstance(state, str) and state.strip():
        normalized_state = _INDIAN_STATES.get(state.strip().casefold(), state.strip())
        params["filters[state]"] = normalized_state
    if isinstance(district, str) and district.strip():
        params["filters[district]"] = district.strip()
    if isinstance(market, str) and market.strip():
        normalized_market = _KNOWN_MARKETS.get(market.strip().casefold(), market.strip())
        params["filters[market]"] = normalized_market
    payload = await _request_json(url, params=params, client=client)
    records = payload.get("records") if isinstance(payload, dict) and isinstance(payload.get("records"), list) else None

    # If querying by market returned no records and no explicit district filter was supplied,
    # fall back to district query (AGMARKNET data lists Solapur and similar regions under 'district' with local APMC yard names)
    if not records and normalized_market and "filters[district]" not in params:
        fallback_params = dict(params)
        fallback_params.pop("filters[market]", None)
        fallback_params["filters[district]"] = normalized_market
        fallback_payload = await _request_json(url, params=fallback_params, client=client)
        if isinstance(fallback_payload, dict) and isinstance(fallback_payload.get("records"), list) and fallback_payload["records"]:
            payload = fallback_payload
            records = fallback_payload["records"]

    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        return LiveDataResult(
            status="unavailable",
            message="The configured mandi service returned no usable records.",
        )
    records = payload["records"]
    if not records:
        return LiveDataResult(
            status="unavailable",
            message="No mandi records matched the requested filters.",
        )

    validated = validate_mandi_records(records)
    if not validated:
        return LiveDataResult(
            status="unavailable",
            message="The mandi service returned records with invalid or missing price data.",
        )

    return LiveDataResult(
        status="success",
        data=validated,
        source="Configured data.gov.in mandi data",
        source_url="https://data.gov.in/",
        retrieved_at=_retrieved_at(),
    )


DEFAULT_WEATHER_API_URL = "https://api.open-meteo.com/v1/forecast"

_KNOWN_DISTRICT_COORDINATES: dict[str, tuple[float, float]] = {
    "solapur": (17.6599, 75.9064),
    "सोलापुर": (17.6599, 75.9064),
    "सोलापूर": (17.6599, 75.9064),
    "baramati": (18.1517, 74.5770),
    "बारामती": (18.1517, 74.5770),
    "pune": (18.5204, 73.8567),
    "पुणे": (18.5204, 73.8567),
    "nashik": (19.9975, 73.7898),
    "nasik": (19.9975, 73.7898),
    "नाशिक": (19.9975, 73.7898),
    "nagpur": (21.1458, 79.0882),
    "नागपुर": (21.1458, 79.0882),
    "नागपूर": (21.1458, 79.0882),
    "kolhapur": (16.7050, 74.2433),
    "कोल्हापूर": (16.7050, 74.2433),
    "sangli": (16.8524, 74.5815),
    "सांगली": (16.8524, 74.5815),
    "satara": (17.6805, 73.9997),
    "सातारा": (17.6805, 73.9997),
    "ahmednagar": (19.0952, 74.7496),
    "अहमदनगर": (19.0952, 74.7496),
    "aurangabad": (19.8762, 75.3433),
    "औरंगाबाद": (19.8762, 75.3433),
    "latur": (18.4088, 76.5604),
    "लातूर": (18.4088, 76.5604),
    "akola": (20.7002, 77.0082),
    "अकोला": (20.7002, 77.0082),
    "amravati": (20.9374, 77.7796),
    "अमरावती": (20.9374, 77.7796),
    "jalgaon": (21.0077, 75.5626),
    "जळगाव": (21.0077, 75.5626),
    "nanded": (19.1383, 77.3210),
    "नांदेड": (19.1383, 77.3210),
    "belagavi": (15.8497, 74.4977),
    "belgaum": (15.8497, 74.4977),
    "ಬೆಳಗಾವಿ": (15.8497, 74.4977),
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "ಬೆಂಗಳೂರು": (12.9716, 77.5946),
    "dharwad": (15.4589, 75.0078),
    "ಧಾರವಾಡ": (15.4589, 75.0078),
    "hubli": (15.3647, 75.1240),
    "ಹುಬ್ಬಳ್ಳಿ": (15.3647, 75.1240),
    "mysuru": (12.2958, 76.6394),
    "ಮೈಸೂರು": (12.2958, 76.6394),
    "mumbai": (19.0760, 72.8777),
    "मुंबई": (19.0760, 72.8777),
    "indore": (22.7196, 75.8577),
    "इंदौर": (22.7196, 75.8577),
    "bhopal": (23.2599, 77.4126),
    "भोपाल": (23.2599, 77.4126),
    "jaipur": (26.9124, 75.7873),
    "जयपुर": (26.9124, 75.7873),
    "rajkot": (22.3039, 70.8022),
    "राजकोट": (22.3039, 70.8022),
    "surat": (21.1702, 72.8311),
    "सूरत": (21.1702, 72.8311),
}


def _resolve_weather_api_url() -> str | None:
    """Resolve Open-Meteo forecast API URL from environment variable."""
    return _configured_https_url("FARMSAATHI_WEATHER_API_URL", ("open-meteo.com",))


async def get_city_coordinates(
    location: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[float, float] | None:
    """Resolve a place name using Open-Meteo geocoding with local fallback."""
    location = location.strip()
    if len(location) < 2:
        return None

    # Try Open-Meteo Geocoding API first
    payload = await _request_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={
            "name": location,
            "count": 10,
            "language": "en",
            "format": "json",
        },
        client=client,
    )

    if isinstance(payload, dict):
        results = payload.get("results")
        if isinstance(results, list):
            candidates = [
                item for item in results
                if isinstance(item, dict)
                and isinstance(item.get("latitude"), (int, float))
                and isinstance(item.get("longitude"), (int, float))
            ]
            if candidates:
                selected = next(
                    (item for item in candidates if item.get("country_code") == "IN"),
                    candidates[0],
                )
                return float(selected["latitude"]), float(selected["longitude"])

    # Fallback for offline / sandboxed test environments
    loc_clean = location.casefold().strip(" .,!?:;")
    for alias, coords in _KNOWN_DISTRICT_COORDINATES.items():
        if alias in loc_clean or re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", loc_clean):
            return coords

    return None


async def get_weather(
    latitude: float | None,
    longitude: float | None,
    *,
    location: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> LiveDataResult:
    url = _resolve_weather_api_url()
    if not url:
        return LiveDataResult(
            status="unconfigured",
            message="Configure the Open-Meteo forecast endpoint to enable live weather.",
        )
    if latitude is None or longitude is None:
        if location and location.strip():
            coordinates = await get_city_coordinates(location, client=client)
            if coordinates is not None:
                latitude, longitude = coordinates

    if latitude is None or longitude is None:
        return LiveDataResult(
            status="location_required",
            message="A valid location or field latitude and longitude are required.",
        )

    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return LiveDataResult(
            status="invalid_request",
            message="Latitude must be between -90 and 90 and longitude between -180 and 180.",
        )

    payload = await _request_json(
        url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code",
            "daily": (
                "temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max,precipitation_sum"
            ),
            "forecast_days": 3,
            "timezone": "auto",
        },
        client=client,
    )
    if not isinstance(payload, dict) or not isinstance(
        payload.get("current") or payload.get("current_weather"), dict
    ):
        return LiveDataResult(
            status="unavailable",
            message="The configured weather service returned no current conditions.",
        )
    return LiveDataResult(
        status="success",
        data=payload,
        source="Open-Meteo",
        source_url="https://open-meteo.com/",
        retrieved_at=_retrieved_at(),
    )


async def get_scheme_information(
    query: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> LiveDataResult:
    url = _configured_https_url(
        "FARMSAATHI_SCHEMES_API_URL",
        (".gov.in", ".nic.in"),
    )
    api_key = os.getenv("FARMSAATHI_SCHEMES_API_KEY", "").strip()
    if not url or not api_key:
        return LiveDataResult(
            status="unconfigured",
            message=(
                "No official scheme API is configured; current eligibility "
                "and benefits cannot be verified."
            ),
        )
    payload = await _request_json(
        url,
        params={"q": query},
        headers={"Authorization": f"Bearer {api_key}"},
        client=client,
    )
    if not isinstance(payload, (dict, list)) or not payload:
        return LiveDataResult(
            status="unavailable",
            message="The configured scheme service returned no usable information.",
        )
    return LiveDataResult(
        status="success",
        data=payload,
        source="Configured government scheme API",
        source_url=url,
        retrieved_at=_retrieved_at(),
    )

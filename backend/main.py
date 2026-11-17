from importlib import import_module
from contextlib import asynccontextmanager
import logging
import re
import sqlite3
from typing import Any
import uuid
from agricultural_nlp import (
    classify_with_huggingface,
    detect_language,
    extract_agricultural_entities,
    is_crop_age_only,
    normalize_language,
)
from local_language import get_local_message
from feedback_routes import router as feedback_router
from session_routes import router as session_router, verify_session_credentials
from voice_routes import router as voice_router
from admin_routes import router as admin_router
import os
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from database_paths import configured_document_database_path
from pathlib import Path
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()
USE_MOCK_AI = os.getenv("USE_MOCK_AI", "true").strip().lower() == "true"
ENABLE_DOCUMENT_RETRIEVAL = os.getenv("FARMSAATHI_DOCUMENT_RETRIEVAL", "false").strip().lower() == "true"
document_retriever = None
try:
    document_db_path = configured_document_database_path(
        ENABLE_DOCUMENT_RETRIEVAL,
        os.getenv("FARMSAATHI_DOCUMENT_DB_PATH"),
    )
except (FileNotFoundError, ValueError) as error:
    raise RuntimeError(str(error)) from error


import numpy as np

class MockSentenceTransformer:
    is_mock = True

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, *args, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
            is_single = True
        else:
            is_single = False

        embeddings = []
        for text in texts:
            h = abs(hash(text))
            rng = np.random.default_rng(h % (2**31))
            vec = rng.standard_normal(384).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-9
            embeddings.append(vec)

        arr = np.array(embeddings, dtype=np.float32)
        return arr[0] if is_single else arr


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


if USE_MOCK_AI:
    SentenceTransformer = MockSentenceTransformer
    util = MockUtil
else:
    try:
        sentence_transformers = import_module("sentence_transformers")
        SentenceTransformer = sentence_transformers.SentenceTransformer
        util = sentence_transformers.util
    except (ImportError, OSError):
        SentenceTransformer = MockSentenceTransformer
        util = MockUtil


DocumentRetriever = None
from knowledge_base import (
    build_retrieval_chain,
    build_knowledge_embeddings,
)
from conversation_store import ConversationStore, INITIAL_STATE, MAX_IDENTIFIER_LENGTH
from security import (
    validate_and_clean_question,
    validate_identifier,
    ws_connect_rate_limiter,
    ws_message_rate_limiter,
)
from quality_scoring import enqueue_review, score_response
from scheme_checker import detect_scheme_name, extract_scheme_answers_from_text
from specialists import route_specialist


def clean_memory_value(text, field):
    text = re.sub(r"\s+", " ", text.strip())

    prefixes = {
        "crop": [
            r"^my\s+crop\s+is\s+",
            r"^the\s+crop\s+is\s+",
            r"^crop\s+is\s+",
            r"^i\s+am\s+growing\s+",
            r"^i\s+grow\s+",
        ],
        "soil_type": [
            r"^my\s+soil\s+is\s+",
            r"^the\s+soil\s+is\s+",
            r"^soil\s+is\s+",
            r"^my\s+soil\s+type\s+is\s+",
        ],
    }

    for prefix in prefixes.get(field, []):
        text = re.sub(prefix, "", text, flags=re.IGNORECASE)

    if field == "crop":
        text = re.sub(
            r"\s+(?:in|on|with|under)\s+(?:.*?\bsoil\b|sandy\b|clay\b|loamy\b|alluvial\b).*$",
            "",
            text,
            flags=re.IGNORECASE,
        )

    return text.strip(" .,!?:;")


def repair_age_shaped_crop(memory, session_id, conversation_id):
    """Restore prior crop and specific symptoms from messages after older buggy saves."""
    stored_crop = memory.get("crop")
    if not isinstance(stored_crop, str) or not is_crop_age_only(stored_crop):
        return

    recovered_crop = None
    if conversation_store:
        try:
            messages = conversation_store.get_messages(session_id, conversation_id)
        except (OSError, sqlite3.Error, ValueError):
            logger.exception(
                "Could not read conversation history to repair an age-shaped crop value."
            )
        else:
            for message in messages:
                if message["role"] != "user":
                    continue
                entities = extract_agricultural_entities(message["content"])
                if entities["crop"] and not is_crop_age_only(entities["crop"]):
                    recovered_crop = clean_memory_value(entities["crop"], "crop")
                if entities["disease_symptom"]:
                    memory["disease_symptom"] = entities["disease_symptom"]

    memory["crop"] = recovered_crop
    logger.warning("Repaired an age-shaped crop value from conversation history.")


@asynccontextmanager
async def lifespan(_app):
    yield
    if document_retriever is not None:
        document_retriever.close()


app = FastAPI(title="FarmSaathi Smart Farming Assistant", lifespan=lifespan)
logger = logging.getLogger(__name__)

@app.post("/api/mock-stt")
async def mock_speech_to_text(payload: dict):
    if not USE_MOCK_AI:
        return {
            "enabled": False,
            "message": "Mock speech-to-text is disabled.",
        }

    transcript = str(
        payload.get("mock_transcript", "")
    ).strip()

    if not transcript:
        return {
            "enabled": True,
            "error": "Please provide a mock transcript.",
        }

    return {
        "enabled": True,
        "text": transcript,
        "language": payload.get("language", "en-IN"),
        "mock": True,
    }

app.include_router(voice_router)
app.include_router(session_router)
app.include_router(feedback_router)
app.include_router(admin_router)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "FARMSAATHI_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Conversation state is scoped by the client session + chat identifiers.
# SQLite is the source of truth; this dictionary is only a failure fallback and
# compatibility cache for callers/tests that inspect active conversations.
conversations: dict[tuple[str, str], dict] = {}
try:
    conversation_store: ConversationStore | None = ConversationStore()
except (OSError, sqlite3.Error, ValueError):
    logger.exception(
        "Could not initialize SQLite conversation storage; "
        "conversation context will only be available in memory."
    )
    conversation_store = None

model = SentenceTransformer(
    os.getenv(
        "FARMSAATHI_EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ),
    local_files_only=True,
)

examples = {
    "irrigation": [
        "How often should I water my crops?",
        "How much water does my crop need?",
        "When should I irrigate my field?",
        "When should I irrigate cotton?",
        "How often should I water cotton?",
        "How can I water this crop without overwatering?",
        "पिकाला किती वेळा पाणी द्यावे?",
        "माझ्या पिकाला पाणी कधी द्यावे?",
        "फसल में पानी कब देना चाहिए?",
        "खेत में पानी जमा हो रहा है, क्या करूँ?",
        "ಬೆಳೆಗೆ ಎಷ್ಟು ಬಾರಿ ನೀರು ಹಾಕಬೇಕು?",
        "ನನ್ನ ಬೆಳೆಗೆ ನೀರು ಯಾವಾಗ ಕೊಡಬೇಕು?",
        "ಬೆಳೆಗಳಿಗೆ ನೀರಾವರಿ ಹೇಗೆ ಮಾಡಬೇಕು?",
    ],
    "crop_health": [
        "What is causing spots on my crop leaves?",
        "How do I treat pests or disease on my plants?",
        "My crop leaves are turning yellow. What should I do?",
        "पिकाच्या पानांवर डाग का पडत आहेत?",
        "माझ्या पिकाची पाने कोमेजत आहेत, काय करावे?",
        "मेरी फसल के पत्ते पीले क्यों हो रहे हैं?",
        "पत्तियों पर भूरे धब्बे और मुड़ना किस कारण है?",
        "ನನ್ನ ಬೆಳೆಯ ಎಲೆಗಳಲ್ಲಿ ಕಲೆಗಳಿವೆ, ಏನು ಮಾಡಬೇಕು?",
        "ಬೆಳೆ ಎಲೆಗಳು ಹಳದಿಯಾಗುತ್ತಿವೆ, ಕಾರಣವೇನು?",
        "ಹತ್ತಿ ಎಲೆಗಳಲ್ಲಿ ಜೇನುಸ್ರಾವ ಮತ್ತು ಮುದುಡಿಕೆ ಏಕೆ?",
    ],
    "soil_health": [
        "How can I improve my soil health?",
        "How do I test my soil pH and nutrients?",
        "What should I do about poor soil?",
        "मातीची गुणवत्ता कशी सुधारावी?",
        "मातीची तपासणी कुठे करावी?",
        "मिट्टी की सेहत कैसे सुधारें?",
        "मिट्टी का pH और पोषक तत्व कैसे जाँचें?",
        "ಮಣ್ಣಿನ ಆರೋಗ್ಯವನ್ನು ಹೇಗೆ ಸುಧಾರಿಸಬಹುದು?",
        "ಮಣ್ಣಿನ ಪೋಷಕಾಂಶಗಳನ್ನು ಹೇಗೆ ಪರೀಕ್ಷಿಸಬೇಕು?",
        "ಮಣ್ಣಿನ ಪರೀಕ್ಷೆ ಮಾಡುವುದು ಹೇಗೆ?",
    ],
    "fertilizer": [
        "Which fertilizer should I use for my crop?",
        "How much fertilizer should I apply?",
        "When should I fertilize my plants?",
        "What fertilizer is suitable for tomato plants?",
        "पिकासाठी कोणते खत वापरावे?",
        "माती परीक्षणानुसार कोणते खत द्यावे?",
        "फसल के लिए कौन सी खाद डालें?",
        "यूरिया कब और कितनी मात्रा में डालें?",
        "ಬೆಳೆಗೆ ಯಾವ ಗೊಬ್ಬರ ಬಳಸಬೇಕು?",
        "ಗೊಬ್ಬರವನ್ನು ಯಾವಾಗ ಹಾಕಬೇಕು?",
        "ಮಣ್ಣಿನ ಪರೀಕ್ಷೆಯ ಆಧಾರದ ಮೇಲೆ ಗೊಬ್ಬರ ಹೇಗೆ ಆಯ್ಕೆ ಮಾಡುವುದು?",
    ],
    "pest_management": [
        "How do I identify and manage crop pests?",
        "What should I do if insects are damaging my plants?",
        "फसल में कीट लगने पर क्या करें?",
        "कपास में माहू दिख रहा है, क्या करें?",
        "पिकावरील किडीचे व्यवस्थापन कसे करावे?",
        "कापसावरील माव्याची ओळख कशी करावी?",
        "ಬೆಳೆ ಮೇಲೆ ಕೀಟಗಳಿದ್ದರೆ ಏನು ಮಾಡಬೇಕು?",
        "ಹತ್ತಿಯಲ್ಲಿ ಗಿಡಹೇನು ಗುರುತಿಸುವುದು ಹೇಗೆ?",
    ],
    "government_schemes": [
        "Where can I check government scheme eligibility for farmers?",
        "How do I contact the Kisan Call Centre?",
        "किसान सरकारी योजना की जानकारी कहाँ देखें?",
        "कृषि योजनाओं के लिए आधिकारिक सहायता कहाँ मिलेगी?",
        "शेतकरी योजनांची अधिकृत माहिती कुठे मिळेल?",
        "किसान कॉल सेंटरशी संपर्क कसा साधायचा?",
        "ರೈತರ ಸರ್ಕಾರಿ ಯೋಜನೆಗಳ ಅಧಿಕೃತ ಮಾಹಿತಿ ಎಲ್ಲಿದೆ?",
        "ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ ಸಂಪರ್ಕ ವಿವರ ಎಲ್ಲಿದೆ?",
    ],
    "crop_advisory": [
        "Which crop and variety should I grow this season?",
        "What crop is suitable for my soil and water availability?",
        "इस मौसम में कौन सी फसल और किस्म बोनी चाहिए?",
        "माझ्या जमिनीसाठी या हंगामात कोणते पीक योग्य आहे?",
        "ಈ ಹಂಗಾಮಿನಲ್ಲಿ ಯಾವ ಬೆಳೆ ಮತ್ತು ತಳಿ ಬೆಳೆಯಬೇಕು?",
    ],
    "market_prices": [
        "What is today's mandi price for cotton?",
        "What are the latest market prices for my crop?",
        "आज मंडी में कपास का भाव क्या है?",
        "आज बाजारात कापसाचा भाव किती आहे?",
        "ಇಂದು ಮಾರುಕಟ್ಟೆಯಲ್ಲಿ ಹತ್ತಿಯ ಬೆಲೆ ಎಷ್ಟು?",
        "ಈ ಬೆಳೆ ಬೆಲೆಯ ಮಂಡಿ ದರ ಎಷ್ಟು?",
    ],
    "weather": [
        "What is the weather forecast for my farm?",
        "Will it rain at my farm today?",
        "मेरे खेत के लिए मौसम का पूर्वानुमान क्या है?",
        "माझ्या शेतासाठी हवामानाचा अंदाज काय आहे?",
        "ನನ್ನ ಹೊಲದ ಹವಾಮಾನ ಮುನ್ಸೂಚನೆ ಏನು?",
    ],
}
topic_names = list(examples)
topic_descriptions = [
    description
    for topic in topic_names
    for description in examples[topic]
]

topic_embeddings = model.encode(
    topic_descriptions,
    convert_to_tensor=True,
)

def setup_knowledge_retrieval(enable: bool | None = None) -> tuple[Any, Any, Any]:
    """Configure document retrieval, knowledge embeddings, and RAG chain.

    When document retrieval is disabled (default in low-memory environments
    such as the Render free tier with 512MB RAM), skips loading ChromaDB and
    knowledge embeddings during startup to prevent out-of-memory crashes.
    """
    global ENABLE_DOCUMENT_RETRIEVAL, document_retriever, knowledge_embeddings, rag_retrieval_chain
    if enable is not None:
        ENABLE_DOCUMENT_RETRIEVAL = enable

    if ENABLE_DOCUMENT_RETRIEVAL:
        print("Loading FarmSaathi knowledge base...")
        active_doc_path = None
        doc_env_path = os.getenv("FARMSAATHI_DOCUMENT_DB_PATH")
        if doc_env_path and doc_env_path.strip():
            try:
                active_doc_path = configured_document_database_path(
                    True,
                    doc_env_path,
                )
            except Exception as error:
                logger.warning("Could not configure document database path: %s", error)

        if active_doc_path is None and document_db_path:
            active_doc_path = document_db_path

        if active_doc_path is not None:
            from document_retrieval import DocumentRetriever
            document_retriever = DocumentRetriever(
                db_path=active_doc_path,
                model=model,
            )
        else:
            document_retriever = None

        knowledge_embeddings = build_knowledge_embeddings(model)
        rag_retrieval_chain = build_retrieval_chain(
            model,
            knowledge_embeddings,
            document_retriever=document_retriever,
        )
        print("FarmSaathi document retrieval enabled.")
        print("FarmSaathi knowledge base loaded!")
    else:
        if document_retriever is not None:
            try:
                document_retriever.close()
            except Exception:
                pass
        document_retriever = None
        knowledge_embeddings = None
        rag_retrieval_chain = build_retrieval_chain(
            model,
            knowledge_embeddings,
            document_retriever=None,
        )

    return document_retriever, knowledge_embeddings, rag_retrieval_chain


setup_knowledge_retrieval(ENABLE_DOCUMENT_RETRIEVAL)

# Sample questions that are outside FarmSaathi's scope.
out_of_scope_examples = [
    "Who won the football match?",
    "What is the capital of France?",
    "Explain computer programming.",
    "मुझे क्रिकेट के बारे में बताओ।",
    "मुझे कंप्यूटर प्रोग्रामिंग सिखाओ।",
    "मुझे फुटबॉल मैच का परिणाम बताओ।",
    "ನನಗೆ ಕ್ರಿಕೆಟ್ ಪಂದ್ಯದ ಫಲಿತಾಂಶ ಹೇಳಿ.",
    "मला संगणक प्रोग्रामिंग शिकवा.",
]

out_of_scope_embeddings = model.encode(
    out_of_scope_examples,
    convert_to_tensor=True,
)


def detect_intent(question: str) -> tuple[str, float]:
    if detect_scheme_name(question) is not None:
        return "government_schemes", 0.95

    # Crop-health keyword rule takes priority over irrigation
    if re.search(r"\b(yellow|yellowing|leaves|leaf|spots|wilting|disease|rot)\b", question, re.IGNORECASE):
        return ("crop_health", 0.90)

    # Hindi and Marathi crop-health symptoms
    if re.search(r"(?:\u092a\u0924\u094d\u0924|\u092a\u0940\u0932\u0947|\u092a\u0940\u0932\u093e|\u092a\u0940\u0932\u0940|\u092e\u0941\u0930\u091d|\u0927\u092c\u094d\u092c|\u092a\u093f\u0935\u0933|\u0921\u093e\u0917|\u0915\u094b\u092e\u0947\u091c)", question):
        return ("crop_health", 0.90)

    # Explicit English weather questions take priority over irrigation advice.
    if re.search(r"\b(?:current\s+)?weather\b|\bforecast\b|\brainfall\b|\bwill\s+it\s+rain\b", question, re.IGNORECASE):
        return "weather", 0.92

    # Fertilizer keyword rule
    if re.search(r"\b(fertilizer|fertiliser|fertilizers|fertilisers|fertilize|fertilise|fertilizing|fertilising|npk|urea|dap|potash|manure|compost|nutrient|nutrients)\b", question, re.IGNORECASE):
        return ("fertilizer", 0.90)

    # Hindi, Marathi, and Kannada fertilizer questions
    if re.search(r"(?:खाद|उर्वरक|यूरिया|डीएपी|पोटाश|खत|खते|खतांचा|खतांची|खतांचे|युरिया|पोटॅश|ಗೊಬ್ಬರ|ರಸಗೊಬ್ಬರ|ಯೂರಿಯಾ|ಪೋಷಕಾಂಶ)", question):
        return ("fertilizer", 0.90)

    # Irrigation keyword rule
    if re.search(r"\b(water|watering|irrigate|irrigation|overwatering)\b", question, re.IGNORECASE):
        return ("irrigation", 0.90)

    # Hindi and Marathi irrigation questions
    if re.search(r"(?:\u0938\u093f\u0902\u091a\u093e\u0908|\u0938\u093f\u0902\u091a\u0928|\u092a\u093e\u0928\u0940|\u092a\u093e\u0923\u0940|\u0913\u0932\u093e\u0935\u093e|\u0928\u092e\u0940)", question):
        return ("irrigation", 0.90)

    # Direct weather inquiries (excluding crop selection or pest damage questions)
    if not re.search(r"\b(?:कौन\s+सी\s+फसल|कोणते\s+पीक|ಯಾವ\s+ಬೆಳೆ|which\s+crop|बोनी|किस्म|वाण|पेरणी|variety|sow|plant\b|damage|disease|fungus|blight|pest|rot|yellow|spray)\b", question, re.IGNORECASE):
        if (
            re.search(r"\b(?:current\s+)?weather\b|\bforecast\b|\brainfall\b", question, re.IGNORECASE)
            or re.search(r"(?:हवामानाचा\s+अंदाज|हवामान\s+काय|हवामान\s+कसे|हवामान\s+अंदाज|हवामान)", question)
            or re.search(r"(?:मौसम\s+का\s+पूर्वानुमान|मौसम\s+कैसा|मौसम\s+की\s+जानकारी|मौसम\s+क्या)", question)
            or re.search(r"(?:ಹವಾಮಾನ\s+ಮುನ್ಸೂಚನೆ|ಹವಾಮಾನ\s+ಏನು|ಹವಾಮಾನ\s+ಹೇಗಿದೆ)", question)
            or re.search(r"\b(?:will\s+it\s+rain|chance\s+of\s+rain|rain\s+today|rain\s+tomorrow|पाऊस\s+पडेल|बारिश\s+होगी|ಮಳೆ\s+ಬರುತ್ತದೆಯೇ)\b", question, re.IGNORECASE)
        ):
            return "weather", 0.92

    label_names = {
        "crop_advisory": "crop selection and general crop advisory",
        "irrigation": "irrigation and water management",
        "crop_health": "crop health and disease symptoms",
        "soil_health": "soil health and soil testing",
        "fertilizer": "fertilizer and nutrient management",
        "pest_management": "crop pest management",
        "government_schemes": "government schemes and farmer services",
        "market_prices": "agricultural market and mandi prices",
        "weather": "farm weather forecasts and rainfall",
    }
    candidate_labels = list(label_names.values())
    model_result = classify_with_huggingface(question, candidate_labels)
    if model_result is not None:
        intent = next(
            key for key, label in label_names.items()
            if label == model_result[0]
        )
        return intent, model_result[1]

    question_embedding = model.encode(
        question,
        convert_to_tensor=True,
    )

    similarities = util.cos_sim(
        question_embedding,
        topic_embeddings,
    )[0]

    topic_scores = {}
    index = 0

    for topic in topic_names:
        count = len(examples[topic])
        scores = similarities[index:index + count]
        topic_scores[topic] = scores.max().item()
        index += count

    best_topic = max(topic_scores, key=topic_scores.get)
    best_score = topic_scores[best_topic]

    unrelated_scores = util.cos_sim(
        question_embedding,
        out_of_scope_embeddings,
    )[0]
    unrelated_score = unrelated_scores.max().item()

    # Preliminary threshold; test with additional real questions.
    if best_score < 0.35 or unrelated_score >= best_score:
        return "general", best_score

    return best_topic, best_score



def get_guidance(intent: str, language: str) -> str:
    guidance = {
        "irrigation": {
            "English": (
                "Before watering, check soil moisture and recent rainfall. "
                "Water according to the crop's growth stage, soil type, "
                "and weather conditions. Avoid overwatering. "
                "Which crop are you growing, and how old is it?"
            ),
            "Marathi": (
                "पाणी देण्यापूर्वी मातीतील ओलावा आणि अलीकडील पाऊस तपासा. "
                "पिकाची वाढ, मातीचा प्रकार आणि हवामानानुसार पाणी द्या. "
                "जास्त पाणी देणे टाळा. तुम्ही कोणते पीक घेतले आहे "
                "आणि पिकाचे वय किती आहे?"
            ),
            "Hindi": (
                "पानी देने से पहले मिट्टी की नमी और हाल की बारिश जाँचें। "
                "फसल की अवस्था, मिट्टी के प्रकार और मौसम के अनुसार पानी दें। "
                "अधिक पानी देने से बचें। आप कौन सी फसल उगा रहे हैं "
                "और फसल कितने दिन पुरानी है?"
            ),
            "Kannada": (
                "ನೀರು ಹಾಕುವ ಮೊದಲು ಮಣ್ಣಿನ ತೇವಾಂಶ ಮತ್ತು ಇತ್ತೀಚಿನ ಮಳೆಯನ್ನು "
                "ಪರಿಶೀಲಿಸಿ. ಬೆಳೆ ಹಂತ, ಮಣ್ಣಿನ ವಿಧ ಮತ್ತು ಹವಾಮಾನಕ್ಕೆ ಅನುಗುಣವಾಗಿ "
                "ನೀರು ಕೊಡಿ; ಅತಿಯಾದ ನೀರನ್ನು ತಪ್ಪಿಸಿ. ನೀವು ಯಾವ ಬೆಳೆ ಬೆಳೆದಿದ್ದೀರಿ?"
            ),
        },
        "crop_health": {
            "English": (
                "Check whether the older lower leaves or the newer upper leaves "
                "are turning yellow. Common causes include overwatering, "
                "nutrient deficiencies, pests, or disease. Check soil moisture "
                "and inspect both sides of the leaves. Avoid adding fertilizer "
                "or pesticides until you have a better idea of the cause. "
                "Are the older leaves yellow, or are the newer leaves yellow?"
            ),
            "Marathi": (
                "खालची जुनी पाने पिवळी होत आहेत की वरची नवीन पाने, हे तपासा. "
                "जास्त पाणी, पोषक घटकांची कमतरता, कीड किंवा रोग ही संभाव्य कारणे आहेत. "
                "मातीतील ओलावा तपासा आणि पानांच्या दोन्ही बाजू पाहा. "
                "कारण समजेपर्यंत अतिरिक्त खत किंवा कीटकनाशक वापरू नका. "
                "जुनी पाने पिवळी होत आहेत की नवीन पाने?"
            ),
            "Hindi": (
                "जाँचें कि नीचे की पुरानी पत्तियाँ पीली हो रही हैं या ऊपर की नई पत्तियाँ। "
                "अधिक पानी, पोषक तत्वों की कमी, कीट या रोग संभावित कारण हैं। "
                "मिट्टी की नमी जाँचें और पत्तियों के दोनों तरफ देखें। "
                "कारण समझने से पहले अतिरिक्त खाद या कीटनाशक न डालें। "
                "पुरानी पत्तियाँ पीली हैं या नई पत्तियाँ?"
            ),
            "Kannada": (
                "ಹಳೆಯ ಕೆಳಗಿನ ಎಲೆಗಳೋ ಅಥವಾ ಹೊಸ ಮೇಲಿನ ಎಲೆಗಳೋ ಹಳದಿಯಾಗುತ್ತಿವೆಯೇ "
                "ಎಂದು ಪರಿಶೀಲಿಸಿ. ಅತಿಯಾದ ನೀರು, ಪೋಷಕಾಂಶಗಳ ಕೊರತೆ, ಕೀಟ ಅಥವಾ "
                "ರೋಗ ಸಾಧ್ಯ ಕಾರಣಗಳು. ಮಣ್ಣಿನ ತೇವಾಂಶ ಮತ್ತು ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳನ್ನು "
                "ಪರಿಶೀಲಿಸಿ; ಕಾರಣ ತಿಳಿಯುವ ಮೊದಲು ಕೀಟನಾಶಕ ಅಥವಾ ಗೊಬ್ಬರ ಹಾಕಬೇಡಿ."
            ),
        },
        "soil_health": {
            "English": (
                "A soil test helps identify pH and nutrient levels. "
                "Use compost or other soil amendments according to "
                "test results and crop requirements."
            ),
            "Marathi": (
                "मातीचा pH आणि पोषक घटक समजण्यासाठी माती परीक्षण करा. "
                "अहवालानुसार कंपोस्ट किंवा आवश्यक सुधारकांचा वापर करा."
            ),
            "Hindi": (
                "मिट्टी का pH और पोषक तत्व जानने के लिए मिट्टी की जाँच कराएँ। "
                "जाँच के नतीजों और फसल की जरूरत के अनुसार सुधार करें।"
            ),
            "Kannada": (
                "ಮಣ್ಣಿನ pH ಮತ್ತು ಪೋಷಕಾಂಶಗಳನ್ನು ತಿಳಿಯಲು ಮಣ್ಣಿನ ಪರೀಕ್ಷೆ ಮಾಡಿಸಿ. "
                "ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶ ಮತ್ತು ಬೆಳೆ ಅವಶ್ಯಕತೆಗಳ ಆಧಾರದ ಮೇಲೆ ಮಣ್ಣನ್ನು ಸುಧಾರಿಸಿ."
            ),
        },
        "fertilizer": {
            "English": (
                "Choose fertilizer according to your crop and soil-test results. "
                "Avoid excessive application. Tell me your crop and its growth "
                "stage for more relevant guidance."
            ),
            "Marathi": (
                "पिकाची गरज आणि माती परीक्षणाच्या अहवालानुसार खत निवडा. "
                "गरजेपेक्षा जास्त खत वापरू नका. पिकाचे नाव आणि अवस्था सांगा."
            ),
            "Hindi": (
                "फसल और मिट्टी की जाँच के अनुसार खाद चुनें। "
                "जरूरत से ज्यादा खाद न डालें। फसल का नाम और अवस्था बताएँ।"
            ),
            "Kannada": (
                "ಬೆಳೆ ಮತ್ತು ಮಣ್ಣಿನ ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶದ ಆಧಾರದ ಮೇಲೆ ಗೊಬ್ಬರ ಆಯ್ಕೆಮಾಡಿ. "
                "ಅತಿಯಾಗಿ ಹಾಕಬೇಡಿ. ನಿಮ್ಮ ಬೆಳೆ ಮತ್ತು ಅದರ ಬೆಳವಣಿಗೆಯ ಹಂತ ತಿಳಿಸಿ."
            ),
        },
        "pest_management": {
            "English": (
                "Inspect the whole plant and both sides of leaves. Identify the "
                "pest before choosing a control method, and follow local expert "
                "advice and the product label. Do not guess pesticide doses."
            ),
            "Marathi": (
                "संपूर्ण झाड आणि पानांच्या दोन्ही बाजू तपासा. नियंत्रणाची पद्धत "
                "निवडण्यापूर्वी किडीची ओळख निश्चित करा आणि स्थानिक तज्ज्ञांचा "
                "सल्ला व उत्पादनाचे लेबल पाळा. कीटकनाशकाचे प्रमाण अंदाजाने ठरवू नका."
            ),
            "Hindi": (
                "पौधे और पत्तियों के दोनों तरफ जाँचें। नियंत्रण का तरीका चुनने "
                "से पहले कीट की पहचान करें और स्थानीय विशेषज्ञ की सलाह तथा "
                "उत्पाद के लेबल का पालन करें। कीटनाशक की मात्रा का अनुमान न लगाएँ।"
            ),
            "Kannada": (
                "ಸಂಪೂರ್ಣ ಸಸ್ಯ ಮತ್ತು ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳನ್ನು ಪರಿಶೀಲಿಸಿ. ನಿಯಂತ್ರಣ "
                "ವಿಧಾನ ಆಯ್ಕೆ ಮಾಡುವ ಮೊದಲು ಕೀಟವನ್ನು ಗುರುತಿಸಿ; ಸ್ಥಳೀಯ ತಜ್ಞರ ಸಲಹೆ "
                "ಮತ್ತು ಉತ್ಪನ್ನದ ಲೇಬಲ್ ಅನುಸರಿಸಿ. ಕೀಟನಾಶಕದ ಪ್ರಮಾಣ ಊಹಿಸಬೇಡಿ."
            ),
        },
        "government_schemes": {
            "English": (
                "Scheme eligibility and benefits can change. Check current "
                "information on the relevant official central or state portal. "
                "The Kisan Call Centre is an official channel for agricultural "
                "questions; use its portal for current service details."
            ),
            "Marathi": (
                "योजनेची पात्रता आणि लाभ बदलू शकतात. संबंधित केंद्र किंवा राज्य "
                "सरकारच्या अधिकृत पोर्टलवर सध्याची माहिती तपासा. कृषी प्रश्नांसाठी "
                "किसान कॉल सेंटर हे अधिकृत माध्यम आहे; सध्याच्या सेवांसाठी त्याचे "
                "पोर्टल पाहा."
            ),
            "Hindi": (
                "योजना की पात्रता और लाभ बदल सकते हैं। संबंधित केंद्र या राज्य "
                "सरकार के आधिकारिक पोर्टल पर वर्तमान जानकारी जाँचें। कृषि प्रश्नों "
                "के लिए किसान कॉल सेंटर आधिकारिक माध्यम है; सेवा की जानकारी उसके "
                "पोर्टल पर देखें।"
            ),
            "Kannada": (
                "ಯೋಜನೆಯ ಅರ್ಹತೆ ಮತ್ತು ಪ್ರಯೋಜನಗಳು ಬದಲಾಗಬಹುದು. ಸಂಬಂಧಿತ ಕೇಂದ್ರ ಅಥವಾ "
                "ರಾಜ್ಯ ಸರ್ಕಾರದ ಅಧಿಕೃತ ಪೋರ್ಟಲ್‌ನಲ್ಲಿ ಪ್ರಸ್ತುತ ಮಾಹಿತಿಯನ್ನು ಪರಿಶೀಲಿಸಿ. "
                "ಕೃಷಿ ಪ್ರಶ್ನೆಗಳಿಗಾಗಿ ಕಿಸಾನ್ ಕಾಲ್ ಸೆಂಟರ್ ಅಧಿಕೃತ ಮಾರ್ಗವಾಗಿದೆ; ಪ್ರಸ್ತುತ "
                "ಸೇವಾ ವಿವರಗಳಿಗಾಗಿ ಅದರ ಪೋರ್ಟಲ್ ನೋಡಿ."
            ),
        },
        "general": {
            "English": (
                "I can help with irrigation, crop health, soil health, and "
                "fertilizers. Please describe your farming question."
            ),
            "Marathi": (
                "मी सिंचन, पिकांचे आरोग्य, मातीचे आरोग्य आणि खतांबद्दल मदत करू शकतो. "
                "कृपया तुमचा शेतीविषयक प्रश्न सांगा."
            ),
            "Hindi": (
                "मैं सिंचाई, फसल स्वास्थ्य, मिट्टी और खाद के बारे में मदद कर सकता हूँ। "
                "कृपया अपना खेती से जुड़ा सवाल बताएँ।"
            ),
            "Kannada": (
                "ನೀರಾವರಿ, ಬೆಳೆ ಆರೋಗ್ಯ, ಮಣ್ಣಿನ ಆರೋಗ್ಯ, ಗೊಬ್ಬರ, ಕೀಟ ನಿರ್ವಹಣೆ ಮತ್ತು "
                "ಸರ್ಕಾರಿ ಯೋಜನೆಗಳ ಬಗ್ಗೆ ಸಹಾಯ ಮಾಡಬಹುದು. ನಿಮ್ಮ ಕೃಷಿ ಪ್ರಶ್ನೆಯನ್ನು ತಿಳಿಸಿ."
            ),
        },
    }

    selected_language = normalize_language(language)
    return guidance.get(intent, guidance["general"])[selected_language]


def looks_like_new_question(text: str) -> bool:
    """Avoid treating a new question as an answer to a pending prompt."""
    text = text.strip().lower()

    question_starters = (
        "what ", "why ", "how ", "when ", "where ",
        "which ", "who ", "can you ", "tell me ",
        "क्यों", "कैसे", "क्या", "कब", "कौन",
        "किस", "कहाँ", "कहां", "मुझे बताओ",
        "कसे", "काय", "कधी", "कोण", "कुठे",
        "ಏನು", "ಹೇಗೆ", "ಯಾವಾಗ", "ಯಾವ", "ಎಲ್ಲಿ",
    )

    return (
        "?" in text
        or any(text.startswith(word) for word in question_starters)
    )


LEGACY_MEMORY_PHRASES: tuple[str, ...] = (
    "what do you remember",
    "what have you remembered",
    "what do you know about my crop",
    "what is my crop",
    "what is my soil",
    "what is my crop age",
    "what details do you remember",
    "what information do you have about my crop",
    "what do you remember about my farm",
    "ನನ್ನ ಬಗ್ಗೆ ನಿಮಗೆ ಏನು ನೆನಪಿದೆ",
    "ನನ್ನ ಬೆಳೆ ಯಾವುದು",
    "मेरी फसल क्या है",
    "तुम्हाला माझ्या पिकाबद्दल काय आठवते",
)

USER_STATED_RECALL_PATTERN = re.compile(
    r"\b(?:did\s+i\s+(?:tell|say|mention|share|give|provide)\s*(?:to\s+you|you)?"
    r"|i\s+(?:told|said\s+to|shared\s+with|mentioned\s+to|gave|provided)\s+you"
    r"|have\s+i\s+(?:told|shared|mentioned)\s*(?:to\s+you|you)?)\b",
    re.IGNORECASE,
)

SYSTEM_MEMORY_PATTERN = re.compile(
    r"\b(?:do\s+you\s+(?:remember|recall|know)"
    r"|what\s+do\s+you\s+(?:remember|recall|know)"
    r"|what\s+have\s+you\s+(?:remembered|saved|stored)"
    r"|what\s+(?:details|information|facts|data)\s+do\s+you\s+(?:remember|have|know))\b",
    re.IGNORECASE,
)

DIRECT_PROFILE_PATTERN = re.compile(
    r"^\s*(?:what\s+(?:is|was|are|were)\s+my\s+(?:crop|soil|soil\s+type|crop\s+age|age|details|information)"
    r"|what\s+(?:crop|soil|soil\s+type|crop\s+age)\s+(?:is\s+mine|did\s+i|have\s+i)"
    r"|tell\s+me\s+my\s+(?:crop|soil|soil\s+type|crop\s+age|details))\b",
    re.IGNORECASE,
)

MULTILINGUAL_RECALL_PATTERNS = [
    re.compile(r"(?:मैंने|मुझसे).*(?:बताया|बताई|कहा|शेयर\s+किया)", re.IGNORECASE),
    re.compile(r"(?:मेरी|मेरा)\s+(?:फसल|मिट्टी|उम्र)\s+(?:क्या|कितनी)\s+है", re.IGNORECASE),
    re.compile(r"(?:मी\s+तुम्हाला|मी\s+काय).*(?:सांगितले|सांगितली|दिले)", re.IGNORECASE),
    re.compile(r"(?:माझे|माझी)\s+(?:पीक|माती|पिकाचे\s+वय)\s+(?:कोणते|कोणती|काय)\s+आहे", re.IGNORECASE),
    re.compile(r"(?:ನಾನು\s+ನಿಮಗೆ).*(?:ಹೇಳಿದ್ದೆ|ಹೇಳಿದೆ|ಹೇಳಿದ)", re.IGNORECASE),
    re.compile(r"(?:ನನ್ನ)\s+(?:ಬೆಳೆ|ಮಣ್ಣಿನ\s+ವಿಧ|ಮಣ್ಣು|ಬೆಳೆಯ\s+ವಯಸ್ಸು)\s+(?:ಯಾವುದು|ಎಷ್ಟು)", re.IGNORECASE),
]

RECALL_FIELD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("crop_age", re.compile(r"\b(?:crop\s+age|age(?:\s+of\s+(?:the\s+)?(?:crop|plants?))?|how\s+old)\b|उम्र|वय|ವಯಸ್ಸು", re.IGNORECASE)),
    ("soil_type", re.compile(r"\b(?:soil(?:\s+type)?)\b|मिट्टी|माती|ಮಣ್ಣ(?:ು|ಿನ)?(?:\s*(?:ಪ್ರಕಾರ|ವಿಧ))?", re.IGNORECASE)),
    ("crop", re.compile(r"\b(?:crops?|plants?)\b|फसल|पीक|पिका|ಬೆಳೆ", re.IGNORECASE)),
    ("pest", re.compile(r"\b(?:pests?|insects?)\b|कीट|कीड|ಕೀಟ", re.IGNORECASE)),
    ("disease_symptom", re.compile(r"\b(?:symptoms?|diseases?)\b|लक्षण|लक्षणे|ರೋಗ", re.IGNORECASE)),
    ("fertilizer", re.compile(r"\b(?:fertilizers?|manure|urea|dap|npk)\b|खाद|उर्वरक|खत|ಗೊಬ್ಬರ", re.IGNORECASE)),
    ("irrigation_need", re.compile(r"\b(?:irrigation|watering)\b|सिंचाई|सिंचन|ನೀರಾವರಿ", re.IGNORECASE)),
]

LOCALIZED_FIELD_LABELS: dict[str, dict[str, str]] = {
    "English": {
        "crop": "Crop",
        "soil_type": "Soil type",
        "crop_age": "Crop age",
        "pest": "Pest",
        "disease_symptom": "Symptoms",
        "fertilizer": "Fertilizer",
        "irrigation_need": "Irrigation need",
    },
    "Hindi": {
        "crop": "फसल",
        "soil_type": "मिट्टी का प्रकार",
        "crop_age": "फसल की उम्र",
        "pest": "कीट",
        "disease_symptom": "लक्षण",
        "fertilizer": "उर्वरक",
        "irrigation_need": "सिंचाई की जरूरत",
    },
    "Marathi": {
        "crop": "पीक",
        "soil_type": "मातीचा प्रकार",
        "crop_age": "पिकाचे वय",
        "pest": "कीड",
        "disease_symptom": "लक्षणे",
        "fertilizer": "खत",
        "irrigation_need": "सिंचनाची गरज",
    },
    "Kannada": {
        "crop": "ಬೆಳೆ",
        "soil_type": "ಮಣ್ಣಿನ ಪ್ರಕಾರ",
        "crop_age": "ಬೆಳೆಯ ವಯಸ್ಸು",
        "pest": "ಕೀಟ",
        "disease_symptom": "ಲಕ್ಷಣಗಳು",
        "fertilizer": "ಗೊಬ್ಬರ",
        "irrigation_need": "ನೀರಾವರಿ ಅಗತ್ಯ",
    },
}

LOCALIZED_CROP_NAMES: dict[str, dict[str, str]] = {
    "Hindi": {
        "tomato": "टमाटर", "cotton": "कपास", "rice": "धान", "wheat": "गेहूँ",
        "maize": "मक्का", "sugarcane": "गन्ना", "soybean": "सोयाबीन", "chilli": "मिर्च",
        "onion": "प्याज", "potato": "आलू", "groundnut": "मूंगफली", "grape": "अंगूर",
        "banana": "केला", "pigeon pea": "अरहर", "chickpea": "चना", "millet": "बाजरा",
    },
    "Marathi": {
        "tomato": "टोमॅटो", "cotton": "कापूस", "rice": "तांदूळ", "wheat": "गहू",
        "maize": "मका", "sugarcane": "ऊस", "soybean": "सोयाबीन", "chilli": "मिरची",
        "onion": "कांदा", "potato": "बटाटा", "groundnut": "भुईमूग", "grape": "द्राक्ष",
        "banana": "केळी", "pigeon pea": "तूर", "chickpea": "हरभरा", "millet": "ज्वारी",
    },
    "Kannada": {
        "tomato": "ಟೊಮೇಟೊ", "cotton": "ಹತ್ತಿ", "rice": "ಅಕ್ಕಿ", "wheat": "ಗೋಧಿ",
        "maize": "ಮೆಕ್ಕೆಜೋಳ", "sugarcane": "ಕಬ್ಬು", "soybean": "ಸೋಯಾಬೀನ್", "chilli": "ಮೆಣಸಿನಕಾಯಿ",
        "onion": "ಈರುಳ್ಳಿ", "potato": "ಆಲೂಗಡ್ಡೆ", "groundnut": "ಕಡಲೆಕಾಯಿ", "grape": "ದ್ರಾಕ್ಷಿ",
        "banana": "ಬಾಳೆ", "pigeon pea": "ತೊಗರಿ", "chickpea": "ಕಡಲೆ", "millet": "ರಾಗಿ",
    },
}

LOCALIZED_SOIL_NAMES: dict[str, dict[str, str]] = {
    "Hindi": {
        "black": "काली मिट्टी", "black soil": "काली मिट्टी",
        "red": "लाल मिट्टी", "red soil": "लाल मिट्टी",
        "sandy": "रेतीली मिट्टी", "sandy soil": "रेतीली मिट्टी",
        "clay": "चिकनी मिट्टी", "clay soil": "चिकनी मिट्टी",
        "loamy": "दोमट मिट्टी", "loamy soil": "दोमट मिट्टी",
        "alluvial": "जलोढ़ मिट्टी", "alluvial soil": "जलोढ़ मिट्टी",
    },
    "Marathi": {
        "black": "काळी माती", "black soil": "काळी माती",
        "red": "लाल माती", "red soil": "लाल माती",
        "sandy": "वाळूमिश्रित माती", "sandy soil": "वाळूमिश्रित माती",
        "clay": "चिकणमाती", "clay soil": "चिकणमाती",
        "loamy": "पोयट्याची माती", "loamy soil": "पोयट्याची माती",
        "alluvial": "गाळाची माती", "alluvial soil": "गाळाची माती",
    },
    "Kannada": {
        "black": "ಕಪ್ಪು ಮಣ್ಣು", "black soil": "ಕಪ್ಪು ಮಣ್ಣು",
        "red": "ಕೆಂಪು ಮಣ್ಣು", "red soil": "ಕೆಂಪು ಮಣ್ಣು",
        "sandy": "ಮರಳು ಮಣ್ಣು", "sandy soil": "ಮರಳು ಮಣ್ಣು",
        "clay": "ಜೇಡಿಮಣ್ಣು", "clay soil": "ಜೇಡಿಮಣ್ಣು",
        "loamy": "ಲೋಮಿ ಮಣ್ಣು", "loamy soil": "ಲೋಮಿ ಮಣ್ಣು",
        "alluvial": "ಮೆಕ್ಕಲು ಮಣ್ಣು", "alluvial soil": "ಮೆಕ್ಕಲು ಮಣ್ಣು",
    },
}


def is_memory_recall_query(text: str) -> bool:
    """Return True if the text asks to recall previously stored farm profile details."""
    cleaned = " ".join(text.strip().lower().split())
    if not cleaned:
        return False

    # 1. Legacy phrases for backwards compatibility
    if any(phrase in cleaned for phrase in LEGACY_MEMORY_PHRASES):
        return True

    # 2. User-stated recall ("what did I tell you", "what crop did I tell you")
    if USER_STATED_RECALL_PATTERN.search(text):
        return True

    # 3. System memory inquiries ("do you remember my crop", "what details do you know")
    if SYSTEM_MEMORY_PATTERN.search(text):
        if any(term in cleaned for term in ("my", "farm", "crop", "soil", "age", "detail", "profile", "you tell", "i tell", "what i", "saved", "noted")):
            return True

    # 4. Direct profile questions ("what is my soil type?")
    if DIRECT_PROFILE_PATTERN.search(text):
        return True

    # 5. Multilingual patterns
    for pat in MULTILINGUAL_RECALL_PATTERNS:
        if pat.search(text):
            return True

    return False


def extract_recalled_fields(text: str) -> list[str]:
    """Extract which profile fields (e.g. crop, soil_type, crop_age) are specifically queried."""
    matches: list[tuple[int, int, str]] = []
    for field, pat in RECALL_FIELD_PATTERNS:
        for m in pat.finditer(text):
            matches.append((m.start(), m.end(), field))

    # Sort matches by start position, then longer matches first
    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    # Remove overlapping matches (e.g. "crop" inside "crop age")
    filtered: list[tuple[int, str]] = []
    occupied_spans: list[tuple[int, int]] = []
    for start, end, field in matches:
        if any(s <= start and end <= e for s, e in occupied_spans):
            continue
        if any(f == field for _, f in filtered):
            continue
        filtered.append((start, field))
        occupied_spans.append((start, end))

    filtered.sort(key=lambda x: x[0])
    return [field for _, field in filtered]


def localize_field_value(field: str, val: str | None, lang: str) -> str:
    """Format and localize field value, returning 'Not available' when missing."""
    lang_canonical = normalize_language(lang)
    if not val or not str(val).strip():
        not_avail = {
            "English": "Not available",
            "Hindi": "उपलब्ध नहीं",
            "Marathi": "उपलब्ध नाही",
            "Kannada": "ಲಭ್ಯವಿಲ್ಲ",
        }
        return not_avail.get(lang_canonical, "Not available")

    val_clean = str(val).strip()
    if lang_canonical == "English":
        return val_clean[:1].upper() + val_clean[1:]

    val_key = val_clean.lower()
    if field == "crop":
        return LOCALIZED_CROP_NAMES.get(lang_canonical, {}).get(val_key, val_clean)
    if field == "soil_type":
        return LOCALIZED_SOIL_NAMES.get(lang_canonical, {}).get(val_key, val_clean)
    if field == "crop_age":
        m = re.match(r"^(\d+)\s*(days?|weeks?|months?)$", val_clean, re.IGNORECASE)
        if m:
            num, unit = m.group(1), m.group(2).lower()
            if lang_canonical == "Hindi":
                return f"{num} दिन" if "day" in unit else (f"{num} सप्ताह" if "week" in unit else f"{num} महीने")
            if lang_canonical == "Marathi":
                return f"{num} दिवस" if "day" in unit else (f"{num} आठवडे" if "week" in unit else f"{num} महिने")
            if lang_canonical == "Kannada":
                return f"{num} ದಿನಗಳು" if "day" in unit else (f"{num} ವಾರಗಳು" if "week" in unit else f"{num} ತಿಂಗಳುಗಳು")
    return val_clean


def format_recalled_memory(
    memory: dict[str, Any],
    requested_fields: list[str] | None,
    language: str = "English",
    query_text: str = "",
) -> str:
    """Format stored profile facts into expected bullet items or legacy saved_details block."""
    lang_canonical = normalize_language(language)

    effective_fields = list(requested_fields or [])
    if not effective_fields and USER_STATED_RECALL_PATTERN.search(query_text):
        effective_fields = ["crop", "soil_type", "crop_age"]

    if not effective_fields:
        return get_local_message(
            "saved_details",
            lang_canonical,
        ).format(
            crop=memory.get("crop") or "Not provided",
            soil=memory.get("soil_type") or "Not provided",
            age=memory.get("crop_age") or "Not provided",
            pest=memory.get("pest") or "Not provided",
            symptoms=memory.get("disease_symptom") or "Not provided",
            irrigation=memory.get("irrigation_need") or "Not provided",
            fertilizer=memory.get("fertilizer") or "Not provided",
        )

    labels = LOCALIZED_FIELD_LABELS.get(lang_canonical, LOCALIZED_FIELD_LABELS["English"])
    lines = []
    for f in effective_fields:
        lbl = labels.get(f, f.replace("_", " ").capitalize())
        val = localize_field_value(f, memory.get(f), lang_canonical)
        lines.append(f"- {lbl}: {val}")

    return "\n".join(lines)


def _optional_coordinate(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _clean_user_location(text: str) -> str | None:
    if not isinstance(text, str):
        return None
    cleaned = text.strip(" .,!?:;\"'")
    if not cleaned:
        return None

    prefixes = [
        r"^i\s+(?:am\s+)?(?:from|in|at|living\s+in|staying\s+in)\s+",
        r"^(?:my\s+)?(?:farm\s+is\s+in|field\s+is\s+in)\s+",
        r"^(?:my\s+)?(?:village|district|city|town|taluka|tahsil|place|farm|location)\s+(?:is|in|at)?\s*",
        r"^(?:village|district|city|town|taluka|tahsil)\s*:\s*",
        r"^(?:in|at|near|around)\s+",
        r"^(?:मी|माझे\s+गाव|माझा\s+जिल्हा)\s+",
        r"^(?:मैं|मेरा\s+गाँव|मेरा\s+गांव|मेरा\s+जिला)\s+",
        r"^(?:ನನ್ನ\s+ಗ್ರಾಮ|ನನ್ನ\s+ಜಿಲ್ಲೆ)\s+",
    ]
    for p in prefixes:
        cleaned = re.sub(p, "", cleaned, flags=re.IGNORECASE).strip(" .,!?:;\"'")

    cleaned = re.sub(r"\s+(?:district|village|taluka|city|town)$", "", cleaned, flags=re.IGNORECASE).strip(" .,!?:;\"'")

    generic = re.compile(
        r"^(?:my\s+farm|the\s+farm|my\s+field|the\s+field|farm|field|crop|here|village|district|black\s+soil|clay\s+soil|red\s+soil|sandy\s+soil|loamy\s+soil)$",
        re.IGNORECASE,
    )
    if generic.match(cleaned):
        return None

    if len(cleaned) < 2:
        return None

    return cleaned


def _extract_location(text: str) -> str | None:
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None

    def refine_extracted(cand: str) -> str | None:
        cand = cand.strip(" .,!?:;")
        cand = re.sub(
            r"^(?:(?:my|the|this)\s+(?:[A-Za-z\u0900-\u097f\u0c80-\u0cff]+\s+)?(?:farm|field|crop|plants?|area|region|village)\s+(?:in|at|near|around)\s+)",
            "",
            cand,
            flags=re.IGNORECASE,
        ).strip(" .,!?:;")
        if not re.search(
            r"\b(?:my|the|this)\s+(?:farm|field|crop|plants?|area|region|village)\b",
            cand,
            re.IGNORECASE,
        ):
            if cand.lower() in ("black soil", "red soil", "clay soil", "sandy soil", "loamy soil"):
                return None
            return cand
        return None

    # Matches "... weather / forecast / rain ... in / for / at <location>"
    match = re.search(
        r"\b(?:weather|forecast|rain|temperature|conditions)\b.*?\b(?:in|for|at|near|around)\s+([A-Za-z\u0900-\u097f\u0c80-\u0cff][A-Za-z0-9\u0900-\u097f\u0c80-\u0cff\s,.-]+?)"
        r"(?:\s+(?:today|tomorrow|now|tonight|this week|currently|please))?"
        r"(?:\s*[?!.]|$)",
        cleaned,
        re.IGNORECASE,
    )
    if match:
        res = refine_extracted(match.group(1))
        if res:
            return res

    # Matches "<location> weather / forecast"
    match2 = re.search(
        r"^(?:current\s+)?([A-Za-z\u0900-\u097f\u0c80-\u0cff][A-Za-z0-9\u0900-\u097f\u0c80-\u0cff\s,.-]+?)\s+(?:weather|forecast|temperature|rain)",
        cleaned,
        re.IGNORECASE,
    )
    if match2:
        res = refine_extracted(match2.group(1))
        if res and not re.search(
            r"\b(?:what|how|why|when|where|which|will|can|is|tell|show|give|check|my|the|this)\b",
            res,
            re.IGNORECASE,
        ):
            return res

    # Matches simple prepositional location: "... in / for / at <location>"
    match3 = re.search(
        r"\b(?:in|for|at)\s+([A-Za-z\u0900-\u097f\u0c80-\u0cff][A-Za-z0-9\u0900-\u097f\u0c80-\u0cff\s,.-]+?)"
        r"(?:\s+(?:today|tomorrow|now|tonight|this week|currently|please))?"
        r"(?:\s*[?!.]|$)",
        cleaned,
        re.IGNORECASE,
    )
    if match3:
        res = refine_extracted(match3.group(1))
        if res:
            return res

    match_indic = re.search(
        r"([A-Za-z\u0900-\u097f\u0c80-\u0cff\s,.-]{2,30}?)\s*(?:में|का|की|के|मधील|मध्ये|साठी|चे|चा|ची|ನಲ್ಲಿ|ದಲ್ಲಿ|ಗಾಗಿ)\s+(?:मौसम|हवामान|बारिश|पाऊस|ಹವಾಮಾನ|ಮುನ್ಸೂಚನೆ)",
        cleaned,
    )
    if match_indic:
        loc = match_indic.group(1).strip(" .,!?:;")
        if not re.search(r"(?:मेरे|माझ्या|माझे|ನನ್ನ|खेत|शेतात|ಹೊಲ)", loc):
            return loc

    match_indic2 = re.search(
        r"([A-Za-z\u0900-\u097f\u0c80-\u0cff]{2,20})\s+(?:मौसम|हवामान|ಹವಾಮಾನ)",
        cleaned,
    )
    if match_indic2:
        loc = match_indic2.group(1).strip(" .,!?:;")
        if not re.search(r"(?:मेरे|माझ्या|माझे|ನನ್ನ|खेत|शेतात|ಹೊಲ)", loc):
            return loc

    return None

extract_weather_location = _extract_location




@app.get("/")
async def home():
    return {"message": "FarmSaathi backend is running!"}


@app.get("/health", summary="Health check endpoint")
async def health_check():
    """Health check endpoint for deployment monitoring and container orchestrators."""
    return {
        "status": "healthy",
        "service": "farmsaathi-backend",
        "mock_ai": USE_MOCK_AI,
    }

def get_mock_sarvam_status():
    """Describe the current development mode without calling Sarvam."""
    if USE_MOCK_AI:
        return {
            "enabled": True,
            "message": (
                "Mock AI mode is enabled. "
                "Sarvam API calls are skipped."
            ),
        }

    return {
        "enabled": False,
        "message": "Real Sarvam integration mode is selected.",
    }


@app.websocket("/ws")
async def farming_chat(websocket: WebSocket):
    client_ip = (
        websocket.client.host
        if websocket.client and websocket.client.host
        else "127.0.0.1"
    )
    conn_allowed, _ = ws_connect_rate_limiter.is_allowed(client_ip)
    if not conn_allowed:
        await websocket.accept()
        await websocket.send_json({
            "type": "error",
            "code": "rate_limited",
            "message": "Too many connections. Please wait a moment before reconnecting.",
        })
        await websocket.close(code=1008)
        return

    await websocket.accept()
    socket_session_id = str(uuid.uuid4())
    authenticated_session_id = None
    print("WebSocket client connected")

    try:
        while True:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                if authenticated_session_id is None:
                    await websocket.send_json({
                        "type": "error",
                        "code": "authentication_required",
                        "message": "Valid session credentials are required.",
                    })
                    await websocket.close(code=1008)
                    return
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid chat message. Please send a JSON object.",
                })
                continue

            if authenticated_session_id is None:
                raw_session_id = data.get("session_id")
                session_token = data.get("session_token")
                session_id, session_err = validate_identifier(
                    raw_session_id,
                    "session_id",
                )
                if session_err or not isinstance(session_token, str):
                    await websocket.send_json({
                        "type": "error",
                        "code": "authentication_required",
                        "message": "Valid session credentials are required.",
                    })
                    await websocket.close(code=1008)
                    return
                if conversation_store is None:
                    await websocket.send_json({
                        "type": "error",
                        "code": "authentication_unavailable",
                        "message": "Session authentication is currently unavailable.",
                    })
                    await websocket.close(code=1011)
                    return

                authenticated_session_id = verify_session_credentials(
                    session_token,
                    session_id,
                    conversation_store,
                )
                if authenticated_session_id is None:
                    await websocket.send_json({
                        "type": "error",
                        "code": "authentication_failed",
                        "message": "Invalid or mismatched session credentials.",
                    })
                    await websocket.close(code=1008)
                    return

            msg_key = f"{client_ip}:{socket_session_id}"
            msg_allowed, retry_after = ws_message_rate_limiter.is_allowed(msg_key)
            if not msg_allowed:
                await websocket.send_json({
                    "type": "error",
                    "code": "rate_limited",
                    "message": (
                        f"Rate limit exceeded. Please wait {retry_after} second(s) "
                        "before sending another question."
                    ),
                })
                continue

            raw_question = data.get("question", "")
            question, question_err = validate_and_clean_question(raw_question)
            if question_err:
                await websocket.send_json({
                    "type": "error",
                    "message": question_err,
                })
                continue

            selected_language = data.get("language", "English")

            language = detect_language(
                question,
                selected_language,
            )

            session_id = authenticated_session_id

            raw_conversation_id = data.get("conversation_id", "default")
            if raw_conversation_id is None or raw_conversation_id == "":
                conversation_id = "default"
            else:
                conversation_id, conv_err = validate_identifier(raw_conversation_id, "conversation_id")
                if conv_err:
                    await websocket.send_json({
                        "type": "error",
                        "message": conv_err,
                    })
                    continue

            conversation_key = (session_id, conversation_id)
            try:
                memory = (
                    conversation_store.load_state(session_id, conversation_id)
                    if conversation_store
                    else dict(INITIAL_STATE)
                )
            except (OSError, sqlite3.Error, ValueError):
                logger.exception("Could not load persistent conversation state.")
                memory = conversations.get(conversation_key, dict(INITIAL_STATE))
            repair_age_shaped_crop(memory, session_id, conversation_id)
            conversations[conversation_key] = memory

            memory.setdefault(
                "preferred_language",
                language,
            )
            for field in INITIAL_STATE:
                memory.setdefault(field, None)
            memory["preferred_language"] = language

            awaiting = memory["awaiting"]
            previous_intent = memory.get("last_intent")
            lower_question = question.lower().strip()
            words = question.split()
            entities = extract_agricultural_entities(question)
            if entities.get("crop"):
                entities["crop"] = clean_memory_value(entities["crop"], "crop")
            if entities.get("soil_type"):
                entities["soil_type"] = clean_memory_value(
                    entities["soil_type"], "soil_type"
                )
            is_follow_up_answer = False
            retrieved_docs = []
            intent = "general"
            score = 1.0

            # 1. Answer memory questions first.
            if is_memory_recall_query(question):
                requested_fields = extract_recalled_fields(question)
                answer = format_recalled_memory(
                    memory=memory,
                    requested_fields=requested_fields,
                    language=language,
                    query_text=question,
                )
                intent = "general"
                score = 1.0
            else:
                # 2. Recognize crop, soil, and age anywhere in a message.
                crop_match = re.search(
                    r"\b(?:my crop is|the crop is|crop is|"
                    r"i am growing|i grow)\s+(.+?)"
                    r"(?=\s+(?:in|on|with|under)\s+(?:(?:[a-z -]+\s+)?soil\b|sandy\b|clay\b|loamy\b|alluvial\b)|\s*(?:,\s*)?(?:and\s+)?(?:(?:my|the)\s+)?"
                    r"soil(?:\s+type)?\s+is\b|[,;.!?]|$)",
                    question,
                    re.IGNORECASE,
                )

                soil_match = re.search(
                    r"\b(?:my soil(?: type)? is|the soil is|soil is)\s+(.+?)"
                    r"(?=\s*,?\s*(?:and\s+)?(?:(?:my|the)\s+)?"
                    r"crop\s+is\b|[,;.!?]|$)",
                    question,
                    re.IGNORECASE,
                )
                soil_is_provided = soil_match is not None or (
                    entities["soil_type"] is not None and len(words) <= 8
                )

                age_match = re.search(
                    r"\b(\d+\s*(?:days?|weeks?|months?))(?:\s+old)?\b",
                    question,
                    re.IGNORECASE,
                )
                age_value = entities["crop_age"] or (
                    age_match.group(1).strip() if age_match else None
                )
                if crop_match and is_crop_age_only(crop_match.group(1)):
                    crop_match = None

                # Save every detail found in the same message.
                if entities["crop"]:
                    memory["crop"] = clean_memory_value(entities["crop"], "crop")
                elif crop_match:
                    memory["crop"] = clean_memory_value(crop_match.group(1), "crop")

                if entities["soil_type"]:
                    memory["soil_type"] = clean_memory_value(
                        entities["soil_type"], "soil_type"
                    )
                elif soil_match:
                    memory["soil_type"] = clean_memory_value(
                        soil_match.group(1), "soil_type"
                    )

                if age_value and (
                    awaiting == "crop_age"
                    or (
                        memory.get("crop")
                        and any(
                            age_term in lower_question
                            for age_term in (
                                "old",
                                "age",
                                "दिन",
                                "दिवस",
                                "ದಿನ",
                                "பயிர்",
                            )
                        )
                    )
                    or any(
                        word in lower_question
                        for word in [
                            "crop", "plant", "old", "age",
                            "फसल", "पीक", "ಬೆಳೆ", "ದಿನ", "दिवस",
                        ]
                    )
                ):
                    memory["crop_age"] = age_value

                for field in (
                    "pest",
                    "disease_symptom",
                    "irrigation_need",
                    "fertilizer",
                ):
                    if entities[field]:
                        memory[field] = entities[field]

                # If this is a question containing the details, continue to question routing.
                # Do not treat the complete question as a short follow-up answer.
                has_question = looks_like_new_question(question)

                # Handle an age-only answer to a previous question.
                if (
                    age_value
                    and not crop_match
                    and not soil_match
                    and not has_question
                    and (
                        awaiting == "crop_age"
                        or any(
                            word in lower_question
                            for word in ["crop", "plant", "old", "age", "फसल", "पीक", "ಬೆಳೆ"]
                        )
                    )
                ):
                    is_follow_up_answer = True
                    intent = memory["last_intent"] or "irrigation"

                    if not memory["soil_type"]:
                        memory["awaiting"] = "soil_type"
                        answer = (
                            f"{get_local_message('age_saved', language).format(age=memory['crop_age'])} "
                            f"{get_local_message('soil_prompt', language)}"
                        )
                    else:
                        memory["awaiting"] = None
                        answer = get_local_message(
                            "saved_details",
                            language,
                        ).format(
                            crop=memory["crop"] or "Not provided",
                            soil=memory["soil_type"] or "Not provided",
                            age=memory["crop_age"] or "Not provided",
                            pest=memory["pest"] or "Not provided",
                            symptoms=memory["disease_symptom"] or "Not provided",
                            irrigation=memory["irrigation_need"] or "Not provided",
                            fertilizer=memory["fertilizer"] or "Not provided",
                        )

                # Handle a soil-only statement.
                elif soil_is_provided and not has_question and not crop_match:
                    is_follow_up_answer = True
                    intent = memory["last_intent"] or "irrigation"

                    if not memory["crop_age"]:
                        memory["awaiting"] = "crop_age"
                        answer = (
                            f"{get_local_message('soil_saved', language).format(soil=memory['soil_type'])} "
                            f"{get_local_message('age_prompt', language)}"
                        )
                    else:
                        memory["awaiting"] = None
                        answer = get_local_message(
                            "saved_details",
                            language,
                        ).format(
                            crop=memory["crop"] or "Not provided",
                            soil=memory["soil_type"] or "Not provided",
                            age=memory["crop_age"] or "Not provided",
                            pest=memory["pest"] or "Not provided",
                            symptoms=memory["disease_symptom"] or "Not provided",
                            irrigation=memory["irrigation_need"] or "Not provided",
                            fertilizer=memory["fertilizer"] or "Not provided",
                        )

                # Handle a crop-only statement.
                elif crop_match and not has_question and not soil_match:
                    is_follow_up_answer = True
                    intent = memory["last_intent"] or "irrigation"

                    if not memory["soil_type"]:
                        memory["awaiting"] = "soil_type"
                        answer = (
                            f"{get_local_message('crop_saved', language).format(crop=memory['crop'])} "
                            f"{get_local_message('soil_prompt', language)}"
                        )
                    elif not memory["crop_age"]:
                        memory["awaiting"] = "crop_age"
                        answer = (
                            f"{get_local_message('crop_saved', language).format(crop=memory['crop'])} "
                            f"{get_local_message('age_prompt', language)}"
                        )
                    else:
                        memory["awaiting"] = None
                        answer = get_local_message(
                            "saved_details",
                            language,
                        ).format(
                            crop=memory["crop"] or "Not provided",
                            soil=memory["soil_type"] or "Not provided",
                            age=memory["crop_age"] or "Not provided",
                            pest=memory["pest"] or "Not provided",
                            symptoms=memory["disease_symptom"] or "Not provided",
                            irrigation=memory["irrigation_need"] or "Not provided",
                            fertilizer=memory["fertilizer"] or "Not provided",
                        )

                # Handle short answers to a pending crop question.
                elif (
                    awaiting == "crop"
                    and len(words) <= 5
                    and not has_question
                    and not crop_match
                    and not soil_is_provided
                    and not age_value
                ):
                    memory["crop"] = clean_memory_value(
                        entities["crop"] or question, "crop"
                    )
                    memory["awaiting"] = "soil_type" if not memory["soil_type"] else None
                    intent = memory["last_intent"] or "general"
                    is_follow_up_answer = True
                    answer = (
                        f"{get_local_message('crop_saved', language).format(crop=memory['crop'])} "
                        f"{get_local_message('soil_prompt', language)}"
                        if memory["awaiting"] == "soil_type"
                        else get_local_message(
                            "crop_saved",
                            language,
                        ).format(crop=memory["crop"])
                    )

                # Handle short answers to a pending soil question.
                elif (
                    awaiting == "soil_type"
                    and len(words) <= 5
                    and not has_question
                    and not crop_match
                    and not soil_is_provided
                    and not age_value
                ):
                    memory["soil_type"] = clean_memory_value(
                        entities["soil_type"] or question, "soil_type"
                    )
                    intent = memory["last_intent"] or "irrigation"
                    is_follow_up_answer = True

                    if not memory["crop_age"]:
                        memory["awaiting"] = "crop_age"
                        answer = (
                            f"{get_local_message('soil_saved', language).format(soil=memory['soil_type'])} "
                            f"{get_local_message('age_prompt', language)}"
                        )
                    else:
                        memory["awaiting"] = None
                        answer = get_local_message(
                            "saved_details",
                            language,
                        ).format(
                            crop=memory["crop"] or "Not provided",
                            soil=memory["soil_type"] or "Not provided",
                            age=memory["crop_age"] or "Not provided",
                            pest=memory["pest"] or "Not provided",
                            symptoms=memory["disease_symptom"] or "Not provided",
                            irrigation=memory["irrigation_need"] or "Not provided",
                            fertilizer=memory["fertilizer"] or "Not provided",
                        )

                elif (
                    awaiting == "crop_age"
                    and len(words) <= 5
                    and age_value
                    and not has_question
                ):
                    memory["crop_age"] = age_value
                    memory["awaiting"] = None
                    intent = memory["last_intent"] or "irrigation"
                    is_follow_up_answer = True
                    answer = get_local_message(
                        "saved_details",
                        language,
                    ).format(
                        crop=memory["crop"] or "Not provided",
                        soil=memory["soil_type"] or "Not provided",
                        age=memory["crop_age"] or "Not provided",
                        pest=memory["pest"] or "Not provided",
                        symptoms=memory["disease_symptom"] or "Not provided",
                        irrigation=memory["irrigation_need"] or "Not provided",
                        fertilizer=memory["fertilizer"] or "Not provided",
                    )

                else:
                    # 5. Classify a new farming question or handle pending weather location / scheme check.
                    if awaiting == "weather_location":
                        cleaned_loc = _clean_user_location(question) or _extract_location(question)
                        candidate_intent, cand_score = detect_intent(question)
                        if cleaned_loc and (not looks_like_new_question(question) or candidate_intent in ("weather", "irrigation", "general", "general_agricultural")):
                            memory["farm_location"] = cleaned_loc
                            memory["awaiting"] = None
                            intent = "weather"
                            score = 1.0
                            is_follow_up_answer = False
                        elif looks_like_new_question(question) and candidate_intent not in ("weather", "general"):
                            memory["awaiting"] = None
                            intent = candidate_intent
                            score = cand_score
                        else:
                            memory["farm_location"] = cleaned_loc or question.strip(" .,!?:;")
                            memory["awaiting"] = None
                            intent = "weather"
                            score = 1.0
                            is_follow_up_answer = False
                    elif awaiting == "scheme_check":
                        candidate_intent, cand_score = detect_intent(question)
                        if candidate_intent in ("government_schemes", "general", "general_agricultural") or not looks_like_new_question(question) or any(w in question.lower() for w in ["land", "acre", "tax", "govt", "job", "pension", "owner", "tenant", "crop", "deadline"]):
                            intent = "government_schemes"
                            score = 0.90
                            memory["awaiting"] = None
                        else:
                            memory["awaiting"] = None
                            intent = candidate_intent
                            score = cand_score
                    else:
                        intent, score = detect_intent(question)
                    # Handle answers about older yellow leaves.
                    if (
                        memory.get("last_intent") == "crop_health"
                        and memory.get("crop")
                        and any(
                            phrase in lower_question
                            for phrase in [
                                "older lower leaves",
                                "old lower leaves",
                                "lower leaves",
                                "older leaves",
                            ]
                        )
                    ):
                        crop = memory["crop"]
                        answer = (
                            f"Since the older lower leaves of your {crop} "
                            "are yellow, possible causes include natural aging, "
                            "overwatering, or nutrient deficiency. Check whether "
                            "the soil stays wet for long periods and whether "
                            "yellowing is spreading. Avoid adding fertilizer "
                            "until the cause is clearer. Are the leaves uniformly "
                            "yellow, or do they also have brown spots?"
                        )
                        intent = "crop_health"
                        is_follow_up_answer = True

                    is_contextual_follow_up = any(
                        lower_question.startswith(prefix)
                        for prefix in (
                            "what about ",
                            "what if ",
                            "and the ",
                            "and it ",
                            "also ",
                            "ಇದಕ್ಕೆ ",
                            "ಮತ್ತೆ ",
                            "और ",
                            "इसमें ",
                            "यात ",
                            "आणि ",
                        )
                    )
                    if (
                        score < 0.35
                        and not is_follow_up_answer
                        and is_contextual_follow_up
                        and previous_intent
                        and previous_intent != "general"
                    ):
                        intent = previous_intent
                        score = 0.35
                    elif score < 0.35 and not is_follow_up_answer:
                        intent = "general"

                    memory["last_intent"] = intent

                    if intent == "irrigation" and not memory["crop"]:
                        memory["awaiting"] = "crop"
                        prompts = {
                            "English": "Which crop are you growing?",
                            "Marathi": "तुम्ही कोणते पीक घेत आहात?",
                            "Hindi": "आप कौन सी फसल उगा रहे हैं?",
                            "Kannada": "ನೀವು ಯಾವ ಬೆಳೆ ಬೆಳೆಯುತ್ತಿದ್ದೀರಿ?",
                        }
                        answer = prompts.get(
                            language, prompts["English"]
                        )

                    else:
                        memory["awaiting"] = None
                        answer = get_guidance(intent, language)

                        if memory["crop"]:
                            answer += (
                                "\n\n"
                                + get_local_message(
                                    "remembered_crop",
                                    language,
                                ).format(crop=memory["crop"])
                            )



            
            # Special handling for yellow leaves on the remembered crop.
            
            
            if (
    not is_follow_up_answer
    and intent != "general"
    and not memory["awaiting"]
    and not (
        intent == "crop_health"
        and memory.get("crop")
        and any(
            phrase in lower_question
            for phrase in [
                "brown spots",
                "brown patches",
                "dark spots",
                "black spots",
            ]
        )
        and previous_intent == "crop_health"
    )
            ):
                if rag_retrieval_chain is not None:
                    retrieval_result = rag_retrieval_chain.invoke({
                        "question": question,
                        "language": language,
                        "intent": intent,
                        "context": {
                            "crop": memory["crop"],
                            "soil_type": memory["soil_type"],
                            "crop_age": memory["crop_age"],
                            "pest": memory["pest"],
                            "disease_symptom": memory["disease_symptom"],
                            "irrigation_need": memory["irrigation_need"],
                            "fertilizer": memory["fertilizer"],
                        },
                    })
                    retrieved_docs = retrieval_result.get("evidence", [])
                else:
                    retrieval_result = {}
                    retrieved_docs = []

                # Prefer relevant ingested documents for the farmer's crop.
                # Keep the shared retrieval chain's original evidence ordering.
                if intent == "crop_health" and memory.get("crop"):
                    crop_key = str(memory["crop"]).strip().casefold()
                    matching_documents = [
                        item
                        for item in retrieved_docs
                        if item.get("document_id")
                        and str(item.get("crop") or "").strip().casefold()
                        == crop_key
                    ]
                    if matching_documents:
                        matching_ids = {id(item) for item in matching_documents}
                        retrieved_docs = matching_documents + [
                            item for item in retrieved_docs
                            if id(item) not in matching_ids
                        ]

                if retrieved_docs:
                    best_doc = retrieved_docs[0]
                    if (
                        intent == "irrigation"
                        and memory.get("crop")
                        and memory.get("soil_type")
                    ):
                        crop = memory["crop"]
                        soil = memory["soil_type"]
                        age = memory.get("crop_age")
                        soil_description = (
                            soil if soil.casefold().endswith("soil") else f"{soil} soil"
                        )

                        if language == "English":
                            age_text = f", about {age} old" if age else ""
                            personalized = (
                                f"For your {crop} in {soil_description}{age_text}, "
                                "check moisture near the roots regularly. Water when "
                                "the root zone begins to "
                                "dry, and avoid waterlogging. Adjust watering according "
                                "to rainfall, temperature, and plant condition."
                            )

                        elif language == "Marathi":
                            personalized = (
                                f"तुमच्या {crop} पिकासाठी आणि {soil} मातीत, "
                                "मुळांजवळील ओलावा नियमित तपासा. मुळांजवळची माती कोरडी होऊ "
                                "लागल्यास पाणी द्या. जास्त पाणी साचू देऊ नका. "
                                "पाऊस, तापमान आणि पिकाची स्थिती लक्षात घ्या."
                            )

                        elif language == "Hindi":
                            personalized = (
                                f"आपकी {crop} की फसल और {soil} मिट्टी के लिए, "
                                "जड़ों के पास की नमी नियमित जाँचें। जड़ों के पास "
                                "की मिट्टी सूखने लगे "
                                "तो पानी दें। पानी जमा न होने दें और बारिश, "
                                "तापमान तथा पौधों की स्थिति का ध्यान रखें।"
                            )

                        elif language == "Kannada":
                            personalized = (
                                f"ನಿಮ್ಮ {crop} ಬೆಳೆಗೆ ಮತ್ತು {soil} ಮಣ್ಣಿನಲ್ಲಿ, "
                                "ಬೇರುಗಳ ಬಳಿಯ ತೇವಾಂಶವನ್ನು ನಿಯಮಿತವಾಗಿ ಪರಿಶೀಲಿಸಿ. "
                                "ಮಣ್ಣು ಒಣಗಲು ಆರಂಭಿಸಿದಾಗ ನೀರು ಕೊಡಿ; ನೀರು ನಿಲ್ಲದಂತೆ "
                                "ನೋಡಿ. ಮಳೆ, ತಾಪಮಾನ ಮತ್ತು ಸಸ್ಯದ ಸ್ಥಿತಿಗೆ ಅನುಗುಣವಾಗಿ "
                                "ನೀರಾವರಿಯನ್ನು ಹೊಂದಿಸಿ."
                            )

                        else:
                            personalized = best_doc["text"]

                        answer = personalized + "\n\n" + best_doc["text"]

                    else:
                        answer = best_doc["text"]


                    if memory.get("crop"):
                        answer += get_local_message(
                            "context_details",
                            language,
                        ).format(
                            crop=memory["crop"] or "Not provided",
                            soil=memory["soil_type"] or "Not provided",
                            age=memory["crop_age"] or "Not provided",
                        )


                else:
                    if (
                        intent == "crop_health"
                        and memory.get("crop")
                        and any(
                            phrase in question.lower()
                            for phrase in [
                                "yellow",
                                "turning yellow",
                                "yellowing",
                            ]
                        )
                    ):
                        crop = memory["crop"]

                        if language == "English":
                            answer = (
                                f"For your {crop}, yellow leaves can be caused by "
                                "overwatering, nutrient deficiencies, pests, or disease. "
                                "Check whether the soil stays wet for a long time, inspect "
                                "both sides of the leaves for insects or spots, and note "
                                "whether older or newer leaves are affected. Avoid adding "
                                "fertilizer or pesticides without identifying the likely "
                                "cause. Are the older lower leaves yellow, or the newer "
                                "upper leaves?"
                            )
                        elif language == "Marathi":
                            answer = (
                                f"तुमच्या {crop} पिकात पाने पिवळी होण्याची कारणे "
                                "जास्त पाणी, पोषक घटकांची कमतरता, कीड किंवा रोग असू शकतात. "
                                "माती बराच वेळ ओली राहते का ते तपासा आणि पानांच्या दोन्ही "
                                "बाजूंना कीड किंवा डाग आहेत का ते पाहा. जुनी खालची पाने "
                                "पिवळी आहेत की नवीन वरची पाने?"
                            )
                        else:
                            answer = (
                                f"आपकी {crop} की पत्तियाँ अधिक पानी, पोषक तत्वों की कमी, "
                                "कीट या रोग के कारण पीली हो सकती हैं। देखें कि मिट्टी "
                                "लंबे समय तक गीली तो नहीं रहती और पत्तियों के दोनों तरफ "
                                "कीट या धब्बे तो नहीं हैं। क्या नीचे की पुरानी पत्तियाँ "
                                "पीली हैं या ऊपर की नई पत्तियाँ?"
                            )


                    if (
                        intent == "irrigation"
                        and memory.get("crop")
                        and memory.get("soil_type")
                    ):
                        crop = memory["crop"]
                        soil = memory["soil_type"]
                        age = memory.get("crop_age")
                        soil_description = (
                            soil
                            if soil.casefold().endswith("soil")
                            else f"{soil} soil"
                        )

                        if language == "English":
                            age_text = f", about {age} old" if age else ""
                            answer = (
                                f"For your {crop} in {soil_description}{age_text}, "
                                "check moisture near the roots regularly. Water when "
                                "the root zone begins to dry. Avoid waterlogging and "
                                "adjust watering according to rainfall, temperature, "
                                "and plant condition."
                            )
                        elif language == "Marathi":
                            answer = (
                                f"तुमच्या {crop} पिकासाठी आणि {soil_description} मातीत, "
                                "मुळांजवळील ओलावा नियमित तपासा. मुळांजवळची माती "
                                "कोरडी होऊ लागल्यास पाणी द्या. जास्त पाणी साचू देऊ नका."
                            )
                        elif language == "Hindi":
                            answer = (
                                f"आपकी {crop} की फसल और {soil_description} मिट्टी के लिए, "
                                "जड़ों के पास की नमी नियमित जाँचें। जड़ों के पास "
                                "की मिट्टी सूखने लगे तो पानी दें और पानी जमा न होने दें।"
                            )

                        answer += f"\n\nCrop: {crop}\nSoil: {soil}"
                        if age:
                            answer += f"\nCrop age: {age}"

            specialist_response = None
            quality = None
            is_review_enqueued = False
            if not is_follow_up_answer and not memory.get("awaiting"):
                resolved_location = (
                    data.get("location")
                    or extract_weather_location(question)
                    or memory.get("farm_location")
                    or memory.get("location")
                    or memory.get("district")
                )
                live_request = {
                    "query": question,
                    "commodity": data.get("commodity") or memory.get("crop"),
                    "crop": memory.get("crop"),
                    "soil_type": memory.get("soil_type"),
                    "crop_age": memory.get("crop_age"),
                    "state": data.get("state"),
                    "district": data.get("district"),
                    "market": data.get("market"),
                    "latitude": _optional_coordinate(data.get("latitude")) or memory.get("latitude"),
                    "longitude": _optional_coordinate(data.get("longitude")) or memory.get("longitude"),
                    "location": resolved_location,
                    "active_scheme": memory.get("active_scheme"),
                    "scheme_answers": memory.get("scheme_answers"),
                }
                specialist_response = await route_specialist(
                    intent=intent,
                    language=language,
                    draft_answer=answer,
                    evidence=retrieved_docs,
                    request_context=live_request,
                )
                if intent != "irrigation":
                    answer = specialist_response.message
                if specialist_response and specialist_response.live_data_status == "location_required":
                    memory["awaiting"] = "weather_location"
                    memory["last_intent"] = "weather"
                elif specialist_response and specialist_response.live_data_status == "preliminary_check":
                    if any(term in specialist_response.message for term in ["Missing Information", "Please provide", "अतिरिक्त जानकारी", "अधिक माहिती", "ಹೆಚ್ಚಿನ ಮಾಹಿತಿ"]):
                        memory["awaiting"] = "scheme_check"
                    else:
                        memory["awaiting"] = None
                elif specialist_response and specialist_response.live_data_status == "success":
                    if resolved_location:
                        memory["farm_location"] = resolved_location
                quality = score_response(
                    evidence=retrieved_docs,
                    language=language,
                    intent=intent,
                    live_status=specialist_response.live_data_status,
                )
                if quality["review_required"]:
                    if intent != "irrigation":
                        enqueue_review(intent, language, quality["score"])
                        is_review_enqueued = True
                    review_notes = {
                        "English": (
                            "This low-confidence response is pending review by an "
                            "agricultural extension worker; no human review has occurred."
                        ),
                        "Hindi": (
                            "यह कम-विश्वास वाला उत्तर कृषि विस्तार कर्मचारी की समीक्षा "
                            "के लिए लंबित है; अभी किसी व्यक्ति ने इसकी समीक्षा नहीं की है।"
                        ),
                        "Marathi": (
                            "हा कमी-विश्वासाचा प्रतिसाद कृषी विस्तार अधिकाऱ्यांच्या "
                            "समीक्षेसाठी प्रलंबित आहे; अद्याप मानवी समीक्षा झालेली नाही."
                        ),
                        "Kannada": (
                            "ಈ ಕಡಿಮೆ-ವಿಶ್ವಾಸದ ಉತ್ತರ ಕೃಷಿ ವಿಸ್ತರಣಾ ಕಾರ್ಯಕರ್ತರ ಪರಿಶೀಲನೆಗೆ "
                            "ಬಾಕಿಯಿದೆ; ಇದುವರೆಗೆ ಮಾನವ ಪರಿಶೀಲನೆ ನಡೆದಿಲ್ಲ."
                        ),
                    }
                    if is_review_enqueued:
                        answer += "\n\n" + review_notes[language]

            response_payload = {
                "type": "assistant_response",
                "intent": intent,
                "similarity": round(score, 3),
                "message": answer,
                "source": (
                    specialist_response.source
                    if specialist_response and intent in ("market_prices", "weather", "government_schemes")
                    else (
                        (specialist_response.source if specialist_response else None)
                        or (
                            retrieved_docs[0].get("source")
                            if not is_follow_up_answer
                            and intent != "general"
                            and retrieved_docs
                            else None
                        )
                    )
                ),
                "source_url": (
                    specialist_response.source_url
                    if specialist_response and intent in ("market_prices", "weather", "government_schemes")
                    else (
                        (specialist_response.source_url if specialist_response else None)
                        or (
                            retrieved_docs[0].get("source_url")
                            if not is_follow_up_answer
                            and intent != "general"
                            and retrieved_docs
                            else None
                        )
                    )
                ),
                "source_metadata": (
                    {
                        key: retrieved_docs[0][key]
                        for key in (
                            "geographic_scope",
                            "content_type",
                            "source_note",
                            "title",
                            "topic",
                            "crop",
                            "language",
                            "document_id",
                            "publication_date",
                            "section_heading",
                        )
                        if retrieved_docs[0].get(key)
                    }
                    if not is_follow_up_answer
                    and intent != "general"
                    and intent not in ("market_prices", "weather", "government_schemes")
                    and retrieved_docs
                    else None
                ),
                "specialist": (
                    {
                        "intent": specialist_response.intent,
                        "live_data_status": specialist_response.live_data_status,
                        "retrieved_at": specialist_response.retrieved_at,
                    }
                    if specialist_response
                    else None
                ),
                "confidence_score": quality["score"] if quality else None,
                "confidence_level": quality["level"] if quality else "not_applicable",
                "confidence_factors": quality["factors"] if quality else None,
                "review_required": (
                    is_review_enqueued
                    if intent == "irrigation"
                    else (quality["review_required"] if quality else False)
                ),
                "review_status": (
                    "pending"
                    if (
                        is_review_enqueued
                        if intent == "irrigation"
                        else (quality and quality["review_required"])
                    )
                    else "not_required"
                ),
                "demo": USE_MOCK_AI,
                "language": language,
                "entities": {
                    "crop": memory["crop"],
                    "soil_type": memory["soil_type"],
                    "crop_age": memory["crop_age"],
                    "pest": memory["pest"],
                    "disease_symptom": memory["disease_symptom"],
                    "irrigation_need": memory["irrigation_need"],
                    "fertilizer": memory["fertilizer"],
                    "preferred_language": memory["preferred_language"],
                    "last_intent": memory["last_intent"],
                },
            }

            if conversation_store:
                try:
                    turn_result = conversation_store.save_turn(
                        session_id=session_id,
                        conversation_id=conversation_id,
                        question=question,
                        answer=answer,
                        language=language,
                        intent=intent,
                        state=memory,
                    )
                    if turn_result and isinstance(turn_result, dict):
                        response_payload["message_id"] = turn_result.get("assistant_message_id")
                except (OSError, sqlite3.Error, ValueError):
                    logger.exception("Could not persist the conversation turn.")

            try:
                await websocket.send_json(response_payload)
            except WebSocketDisconnect:
                raise


    except WebSocketDisconnect:
        print("WebSocket client disconnected")

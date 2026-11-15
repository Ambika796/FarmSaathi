import asyncio
import base64
import logging
import os
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sarvamai import SarvamAI

from security import check_voice_rate_limit

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/voice", tags=["Voice"])

_SARVAM_LANGUAGE_MAP = {
    "hi-in": "hi-IN",
    "hindi": "hi-IN",
    "hi": "hi-IN",
    "kn-in": "kn-IN",
    "kannada": "kn-IN",
    "kn": "kn-IN",
    "en-in": "en-IN",
    "english": "en-IN",
    "en": "en-IN",
    "mr-in": "mr-IN",
    "marathi": "mr-IN",
    "mr": "mr-IN",
}


def ensure_live_sarvam_enabled():
    if os.getenv("USE_MOCK_AI", "true").strip().lower() == "true":
        raise HTTPException(
            status_code=503,
            detail="Live Sarvam services are disabled in mock mode.",
        )


def get_sarvam_client():
    api_key = os.getenv("SARVAM_API_KEY")

    if not api_key:
        logger.error("SARVAM_API_KEY is not configured in backend environment.")
        raise HTTPException(
            status_code=500,
            detail="Voice service is not configured on the server.",
        )

    return SarvamAI(api_subscription_key=api_key)


@router.post("/stt", dependencies=[Depends(check_voice_rate_limit)])
async def speech_to_text(file: UploadFile = File(...)):
    """Convert a short audio recording into text."""
    ensure_live_sarvam_enabled()

    allowed_types = {
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/mpeg",
        "audio/mp3",
        "audio/webm",
        "audio/webm;codecs=opus",
        "audio/ogg",
        "audio/ogg;codecs=opus",
        "audio/mp4",
        "audio/aac",
        "application/octet-stream",
    }

    content_type = (file.content_type or "").lower().strip()
    allowed = (
        not content_type
        or content_type in allowed_types
        or content_type.startswith("audio/webm;")
        or content_type.startswith("audio/ogg;")
        or content_type.startswith("audio/mp4;")
    )

    if not allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio format: {content_type}",
        )

    try:
        audio_data = await file.read()

        if not audio_data:
            raise HTTPException(
                status_code=400,
                detail="The uploaded audio file is empty.",
            )

        if len(audio_data) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Audio file is too large. Please record a shorter clip.",
            )

        client = get_sarvam_client()

        def transcribe():
            return client.speech_to_text.transcribe(
                file=BytesIO(audio_data),
                model="saaras:v4",
                mode="transcribe",
            )

        result = await asyncio.to_thread(transcribe)

        return {
            "text": result.transcript,
            "language_code": result.language_code,
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Sarvam STT transcription failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail=(
                "Speech recognition failed. Check Sarvam API access, "
                "credits, and the audio format."
            ),
        ) from exc
    finally:
        await file.close()


class SpeechRequest(BaseModel):
    text: str
    language_code: str = "hi-IN"


@router.post("/tts", dependencies=[Depends(check_voice_rate_limit)])
async def text_to_speech(request: SpeechRequest):
    """Convert text into audio that the browser can play."""
    ensure_live_sarvam_enabled()

    raw_code = (request.language_code or "").strip().casefold()
    language_code = _SARVAM_LANGUAGE_MAP.get(raw_code)

    if not language_code:
        raise HTTPException(
            status_code=400,
            detail="Supported languages: Hindi, Kannada, English, and Marathi.",
        )

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Please provide text to speak.",
        )

    if len(text) > 2500:
        raise HTTPException(
            status_code=400,
            detail="Text is too long. Please provide no more than 2500 characters.",
        )

    try:
        client = get_sarvam_client()

        def synthesize():
            return client.text_to_speech.convert(
                text=text,
                language_code=language_code,
                model="bulbul:v4-flash",
            )

        result = await asyncio.to_thread(synthesize)

        if not result.audios:
            raise HTTPException(
                status_code=502,
                detail="Sarvam returned no audio.",
            )

        audio_bytes = base64.b64decode(result.audios[0])

        return StreamingResponse(
            BytesIO(audio_bytes),
            media_type="audio/wav",
            headers={"Content-Disposition": 'inline; filename="farm-saathi.wav"'},
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Sarvam TTS synthesis failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Text-to-speech failed. Please try again later.",
        ) from exc

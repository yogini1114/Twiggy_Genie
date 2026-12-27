"""Server-side voice STT (gemini-3.5-transcribe) and TTS (gemini-3.8-flash-lite-tts) helpers."""

from __future__ import annotations

import os
import re
from typing import Any

ALLOWED_AUDIO_MIME = {
    "audio/webm",
    "audio/mp4",
    "audio/mpeg",
    "audio/mp3",
    "audio/wav",
    "audio/ogg",
    "audio/x-m4a",
    "audio/aac",
}


def _get_audio_client() -> Any:
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "MY_GEMINI_API_KEY":
        raise RuntimeError("Voice features require GEMINI_API_KEY in your .env file.")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    return genai.Client(
        api_key=api_key,
        http_options={
            "api_version": "v1beta",
            "headers": {"User-Agent": "aistudio-build"},
        },
    )


def _normalize_mime(raw: str | None) -> str:
    base = str(raw or "audio/webm").split(";")[0].strip().lower()
    if base == "audio/m4a":
        return "audio/mp4"
    return base if base in ALLOWED_AUDIO_MIME else "audio/webm"


def _extract_base64(raw: str) -> str:
    value = str(raw or "").strip()
    if value.lower().startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    value = re.sub(r"\s+", "", value)
    return value


def transcribe_audio(
    audio_base64: str,
    mime_type: str | None = "audio/webm",
    language: str = "en",
) -> str:
    client = _get_audio_client()
    clean_base64 = _extract_base64(audio_base64)
    if not clean_base64:
        raise ValueError("Recorded audio was empty. Please speak clearly and try again.")

    if language == "hi":
        hint = "Transcribe this food-ordering voice message accurately in Hindi (Devanagari). Return only the spoken words, nothing else."
    elif language == "hinglish":
        hint = "Transcribe this food-ordering voice message accurately in natural Hinglish (Hindi/English in Roman script). Return only the spoken words, nothing else."
    else:
        hint = "Transcribe this food-ordering voice message accurately. Return only the spoken words, nothing else."

    interaction = client.interactions.create(
        model="gemini-3.5-transcribe",
        input=[
            {
                "type": "audio",
                "data": clean_base64,
                "mime_type": _normalize_mime(mime_type),
            },
            {
                "type": "text",
                "text": hint,
            },
        ],
        store=False,
    )
    text = (getattr(interaction, "output_text", None) or "").strip()
    if not text:
        raise ValueError("No speech detected. Please try speaking closer to the microphone.")
    return text


def synthesize_speech(text: str, language: str = "en") -> dict[str, str]:
    client = _get_audio_client()
    cleaned = re.sub(r"\*\*", "", str(text or ""))
    cleaned = re.sub(r"[*_`#]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()[:800]
    if not cleaned:
        raise ValueError("No text to read aloud.")

    interaction = client.interactions.create(
        model="gemini-3.8-flash-lite-tts",
        input=[
            {
                "type": "text",
                "text": cleaned,
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "style": "Warm, clear, concise food-ordering assistant",
                    }
                ],
            }
        ],
        response_format={"type": "audio"},
        generation_config={
            "speech_config": [
                {
                    "language": "hi-IN" if language == "hi" else "en-IN",
                    "voice": "Kore",
                }
            ]
        },
        store=False,
    )
    audio = getattr(interaction, "output_audio", None)
    data = getattr(audio, "data", None) if audio is not None else None
    mime_type = getattr(audio, "mime_type", None) if audio is not None else None
    if isinstance(audio, dict):
        data = audio.get("data")
        mime_type = audio.get("mime_type")

    if not data:
        raise RuntimeError("Voice synthesis returned empty audio.")
    return {
        "audioBase64": str(data),
        "mimeType": str(mime_type or "audio/wav"),
    }

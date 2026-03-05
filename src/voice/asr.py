"""Whisper ASR — Automatic Speech Recognition for voice input.

Implements the ASR component of the Voice AI pipeline:
ASR → NLU → action → response

Uses OpenAI Whisper for transcription.
"""

import whisper
import torch

# Singleton model
_model = None


def get_whisper_model(model_size: str = "base"):
    """Load Whisper model.

    Args:
        model_size: Model size — 'tiny', 'base', 'small', 'medium', 'large'.
            'base' is recommended for MVP (good accuracy, fast inference).

    Returns:
        Loaded Whisper model.
    """
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🎤 Loading Whisper ({model_size}) on {device}...")
        _model = whisper.load_model(model_size, device=device)
        print("✅ Whisper model loaded")
    return _model


def transcribe_audio(audio_path: str, language: str = "en") -> dict:
    """Transcribe audio file to text using Whisper.

    Args:
        audio_path: Path to audio file (WAV, MP3, M4A, etc.).
        language: Language code (default: 'en').

    Returns:
        Dict with 'text', 'language', and 'segments'.
    """
    model = get_whisper_model()

    result = model.transcribe(
        audio_path,
        language=language,
        task="transcribe",
        fp16=False,  # More compatible across devices
    )

    return {
        "text": result["text"].strip(),
        "language": result.get("language", language),
        "segments": [
            {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip(),
            }
            for seg in result.get("segments", [])
        ],
    }

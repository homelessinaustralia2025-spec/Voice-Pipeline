"""Local Text-to-Speech (TTS) wrapper powered by Kokoro-82M.

Converts text into 24 kHz mono audio waveforms entirely on-device using the
Kokoro library (`KPipeline`), supports voice selection, optional WAV export,
and local speaker playback via sounddevice. Zero cloud API dependencies.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

KOKORO_SAMPLE_RATE = 24000
KOKORO_REPO_ID = "hexgrad/Kokoro-82M"

# Curated catalog of verified Kokoro-82M English voices.
VOICE_CATALOG: Dict[str, Dict[str, str]] = {
    "af_heart": {"lang": "a", "accent": "American English", "gender": "Female", "style": "Warm, natural"},
    "af_bella": {"lang": "a", "accent": "American English", "gender": "Female", "style": "Expressive, bright"},
    "af_nicole": {"lang": "a", "accent": "American English", "gender": "Female", "style": "Soft, calm"},
    "af_sarah": {"lang": "a", "accent": "American English", "gender": "Female", "style": "Clear, balanced"},
    "af_sky": {"lang": "a", "accent": "American English", "gender": "Female", "style": "Crisp, modern"},
    "am_adam": {"lang": "a", "accent": "American English", "gender": "Male", "style": "Steady, grounded"},
    "am_michael": {"lang": "a", "accent": "American English", "gender": "Male", "style": "Warm, conversational"},
    "bf_emma": {"lang": "b", "accent": "British English", "gender": "Female", "style": "Clear, poised"},
    "bf_isabella": {"lang": "b", "accent": "British English", "gender": "Female", "style": "Gentle, articulate"},
    "bm_george": {"lang": "b", "accent": "British English", "gender": "Male", "style": "Measured, neutral"},
    "bm_lewis": {"lang": "b", "accent": "British English", "gender": "Male", "style": "Warm, narrative"},
}


class TTSError(RuntimeError):
    """Base exception for local TTS pipeline errors."""


class VoiceValidationError(TTSError):
    """Raised when an invalid voice or speed setting is requested."""


class ModelLoadError(TTSError):
    """Raised when Kokoro-82M weights fail to download or initialize."""


class SynthesisError(TTSError):
    """Raised when audio generation fails."""


class PlaybackError(TTSError):
    """Raised when local audio playback fails."""


def infer_lang_code(voice: str) -> str:
    """Infer Kokoro language code from voice ID prefix (e.g. 'af_heart' -> 'a')."""
    if voice in VOICE_CATALOG:
        return VOICE_CATALOG[voice]["lang"]
    if len(voice) >= 2 and voice[0] in ("a", "b", "e", "f", "h", "i", "j", "p", "z"):
        return voice[0]
    raise VoiceValidationError(
        f"Cannot infer Kokoro language code from voice '{voice}'. "
        f"Known voices: {', '.join(sorted(VOICE_CATALOG))}"
    )


def chunk_text(text: str, max_chars: int = 240) -> List[str]:
    """Split long text into sentence-aware chunks suitable for smooth synthesis."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if max_chars < 20:
        raise ValueError("max_chars must be at least 20.")

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Break overly long sentences at word boundaries.
            words = sentence.split(" ")
            part = ""
            for word in words:
                candidate = f"{part} {word}".strip()
                if len(candidate) <= max_chars:
                    part = candidate
                else:
                    if part:
                        chunks.append(part)
                    part = word
            if part:
                chunks.append(part)
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)
    return chunks


@dataclasses.dataclass(frozen=True)
class TTSConfig:
    """Configuration for the local Kokoro-82M TTS wrapper."""

    voice: str = "af_heart"
    lang_code: Optional[str] = None
    speed: float = 1.0
    sample_rate: int = KOKORO_SAMPLE_RATE
    repo_id: str = KOKORO_REPO_ID
    device: Optional[str] = None
    local_files_only: bool = False

    def validate(self) -> None:
        if not self.voice or not self.voice.strip():
            raise VoiceValidationError("Voice name cannot be empty.")
        if not (0.5 <= self.speed <= 2.0):
            raise VoiceValidationError(
                f"Speech speed {self.speed} is out of range (0.5 to 2.0)."
            )
        if self.sample_rate <= 0:
            raise VoiceValidationError("sample_rate must be positive.")
        if self.lang_code is None:
            infer_lang_code(self.voice)

    @property
    def resolved_lang_code(self) -> str:
        return self.lang_code or infer_lang_code(self.voice)


@dataclasses.dataclass(frozen=True)
class SynthesisResult:
    """Container holding generated waveform metadata and samples."""

    text: str
    voice: str
    sample_rate: int
    duration: float
    chunks: int
    audio: object  # numpy.ndarray float32 mono waveform


class KokoroTTS:
    """Local text-to-speech engine backed by Kokoro-82M (`kokoro.KPipeline`)."""

    def __init__(self, config: Optional[TTSConfig] = None) -> None:
        self.config = config or TTSConfig()
        self.config.validate()
        self._pipelines: Dict[str, object] = {}

    def _get_pipeline(self, lang_code: str):
        if lang_code in self._pipelines:
            return self._pipelines[lang_code]

        if self.config.local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"

        try:
            from kokoro import KPipeline
        except ImportError as exc:
            raise ModelLoadError(
                "kokoro is not installed. Run: pip install kokoro soundfile torch"
            ) from exc

        logger.info(
            "Loading Kokoro-82M pipeline (lang_code='%s', repo_id='%s')...",
            lang_code,
            self.config.repo_id,
        )
        try:
            kwargs = {"lang_code": lang_code, "repo_id": self.config.repo_id}
            if self.config.device:
                kwargs["device"] = self.config.device
            pipeline = KPipeline(**kwargs)
        except Exception as exc:
            hint = (
                " Ensure espeak-ng is installed on your OS and that model weights "
                "are downloaded via 'python download_models.py'."
            )
            raise ModelLoadError(f"Failed to initialize Kokoro pipeline: {exc}.{hint}") from exc

        self._pipelines[lang_code] = pipeline
        return pipeline

    def load_model(self) -> None:
        """Eagerly load the Kokoro pipeline and trigger weight downloads if needed."""
        self._get_pipeline(self.config.resolved_lang_code)

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> SynthesisResult:
        """Convert text into a single concatenated float32 mono waveform."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise SynthesisError("Cannot synthesize empty text.")

        active_voice = voice or self.config.voice
        active_speed = self.config.speed if speed is None else speed
        if not (0.5 <= active_speed <= 2.0):
            raise VoiceValidationError(
                f"Speech speed {active_speed} is out of range (0.5 to 2.0)."
            )
        lang_code = self.config.lang_code or infer_lang_code(active_voice)
        pipeline = self._get_pipeline(lang_code)

        try:
            import numpy as np
        except ImportError as exc:
            raise SynthesisError("numpy is required for audio assembly.") from exc

        pieces = chunk_text(cleaned_text)
        segments: List[np.ndarray] = []

        try:
            for piece in pieces:
                generator = pipeline(piece, voice=active_voice, speed=active_speed)
                for _graphemes, _phonemes, audio_chunk in generator:
                    if audio_chunk is None:
                        continue
                    arr = (
                        audio_chunk.detach().cpu().numpy()
                        if hasattr(audio_chunk, "detach")
                        else np.asarray(audio_chunk)
                    )
                    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                    if arr.size > 0:
                        segments.append(arr)
        except Exception as exc:
            raise SynthesisError(f"Kokoro synthesis failed: {exc}") from exc

        if not segments:
            raise SynthesisError("Kokoro returned no audio samples for the input text.")

        combined = np.concatenate(segments)
        duration = float(combined.size) / float(self.config.sample_rate)
        return SynthesisResult(
            text=cleaned_text,
            voice=active_voice,
            sample_rate=self.config.sample_rate,
            duration=duration,
            chunks=len(pieces),
            audio=combined,
        )

    def save_wav(self, result: SynthesisResult, output_path: str | Path) -> Path:
        """Persist synthesized audio to a WAV file on disk."""
        try:
            import soundfile as sf
        except ImportError as exc:
            raise TTSError("soundfile is required to save WAV files. Run: pip install soundfile") from exc

        path = Path(output_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), result.audio, result.sample_rate)
        logger.info("Saved synthesized audio (%.2fs) to %s", result.duration, path)
        return path

    def play(self, result: SynthesisResult, blocking: bool = True) -> None:
        """Play synthesized audio through the default local output device."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise PlaybackError(
                "sounddevice is required for speaker playback. "
                "Run: pip install sounddevice (or pass --save-wav on headless machines)."
            ) from exc

        try:
            sd.play(result.audio, samplerate=result.sample_rate)
            if blocking:
                sd.wait()
        except KeyboardInterrupt:
            sd.stop()
            logger.info("Audio playback interrupted by user.")
        except Exception as exc:
            raise PlaybackError(
                f"Failed to play audio: {exc}. Confirm an audio output device is available."
            ) from exc

    def speak(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        save_path: Optional[str | Path] = None,
        play_audio: bool = True,
    ) -> SynthesisResult:
        """Synthesize text, optionally write to WAV, and play locally."""
        result = self.synthesize(text, voice=voice, speed=speed)
        if save_path is not None:
            self.save_wav(result, save_path)
        if play_audio:
            self.play(result)
        return result


def list_voices() -> List[Tuple[str, Dict[str, str]]]:
    """Return sorted (voice_id, metadata) tuples."""
    return sorted(VOICE_CATALOG.items(), key=lambda item: item[0])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local Text-to-Speech using Kokoro-82M."
    )
    parser.add_argument("--text", type=str, help="Text to synthesize into speech.")
    parser.add_argument(
        "--voice",
        default="af_heart",
        help="Kokoro voice ID (default: af_heart). Use --list-voices to view all.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech rate multiplier between 0.5 and 2.0 (default: 1.0).",
    )
    parser.add_argument(
        "--save-wav",
        type=str,
        default=None,
        help="Optional output path to save synthesized WAV audio.",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Skip live audio playback (useful on headless servers or CI).",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="Print available Kokoro-82M voices and exit.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached local model weights only without contacting Hugging Face Hub.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)

    if args.list_voices:
        print("Available Kokoro-82M voices:")
        for voice_id, meta in list_voices():
            print(f"  {voice_id:<14} {meta['accent']:<18} {meta['gender']:<7} {meta['style']}")
        return 0

    if not args.text:
        print("Error: --text is required unless --list-voices is set.", file=sys.stderr)
        return 2

    config = TTSConfig(
        voice=args.voice,
        speed=args.speed,
        local_files_only=args.offline,
    )

    try:
        tts = KokoroTTS(config)
        result = tts.speak(
            args.text,
            save_path=args.save_wav,
            play_audio=not args.no_play,
        )
    except TTSError as exc:
        logger.error("%s", exc)
        return 1

    logger.info(
        "Synthesized %.2fs of audio across %d chunk(s) using voice '%s'.",
        result.duration,
        result.chunks,
        result.voice,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

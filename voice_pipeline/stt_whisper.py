"""Local Speech-to-Text (STT) wrapper powered by faster-whisper.

Supports transcribing audio files or recording directly from a microphone
using sounddevice + numpy with optional silence detection. Runs 100% locally
with zero cloud API dependencies.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
import tempfile
import wave
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

VALID_MODELS = ("tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium")
VALID_DEVICES = ("auto", "cpu", "cuda")
VALID_COMPUTE_TYPES = ("default", "int8", "int8_float16", "float16", "float32")
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1


class STTError(RuntimeError):
    """Base exception for local STT pipeline errors."""


class ModelLoadError(STTError):
    """Raised when the faster-whisper model cannot be downloaded or initialized."""


class AudioInputError(STTError):
    """Raised when an audio file is missing/invalid or microphone capture fails."""


class TranscriptionError(STTError):
    """Raised when Whisper fails to transcribe valid audio input."""


@dataclasses.dataclass(frozen=True)
class STTConfig:
    """Configuration for the local Whisper STT wrapper."""

    model_size: str = "base"
    device: str = "auto"
    compute_type: str = "int8"
    language: Optional[str] = "en"
    beam_size: int = 5
    vad_filter: bool = True
    sample_rate: int = DEFAULT_SAMPLE_RATE
    download_root: Optional[str] = None
    local_files_only: bool = False
    cpu_threads: int = 0

    def validate(self) -> None:
        if self.model_size not in VALID_MODELS:
            raise ValueError(
                f"Unsupported Whisper model '{self.model_size}'. "
                f"Choose one of: {', '.join(VALID_MODELS)}"
            )
        if self.device not in VALID_DEVICES:
            raise ValueError(
                f"Unsupported device '{self.device}'. "
                f"Choose one of: {', '.join(VALID_DEVICES)}"
            )
        if self.compute_type not in VALID_COMPUTE_TYPES:
            raise ValueError(
                f"Unsupported compute_type '{self.compute_type}'. "
                f"Choose one of: {', '.join(VALID_COMPUTE_TYPES)}"
            )
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer.")
        if self.beam_size < 1:
            raise ValueError("beam_size must be at least 1.")


@dataclasses.dataclass(frozen=True)
class TranscriptionSegment:
    """Single timestamped segment returned by Whisper."""

    start: float
    end: float
    text: str


@dataclasses.dataclass(frozen=True)
class TranscriptionResult:
    """Structured transcription result with timing metadata."""

    text: str
    language: str
    language_probability: float
    duration: float
    segments: Tuple[TranscriptionSegment, ...] = ()


def compute_rms_int16(pcm_bytes: bytes) -> float:
    """Compute normalized RMS amplitude (0.0 to 1.0) for mono 16-bit PCM bytes."""
    import array
    import math

    if not pcm_bytes:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq) / 32768.0


def save_pcm_to_wav(
    pcm_bytes: bytes,
    output_path: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> Path:
    """Write raw 16-bit little-endian PCM bytes to a standard WAV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return output_path


def _resolve_device_and_compute(device: str, compute_type: str) -> Tuple[str, str]:
    """Resolve 'auto' device selection with graceful fallback to CPU int8."""
    if device != "auto":
        if device == "cpu" and compute_type in ("float16", "int8_float16"):
            logger.warning(
                "compute_type='%s' is not optimal on CPU; falling back to 'int8'.",
                compute_type,
            )
            return "cpu", "int8"
        return device, compute_type

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            resolved_compute = "float16" if compute_type == "default" else compute_type
            return "cuda", resolved_compute
    except Exception:
        logger.debug("CUDA probe failed; defaulting to CPU.", exc_info=True)

    resolved_compute = "int8" if compute_type in ("default", "float16", "int8_float16") else compute_type
    return "cpu", resolved_compute


class WhisperSTT:
    """Local speech-to-text engine backed by faster-whisper (CTranslate2)."""

    def __init__(self, config: Optional[STTConfig] = None) -> None:
        self.config = config or STTConfig()
        self.config.validate()
        self._model = None
        self._resolved_device: Optional[str] = None
        self._resolved_compute: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self) -> None:
        """Download (if needed) and load the Whisper model into memory."""
        if self._model is not None:
            return

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ModelLoadError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        device, compute_type = _resolve_device_and_compute(
            self.config.device, self.config.compute_type
        )
        local_only = self.config.local_files_only or os.environ.get("HF_HUB_OFFLINE") == "1"

        download_root = self.config.download_root
        if download_root:
            Path(download_root).mkdir(parents=True, exist_ok=True)

        logger.info(
            "Loading faster-whisper model='%s' device='%s' compute_type='%s' local_only=%s",
            self.config.model_size,
            device,
            compute_type,
            local_only,
        )

        try:
            self._model = WhisperModel(
                self.config.model_size,
                device=device,
                compute_type=compute_type,
                download_root=download_root,
                local_files_only=local_only,
                cpu_threads=self.config.cpu_threads,
            )
            self._resolved_device = device
            self._resolved_compute = compute_type
        except Exception as exc:
            # If CUDA failed at runtime, retry once cleanly on CPU int8.
            if device == "cuda":
                logger.warning(
                    "CUDA initialization failed (%s). Retrying on CPU int8.", exc
                )
                try:
                    self._model = WhisperModel(
                        self.config.model_size,
                        device="cpu",
                        compute_type="int8",
                        download_root=download_root,
                        local_files_only=local_only,
                        cpu_threads=self.config.cpu_threads,
                    )
                    self._resolved_device = "cpu"
                    self._resolved_compute = "int8"
                    return
                except Exception as cpu_exc:
                    raise ModelLoadError(
                        f"Failed to load Whisper model '{self.config.model_size}' "
                        f"on both CUDA and CPU: {cpu_exc}"
                    ) from cpu_exc

            hint = ""
            if local_only:
                hint = (
                    " Offline mode is enabled; run 'python download_models.py' first "
                    "while connected to download model weights."
                )
            raise ModelLoadError(
                f"Failed to load Whisper model '{self.config.model_size}': {exc}.{hint}"
            ) from exc

    def record_microphone(
        self,
        max_duration: float = 15.0,
        silence_threshold: float = 0.015,
        silence_duration: float = 1.5,
        block_duration: float = 0.1,
    ) -> bytes:
        """Capture mono 16-bit PCM audio from the default microphone.

        Recording starts immediately and stops automatically after `silence_duration`
        seconds of quiet audio (once speech has started), or when `max_duration` elapses.
        """
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise AudioInputError(
                "Microphone capture requires sounddevice and numpy. "
                "Run: pip install sounddevice numpy (and install PortAudio on your OS)."
            ) from exc

        if max_duration <= 0:
            raise ValueError("max_duration must be positive.")

        sample_rate = self.config.sample_rate
        block_frames = max(1, int(sample_rate * block_duration))
        max_blocks = max(1, int(max_duration / block_duration))
        silence_blocks_needed = max(1, int(silence_duration / block_duration))

        chunks: List[bytes] = []
        speech_started = False
        quiet_blocks = 0

        logger.info(
            "Listening on microphone (max %.1fs, silence stop %.1fs)...",
            max_duration,
            silence_duration,
        )

        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=DEFAULT_CHANNELS,
                dtype="int16",
                blocksize=block_frames,
            ) as stream:
                for _ in range(max_blocks):
                    data, overflowed = stream.read(block_frames)
                    if overflowed:
                        logger.debug("Audio input buffer overflowed.")
                    raw = np.ascontiguousarray(data, dtype=np.int16).tobytes()
                    chunks.append(raw)

                    rms = compute_rms_int16(raw)
                    if rms >= silence_threshold:
                        speech_started = True
                        quiet_blocks = 0
                    elif speech_started:
                        quiet_blocks += 1
                        if quiet_blocks >= silence_blocks_needed:
                            logger.info("Silence detected; stopping recording.")
                            break
        except KeyboardInterrupt:
            logger.info("Recording stopped by user.")
        except Exception as exc:
            raise AudioInputError(
                f"Failed to read from microphone: {exc}. "
                "Verify microphone permissions and that a default input device is selected."
            ) from exc

        pcm_bytes = b"".join(chunks)
        if not pcm_bytes:
            raise AudioInputError("No audio data was captured from the microphone.")
        return pcm_bytes

    def transcribe_file(self, audio_path: str | Path) -> TranscriptionResult:
        """Transcribe an audio file on disk (wav, mp3, flac, m4a, ogg)."""
        path = Path(audio_path).expanduser().resolve()
        if not path.exists():
            raise AudioInputError(f"Audio file not found: {path}")
        if not path.is_file():
            raise AudioInputError(f"Audio path is not a file: {path}")
        if path.stat().st_size == 0:
            raise AudioInputError(f"Audio file is empty: {path}")

        self.load_model()

        try:
            raw_segments, info = self._model.transcribe(
                str(path),
                language=self.config.language or None,
                beam_size=self.config.beam_size,
                vad_filter=self.config.vad_filter,
            )
            segments = _collect_segments(raw_segments)
        except Exception as exc:
            raise TranscriptionError(f"Whisper transcription failed for '{path}': {exc}") from exc

        full_text = " ".join(seg.text for seg in segments).strip()
        return TranscriptionResult(
            text=full_text,
            language=getattr(info, "language", self.config.language or "unknown"),
            language_probability=float(getattr(info, "language_probability", 0.0)),
            duration=float(getattr(info, "duration", 0.0)),
            segments=tuple(segments),
        )

    def transcribe_pcm(self, pcm_bytes: bytes) -> TranscriptionResult:
        """Transcribe raw mono 16-bit PCM bytes (e.g. emitted by Silero VAD)."""
        if not pcm_bytes:
            raise AudioInputError("Cannot transcribe empty PCM audio buffer.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            save_pcm_to_wav(pcm_bytes, tmp_path, sample_rate=self.config.sample_rate)
            return self.transcribe_file(tmp_path)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not remove temp audio file: %s", tmp_path)

    def transcribe_microphone(
        self,
        max_duration: float = 15.0,
        silence_threshold: float = 0.015,
        silence_duration: float = 1.5,
        vad_engine: str = "silero",
        speech_threshold: float = 0.5,
        end_threshold: float = 0.35,
        min_speech_duration: float = 0.25,
        pre_roll_duration: float = 0.3,
        use_onnx: bool = True,
    ) -> TranscriptionResult:
        """Listen hands-free with Silero VAD (or energy fallback) and transcribe."""
        if vad_engine == "silero":
            from vad_silero import HandsFreeMicListener, SileroVADConfig, VADError

            vad_config = SileroVADConfig(
                sample_rate=self.config.sample_rate,
                speech_threshold=speech_threshold,
                end_threshold=end_threshold,
                min_speech_duration=min_speech_duration,
                min_silence_duration=silence_duration,
                pre_roll_duration=pre_roll_duration,
                max_speech_duration=max_duration,
                use_onnx=use_onnx,
            )
            try:
                listener = HandsFreeMicListener(config=vad_config, engine="silero")
                pcm_bytes = listener.listen_once()
            except VADError as exc:
                raise AudioInputError(str(exc)) from exc
            return self.transcribe_pcm(pcm_bytes)

        pcm_bytes = self.record_microphone(
            max_duration=max_duration,
            silence_threshold=silence_threshold,
            silence_duration=silence_duration,
        )
        return self.transcribe_pcm(pcm_bytes)

    def transcribe_text_only(self, audio_path: str | Path) -> str:
        """Convenience helper returning only the transcribed string."""
        return self.transcribe_file(audio_path).text


def _collect_segments(raw_segments: Iterable) -> List[TranscriptionSegment]:
    collected: List[TranscriptionSegment] = []
    for seg in raw_segments:
        cleaned = str(seg.text).strip()
        if cleaned:
            collected.append(
                TranscriptionSegment(
                    start=float(seg.start),
                    end=float(seg.end),
                    text=cleaned,
                )
            )
    return collected


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local Speech-to-Text using faster-whisper."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=str, help="Path to an audio file to transcribe.")
    source.add_argument(
        "--mic",
        action="store_true",
        help="Record audio from the default microphone and transcribe it.",
    )
    parser.add_argument(
        "--model",
        default="base",
        choices=VALID_MODELS,
        help="Whisper model size (default: base).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=VALID_DEVICES,
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        choices=VALID_COMPUTE_TYPES,
        help="CTranslate2 quantization mode (default: int8).",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="ISO language code or 'auto' for detection (default: en).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=15.0,
        help="Maximum microphone recording seconds (default: 15.0).",
    )
    parser.add_argument(
        "--silence-duration",
        type=float,
        default=0.8,
        help="Seconds of trailing silence before stopping recording (default: 0.8).",
    )
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=0.015,
        help="Normalized RMS threshold when using --vad-engine energy (default: 0.015).",
    )
    parser.add_argument(
        "--vad-engine",
        default="silero",
        choices=("silero", "energy"),
        help="Voice activity detector for --mic mode (default: silero).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.5,
        help="Silero speech start probability threshold (default: 0.5).",
    )
    parser.add_argument(
        "--vad-end-threshold",
        type=float,
        default=0.35,
        help="Silero hysteresis threshold for trailing silence (default: 0.35).",
    )
    parser.add_argument(
        "--min-speech",
        type=float,
        default=0.25,
        help="Minimum speech seconds to accept an utterance (default: 0.25).",
    )
    parser.add_argument(
        "--pre-roll",
        type=float,
        default=0.3,
        help="Seconds of audio buffered before speech onset (default: 0.3).",
    )
    parser.add_argument(
        "--download-root",
        default=None,
        help="Optional local directory for cached Whisper model weights.",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero VAD filtering inside Whisper decoding.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Fail fast instead of downloading weights from Hugging Face Hub.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    language = None if args.language == "auto" else args.language

    config = STTConfig(
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=language,
        vad_filter=not args.no_vad,
        download_root=args.download_root,
        local_files_only=args.offline,
    )

    try:
        stt = WhisperSTT(config)
        if args.file:
            result = stt.transcribe_file(args.file)
        else:
            result = stt.transcribe_microphone(
                max_duration=args.max_duration,
                silence_threshold=args.silence_threshold,
                silence_duration=args.silence_duration,
                vad_engine=args.vad_engine,
                speech_threshold=args.vad_threshold,
                end_threshold=args.vad_end_threshold,
                min_speech_duration=args.min_speech,
                pre_roll_duration=args.pre_roll,
            )
    except STTError as exc:
        logger.error("%s", exc)
        return 1

    print(result.text)
    if result.duration > 0:
        logger.info(
            "Language: %s (%.2f) | Audio duration: %.2fs | Segments: %d",
            result.language,
            result.language_probability,
            result.duration,
            len(result.segments),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

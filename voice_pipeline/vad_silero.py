"""Hands-free Voice Activity Detection (VAD) powered by Silero VAD.

Monitors microphone audio in 32 ms frames (512 samples at 16 kHz), detects when
a user starts and stops speaking using Silero VAD probabilities with start/end
hysteresis and a pre-roll ring buffer, and emits complete utterance PCM buffers
without manual keypresses or continuous recording.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import math
from typing import Callable, Deque, Iterator, List, Optional, Protocol, Tuple

logger = logging.getLogger(__name__)

SILERO_SAMPLE_RATE = 16000
SILERO_CHUNK_SAMPLES = 512  # 32 ms at 16 kHz (required by Silero VAD v5)
BYTES_PER_SAMPLE = 2  # 16-bit signed mono PCM
VALID_VAD_ENGINES = ("silero", "energy")


class VADError(RuntimeError):
    """Base exception for voice activity detection errors."""


class VADLoadError(VADError):
    """Raised when Silero VAD weights or runtime cannot be initialized."""


@dataclasses.dataclass(frozen=True)
class SileroVADConfig:
    """Tunable parameters for automatic start/stop speech detection."""

    sample_rate: int = SILERO_SAMPLE_RATE
    chunk_samples: int = SILERO_CHUNK_SAMPLES
    speech_threshold: float = 0.5
    end_threshold: float = 0.35
    min_speech_duration: float = 0.25
    min_silence_duration: float = 0.8
    pre_roll_duration: float = 0.3
    max_speech_duration: float = 30.0
    use_onnx: bool = True

    def validate(self) -> None:
        if self.sample_rate not in (8000, 16000):
            raise ValueError("Silero VAD requires sample_rate of 8000 or 16000 Hz.")
        expected_chunk = 256 if self.sample_rate == 8000 else 512
        if self.chunk_samples != expected_chunk:
            raise ValueError(
                f"Silero VAD at {self.sample_rate} Hz expects chunk_samples={expected_chunk}, "
                f"got {self.chunk_samples}."
            )
        if not (0.05 <= self.speech_threshold <= 0.99):
            raise ValueError("speech_threshold must be between 0.05 and 0.99.")
        if not (0.01 <= self.end_threshold <= self.speech_threshold):
            raise ValueError("end_threshold must be positive and <= speech_threshold.")
        if self.min_speech_duration < 0.05:
            raise ValueError("min_speech_duration must be at least 0.05 seconds.")
        if self.min_silence_duration < 0.2:
            raise ValueError("min_silence_duration must be at least 0.2 seconds.")
        if self.pre_roll_duration < 0.0:
            raise ValueError("pre_roll_duration cannot be negative.")
        if self.max_speech_duration <= self.min_speech_duration:
            raise ValueError("max_speech_duration must exceed min_speech_duration.")

    @property
    def frame_duration(self) -> float:
        return float(self.chunk_samples) / float(self.sample_rate)


@dataclasses.dataclass(frozen=True)
class VADEvent:
    """Lifecycle event emitted while tracking an utterance."""

    kind: str  # "speech_start" | "speech_end" | "ignored_short" | "max_duration"
    duration_seconds: float
    probability: float


class SpeechScorer(Protocol):
    """Protocol returning speech probability (0.0..1.0) for one PCM frame."""

    def probability(self, pcm_frame: bytes) -> float:
        ...

    def reset_states(self) -> None:
        ...


def int16_pcm_to_float32_list(pcm_bytes: bytes) -> List[float]:
    """Convert mono 16-bit little-endian PCM bytes to normalized float samples."""
    import array

    usable = len(pcm_bytes) - (len(pcm_bytes) % BYTES_PER_SAMPLE)
    if usable <= 0:
        return []
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    return [s / 32768.0 for s in samples]


class EnergyFallbackScorer:
    """Lightweight RMS-based fallback scorer used only when --vad-engine energy is selected."""

    def __init__(self, rms_scale: float = 0.03) -> None:
        self.rms_scale = max(0.005, rms_scale)

    def probability(self, pcm_frame: bytes) -> float:
        samples = int16_pcm_to_float32_list(pcm_frame)
        if not samples:
            return 0.0
        mean_sq = sum(s * s for s in samples) / len(samples)
        rms = math.sqrt(mean_sq)
        # Map RMS linearly around rms_scale into [0.0, 1.0].
        return min(1.0, max(0.0, rms / self.rms_scale))

    def reset_states(self) -> None:
        return


class SileroVADModel:
    """Wrapper around the local Silero VAD model (`silero-vad` package)."""

    def __init__(self, config: Optional[SileroVADConfig] = None) -> None:
        self.config = config or SileroVADConfig()
        self.config.validate()
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the local Silero VAD model (ONNX preferred for CPU efficiency)."""
        if self._model is not None:
            return

        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise VADLoadError(
                "silero-vad is not installed. Run: pip install silero-vad onnxruntime"
            ) from exc

        logger.info("Loading Silero VAD model (onnx=%s)...", self.config.use_onnx)
        try:
            self._model = load_silero_vad(onnx=self.config.use_onnx)
        except Exception as exc:
            if self.config.use_onnx:
                logger.warning(
                    "Silero ONNX load failed (%s). Falling back to PyTorch backend.", exc
                )
                try:
                    self._model = load_silero_vad(onnx=False)
                    return
                except Exception as pt_exc:
                    raise VADLoadError(
                        f"Failed to load Silero VAD (ONNX and PyTorch): {pt_exc}"
                    ) from pt_exc
            raise VADLoadError(f"Failed to load Silero VAD: {exc}") from exc

    def reset_states(self) -> None:
        """Clear internal recurrent state between completed utterances."""
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def probability(self, pcm_frame: bytes) -> float:
        """Return speech probability in [0.0, 1.0] for one 512-sample frame."""
        if self._model is None:
            self.load()

        try:
            import torch
        except ImportError as exc:
            raise VADLoadError("torch is required to invoke Silero VAD tensors.") from exc

        samples = int16_pcm_to_float32_list(pcm_frame)
        if len(samples) != self.config.chunk_samples:
            # Pad short trailing frame cleanly with zeros.
            samples = (samples + [0.0] * self.config.chunk_samples)[: self.config.chunk_samples]

        tensor = torch.tensor(samples, dtype=torch.float32)
        with torch.no_grad():
            prob = self._model(tensor, self.config.sample_rate)
        return float(prob.item())


class UtteranceSegmenter:
    """Pure state machine turning per-frame VAD probabilities into complete utterances.

    Features:
      - Pre-roll ring buffer preserves the start of the first syllable.
      - Start/end hysteresis prevents cutting off mid-sentence dips.
      - Minimum speech duration rejects short keyboard clicks or coughs.
      - Maximum speech duration prevents runaway buffering in noisy rooms.
    """

    def __init__(self, config: Optional[SileroVADConfig] = None) -> None:
        self.config = config or SileroVADConfig()
        self.config.validate()

        frame_s = self.config.frame_duration
        self._pre_roll_frames = max(0, int(round(self.config.pre_roll_duration / frame_s)))
        self._min_speech_frames = max(1, int(round(self.config.min_speech_duration / frame_s)))
        self._min_silence_frames = max(1, int(round(self.config.min_silence_duration / frame_s)))
        self._max_speech_frames = max(
            self._min_speech_frames + 1,
            int(round(self.config.max_speech_duration / frame_s)),
        )

        self._pre_roll: Deque[bytes] = collections.deque(maxlen=max(1, self._pre_roll_frames))
        self._active_frames: List[bytes] = []
        self._state: str = "idle"  # "idle" | "speaking" | "trailing_silence"
        self._speech_frames_seen: int = 0
        self._silence_frames_seen: int = 0

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_speaking(self) -> bool:
        return self._state != "idle"

    def reset(self) -> None:
        self._pre_roll.clear()
        self._active_frames.clear()
        self._state = "idle"
        self._speech_frames_seen = 0
        self._silence_frames_seen = 0

    def process_frame(
        self, pcm_frame: bytes, speech_prob: float
    ) -> Tuple[Optional[bytes], Optional[VADEvent]]:
        """Consume one PCM frame and its speech probability.

        Returns (completed_utterance_pcm_or_None, optional_lifecycle_event).
        """
        frame_s = self.config.frame_duration

        if self._state == "idle":
            if speech_prob >= self.config.speech_threshold:
                # Start speaking: prepend pre-roll ring buffer so onset is never clipped.
                if self._pre_roll_frames > 0:
                    self._active_frames = list(self._pre_roll)
                else:
                    self._active_frames = []
                self._pre_roll.clear()
                self._active_frames.append(pcm_frame)
                self._state = "speaking"
                self._speech_frames_seen = 1
                self._silence_frames_seen = 0
                return None, VADEvent("speech_start", frame_s, speech_prob)

            if self._pre_roll_frames > 0:
                self._pre_roll.append(pcm_frame)
            return None, None

        # Active utterance (either "speaking" or "trailing_silence")
        self._active_frames.append(pcm_frame)
        total_duration = len(self._active_frames) * frame_s

        if speech_prob >= self.config.end_threshold:
            self._state = "speaking"
            self._speech_frames_seen += 1
            self._silence_frames_seen = 0
        else:
            self._state = "trailing_silence"
            self._silence_frames_seen += 1

        if len(self._active_frames) >= self._max_speech_frames:
            utterance = b"".join(self._active_frames)
            self.reset()
            return utterance, VADEvent("max_duration", total_duration, speech_prob)

        if self._silence_frames_seen >= self._min_silence_frames:
            if self._speech_frames_seen < self._min_speech_frames:
                self.reset()
                return None, VADEvent("ignored_short", total_duration, speech_prob)
            utterance = b"".join(self._active_frames)
            self.reset()
            return utterance, VADEvent("speech_end", total_duration, speech_prob)

        return None, None

    def flush(self) -> Optional[bytes]:
        """Emit any in-progress valid utterance on shutdown."""
        if self._state != "idle" and self._speech_frames_seen >= self._min_speech_frames:
            utterance = b"".join(self._active_frames)
            self.reset()
            return utterance
        self.reset()
        return None


class HandsFreeMicListener:
    """Continuously listens to the microphone and yields complete spoken utterances."""

    def __init__(
        self,
        config: Optional[SileroVADConfig] = None,
        engine: str = "silero",
        scorer: Optional[SpeechScorer] = None,
        on_event: Optional[Callable[[VADEvent], None]] = None,
    ) -> None:
        if engine not in VALID_VAD_ENGINES:
            raise ValueError(
                f"Unsupported VAD engine '{engine}'. Choose one of: {', '.join(VALID_VAD_ENGINES)}"
            )
        self.config = config or SileroVADConfig()
        self.config.validate()
        self.engine = engine
        self.on_event = on_event
        if scorer is not None:
            self._scorer: SpeechScorer = scorer
        elif engine == "silero":
            self._scorer = SileroVADModel(self.config)
        else:
            self._scorer = EnergyFallbackScorer()
        self.segmenter = UtteranceSegmenter(self.config)

    def warm_up(self) -> None:
        """Load VAD weights ahead of opening the microphone stream."""
        if isinstance(self._scorer, SileroVADModel):
            self._scorer.load()

    def listen_once(self) -> bytes:
        """Wait quietly until the user starts and finishes speaking, then return PCM bytes."""
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise VADError(
                "Microphone listening requires sounddevice and numpy. "
                "Run: pip install sounddevice numpy (and install PortAudio on your OS)."
            ) from exc

        self.warm_up()
        self._scorer.reset_states()
        self.segmenter.reset()

        logger.info(
            "Listening hands-free (%s VAD, start=%.2f, end=%.2f, silence=%.2fs)...",
            self.engine,
            self.config.speech_threshold,
            self.config.end_threshold,
            self.config.min_silence_duration,
        )

        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.config.chunk_samples,
            ) as stream:
                while True:
                    data, overflowed = stream.read(self.config.chunk_samples)
                    if overflowed:
                        logger.debug("VAD microphone buffer overflowed.")
                    pcm_frame = np.ascontiguousarray(data, dtype=np.int16).tobytes()
                    prob = self._scorer.probability(pcm_frame)
                    utterance, event = self.segmenter.process_frame(pcm_frame, prob)
                    if event is not None and self.on_event is not None:
                        self.on_event(event)
                    if utterance is not None:
                        return utterance
        except KeyboardInterrupt:
            pending = self.segmenter.flush()
            if pending is not None:
                return pending
            raise
        except VADError:
            raise
        except Exception as exc:
            raise VADError(
                f"Failed to listen on microphone: {exc}. "
                "Check microphone permissions and default input device."
            ) from exc

    def listen_forever(self) -> Iterator[bytes]:
        """Yield spoken utterances continuously until KeyboardInterrupt."""
        while True:
            yield self.listen_once()

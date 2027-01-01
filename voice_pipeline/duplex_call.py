"""Full-Duplex Real-Time Voice Call Wrapper (100% Local).

Runs microphone capture continuously on one thread while streaming 24 kHz
Kokoro-82M TTS playback in 50 ms interruptible slices on another:
  - Silero VAD continuously monitors every 32 ms microphone frame.
  - While the user speaks, faster-whisper transcribes incrementally in small chunks.
  - Finalized text streams into a swappable local LLM interface (`StreamingLocalLLMClient`).
  - Kokoro-82M synthesizes sentence-by-sentence into the interruptible playback queue.
  - If Silero VAD detects sustained user speech while the assistant is talking,
    `InterruptController` triggers barge-in immediately — stopping audio output,
    canceling LLM generation, and seamlessly capturing the new user turn.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import enum
import logging
import queue
import re
import sys
import threading
import time
from typing import Callable, Deque, Iterator, List, Optional, Protocol, Tuple

from stt_whisper import (
    STTConfig,
    STTError,
    VALID_COMPUTE_TYPES,
    VALID_DEVICES,
    VALID_MODELS,
    WhisperSTT,
)
from tts_kokoro import KOKORO_SAMPLE_RATE, KokoroTTS, TTSConfig, TTSError, VOICE_CATALOG
from vad_silero import (
    EnergyFallbackScorer,
    SILERO_CHUNK_SAMPLES,
    SILERO_SAMPLE_RATE,
    SileroVADConfig,
    SileroVADModel,
    SpeechScorer,
    UtteranceSegmenter,
    VALID_VAD_ENGINES,
    VADError,
)

logger = logging.getLogger(__name__)


class DuplexState(enum.Enum):
    """Real-time lifecycle states for a full-duplex voice call."""

    IDLE = "idle"
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


@dataclasses.dataclass(frozen=True)
class DuplexConfig:
    """Configuration for continuous full-duplex audio, chunking, and barge-in."""

    sample_rate: int = SILERO_SAMPLE_RATE
    chunk_samples: int = SILERO_CHUNK_SAMPLES
    speech_threshold: float = 0.5
    end_threshold: float = 0.35
    min_speech_duration: float = 0.25
    min_silence_duration: float = 0.75
    pre_roll_duration: float = 0.3
    max_speech_duration: float = 30.0
    partial_chunk_seconds: float = 0.8
    barge_in_enabled: bool = True
    barge_in_threshold: float = 0.62
    barge_in_min_frames: int = 4  # ~128 ms sustained speech at 32 ms/frame
    playback_chunk_samples: int = 1200  # 50 ms at 24 kHz for snappy barge-in stop
    use_onnx: bool = True

    def validate(self) -> None:
        SileroVADConfig(
            sample_rate=self.sample_rate,
            chunk_samples=self.chunk_samples,
            speech_threshold=self.speech_threshold,
            end_threshold=self.end_threshold,
            min_speech_duration=self.min_speech_duration,
            min_silence_duration=self.min_silence_duration,
            pre_roll_duration=self.pre_roll_duration,
            max_speech_duration=self.max_speech_duration,
            use_onnx=self.use_onnx,
        ).validate()
        if not (0.2 <= self.partial_chunk_seconds <= 5.0):
            raise ValueError("partial_chunk_seconds must be between 0.2 and 5.0.")
        if not (0.15 <= self.barge_in_threshold <= 0.99):
            raise ValueError("barge_in_threshold must be between 0.15 and 0.99.")
        if self.barge_in_min_frames < 1:
            raise ValueError("barge_in_min_frames must be at least 1.")
        if self.playback_chunk_samples < 240:
            raise ValueError("playback_chunk_samples must be at least 240 samples.")

    def to_vad_config(self) -> SileroVADConfig:
        return SileroVADConfig(
            sample_rate=self.sample_rate,
            chunk_samples=self.chunk_samples,
            speech_threshold=self.speech_threshold,
            end_threshold=self.end_threshold,
            min_speech_duration=self.min_speech_duration,
            min_silence_duration=self.min_silence_duration,
            pre_roll_duration=self.pre_roll_duration,
            max_speech_duration=self.max_speech_duration,
            use_onnx=self.use_onnx,
        )


@dataclasses.dataclass(frozen=True)
class DuplexEvent:
    """Structured event emitted during a live full-duplex call."""

    kind: str  # "state" | "partial_transcript" | "final_transcript" | "llm_chunk" | "interrupt" | "error"
    state: DuplexState
    text: str = ""
    probability: float = 0.0
    latency_ms: float = 0.0


class InterruptController:
    """Detects sustained user speech while the assistant is speaking (barge-in).

    Single transient spikes or brief speaker echo frames reset the streak so
    interrupts only fire when the user intentionally starts talking.
    """

    def __init__(
        self,
        enabled: bool = True,
        threshold: float = 0.62,
        min_frames: int = 4,
    ) -> None:
        self.enabled = enabled
        self.threshold = threshold
        self.min_frames = max(1, min_frames)
        self._streak = 0
        self.interrupt_event = threading.Event()
        self.interrupt_count = 0

    @property
    def streak(self) -> int:
        return self._streak

    def reset_turn(self) -> None:
        """Clear cancellation flag before starting a fresh assistant reply."""
        self._streak = 0
        self.interrupt_event.clear()

    def observe(self, speech_prob: float, assistant_active: bool) -> bool:
        """Observe one Silero VAD probability frame.

        Returns True on the exact frame where a barge-in interrupt triggers.
        """
        if not self.enabled or not assistant_active or self.interrupt_event.is_set():
            if not assistant_active:
                self._streak = 0
            return False

        if speech_prob >= self.threshold:
            self._streak += 1
            if self._streak >= self.min_frames:
                self.interrupt_event.set()
                self.interrupt_count += 1
                self._streak = 0
                return True
            return False

        self._streak = 0
        return False


class StreamingLocalLLMClient(Protocol):
    """Protocol for any swappable streaming local LLM (Ollama, llama.cpp, etc.)."""

    def stream_generate(
        self,
        user_text: str,
        history: List[Tuple[str, str]],
        cancel_event: threading.Event,
    ) -> Iterator[str]:
        ...


class MockStreamingLLM:
    """Deterministic local streaming LLM yielding sentence chunks for low-latency TTS."""

    def __init__(self, persona: str = "concise", chunk_delay: float = 0.06) -> None:
        self.persona = persona
        self.chunk_delay = chunk_delay

    def stream_generate(
        self,
        user_text: str,
        history: List[Tuple[str, str]],
        cancel_event: threading.Event,
    ) -> Iterator[str]:
        cleaned = user_text.strip()
        normalized = cleaned.lower()
        turn_number = len(history) + 1

        if not normalized:
            sentences = ["I didn't catch that.", "Go ahead whenever you're ready."]
        elif self.persona == "echo":
            sentences = [
                f"Turn {turn_number}.",
                f"You said: {cleaned}.",
                "Feel free to interrupt me at any point.",
            ]
        elif "interrupt" in normalized or "barge" in normalized or "duplex" in normalized:
            sentences = [
                "Full-duplex mode keeps your microphone active while I talk.",
                "If you start speaking over me, Silero VAD triggers barge-in within about 128 milliseconds.",
                "Audio playback clears immediately so we never talk over each other.",
            ]
        elif "sample rate" in normalized or "khz" in normalized:
            sentences = [
                "Silero VAD and faster-whisper process microphone audio at 16 kilohertz mono.",
                "Kokoro-82M streams output audio at 24 kilohertz in 50 millisecond slices.",
            ]
        else:
            sentences = [
                f"I heard you say: {cleaned}.",
                "That reply is streaming locally from the mock LLM interface.",
                "You can swap this for Ollama or llama.cpp without touching the duplex audio loop.",
            ]

        if self.persona == "technical":
            sentences.append(f"Duplex turn {turn_number} completed locally.")

        for sentence in sentences:
            if cancel_event.is_set():
                return
            yield sentence
            if self.chunk_delay > 0 and cancel_event.wait(self.chunk_delay):
                return


class StreamingPlaybackWorker:
    """Streams float32 waveform slices to the speaker with instant interrupt/drain."""

    def __init__(
        self,
        sample_rate: int = KOKORO_SAMPLE_RATE,
        slice_samples: int = 1200,
        play_audio: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.slice_samples = slice_samples
        self.play_audio = play_audio
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._active_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_playing(self) -> bool:
        return self._active_event.is_set()

    @property
    def pending_slices(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="duplex-tts-player", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.interrupt()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def enqueue_waveform(self, samples, cancel_event: threading.Event) -> int:
        """Split a 1D waveform into 50 ms slices and enqueue them unless canceled."""
        try:
            length = len(samples)
        except TypeError:
            return 0
        count = 0
        for offset in range(0, length, self.slice_samples):
            if cancel_event.is_set() or self._stop_event.is_set():
                break
            chunk = samples[offset : offset + self.slice_samples]
            self._queue.put((chunk, cancel_event))
            count += 1
        return count

    def interrupt(self) -> int:
        """Drain all queued slices immediately and halt active speaker playback."""
        drained = 0
        while True:
            try:
                self._queue.get_nowait()
                drained += 1
            except queue.Empty:
                break
        self._active_event.clear()
        if self.play_audio:
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:
                logger.debug("sounddevice.stop() skipped during interrupt.", exc_info=True)
        return drained

    def wait_until_idle(self, cancel_event: threading.Event, poll_s: float = 0.02) -> None:
        """Block until queued audio finishes playing or cancel_event is raised."""
        while not self._stop_event.is_set() and not cancel_event.is_set():
            if self._queue.empty() and not self._active_event.is_set():
                return
            time.sleep(poll_s)

    def _run(self) -> None:
        sd_module = None
        if self.play_audio:
            try:
                import sounddevice as sd

                sd_module = sd
            except ImportError:
                logger.warning("sounddevice not installed; running playback worker headless.")

        while not self._stop_event.is_set():
            try:
                chunk, cancel_event = self._queue.get(timeout=0.05)
            except queue.Empty:
                self._active_event.clear()
                continue

            if cancel_event.is_set():
                self._active_event.clear()
                continue

            self._active_event.set()
            if sd_module is not None:
                try:
                    sd_module.play(chunk, samplerate=self.sample_rate, blocking=True)
                except Exception as exc:
                    logger.debug("Audio slice playback skipped: %s", exc)
            else:
                # Headless pacing based on slice duration
                slice_s = len(chunk) / float(self.sample_rate)
                cancel_event.wait(min(slice_s, 0.05))
            if self._queue.empty():
                self._active_event.clear()


def _split_for_streaming_tts(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]


class FullDuplexCallSession:
    """Manages a continuous local full-duplex voice call with barge-in interrupts."""

    def __init__(
        self,
        stt: WhisperSTT,
        tts: KokoroTTS,
        llm: Optional[StreamingLocalLLMClient] = None,
        config: Optional[DuplexConfig] = None,
        vad_engine: str = "silero",
        scorer: Optional[SpeechScorer] = None,
        play_audio: bool = True,
        on_event: Optional[Callable[[DuplexEvent], None]] = None,
    ) -> None:
        if vad_engine not in VALID_VAD_ENGINES:
            raise ValueError(f"Unsupported VAD engine '{vad_engine}'.")
        self.config = config or DuplexConfig()
        self.config.validate()
        self.stt = stt
        self.tts = tts
        self.llm: StreamingLocalLLMClient = llm or MockStreamingLLM()
        self.vad_engine = vad_engine
        self.on_event = on_event

        if scorer is not None:
            self._scorer: SpeechScorer = scorer
        elif vad_engine == "silero":
            self._scorer = SileroVADModel(self.config.to_vad_config())
        else:
            self._scorer = EnergyFallbackScorer()

        self.segmenter = UtteranceSegmenter(self.config.to_vad_config())
        self.interrupts = InterruptController(
            enabled=self.config.barge_in_enabled,
            threshold=self.config.barge_in_threshold,
            min_frames=self.config.barge_in_min_frames,
        )
        self.player = StreamingPlaybackWorker(
            sample_rate=KOKORO_SAMPLE_RATE,
            slice_samples=self.config.playback_chunk_samples,
            play_audio=play_audio,
        )

        self.state = DuplexState.IDLE
        self.history: List[Tuple[str, str]] = []
        self._stop_event = threading.Event()
        self._utterance_queue: queue.Queue = queue.Queue()
        self._partial_buffer: Deque[bytes] = collections.deque()
        self._last_partial_time = 0.0
        self._assistant_lock = threading.Lock()
        self._assistant_active = False

    def _emit(
        self,
        kind: str,
        state: Optional[DuplexState] = None,
        text: str = "",
        probability: float = 0.0,
        latency_ms: float = 0.0,
    ) -> None:
        if state is not None:
            self.state = state
        if self.on_event is not None:
            self.on_event(
                DuplexEvent(
                    kind=kind,
                    state=self.state,
                    text=text,
                    probability=probability,
                    latency_ms=latency_ms,
                )
            )

    def warm_up(self) -> None:
        if isinstance(self._scorer, SileroVADModel):
            self._scorer.load()
        self.stt.load_model()
        self.tts.load_model()

    def _transcribe_partial(self, pcm_bytes: bytes) -> None:
        try:
            result = self.stt.transcribe_pcm(pcm_bytes)
            if result.text.strip():
                self._emit("partial_transcript", text=result.text.strip())
        except Exception:
            logger.debug("Partial chunk transcription skipped.", exc_info=True)

    def _assistant_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                pcm_bytes = self._utterance_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            self.interrupts.reset_turn()
            t0 = time.perf_counter()
            self._emit("state", DuplexState.THINKING)

            try:
                stt_result = self.stt.transcribe_pcm(pcm_bytes)
            except STTError as exc:
                self._emit("error", DuplexState.LISTENING, text=str(exc))
                continue

            transcript = stt_result.text.strip()
            if not transcript:
                self._emit("state", DuplexState.LISTENING)
                continue

            self._emit(
                "final_transcript",
                DuplexState.THINKING,
                text=transcript,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

            collected_reply: List[str] = []
            with self._assistant_lock:
                self._assistant_active = True

            try:
                for chunk_text in self.llm.stream_generate(
                    transcript, self.history, self.interrupts.interrupt_event
                ):
                    if self.interrupts.interrupt_event.is_set() or self._stop_event.is_set():
                        break
                    for sentence in _split_for_streaming_tts(chunk_text):
                        if self.interrupts.interrupt_event.is_set() or self._stop_event.is_set():
                            break
                        collected_reply.append(sentence)
                        self._emit("llm_chunk", DuplexState.SPEAKING, text=sentence)
                        try:
                            tts_res = self.tts.synthesize(sentence)
                            self.player.enqueue_waveform(
                                tts_res.audio, self.interrupts.interrupt_event
                            )
                        except TTSError as exc:
                            self._emit("error", text=str(exc))
                            break

                self.player.wait_until_idle(self.interrupts.interrupt_event)
            finally:
                with self._assistant_lock:
                    self._assistant_active = False

            full_reply = " ".join(collected_reply).strip()
            if full_reply:
                self.history.append((transcript, full_reply))

            if self.interrupts.interrupt_event.is_set():
                self._emit("state", DuplexState.USER_SPEAKING)
            else:
                self._emit("state", DuplexState.LISTENING)

    def handle_audio_frame(self, pcm_frame: bytes, speech_prob: float) -> None:
        """Process a single continuous 32 ms microphone frame (thread-safe & testable)."""
        with self._assistant_lock:
            assistant_active = self._assistant_active or self.player.is_playing

        if self.interrupts.observe(speech_prob, assistant_active):
            drained = self.player.interrupt()
            self._emit(
                "interrupt",
                DuplexState.INTERRUPTED,
                text=f"Barge-in detected — stopped playback ({drained} slices cleared).",
                probability=speech_prob,
            )

        utterance, event = self.segmenter.process_frame(pcm_frame, speech_prob)

        if event is not None and event.kind == "speech_start":
            self._partial_buffer.clear()
            self._last_partial_time = time.monotonic()
            self._emit("state", DuplexState.USER_SPEAKING, probability=speech_prob)

        if self.segmenter.is_speaking:
            self._partial_buffer.append(pcm_frame)
            now = time.monotonic()
            if now - self._last_partial_time >= self.config.partial_chunk_seconds:
                self._last_partial_time = now
                snapshot = b"".join(self._partial_buffer)
                threading.Thread(
                    target=self._transcribe_partial,
                    args=(snapshot,),
                    daemon=True,
                ).start()

        if utterance is not None:
            self._partial_buffer.clear()
            self._utterance_queue.put(utterance)

    def run(self) -> None:
        """Start the full-duplex microphone stream and responder thread until Ctrl+C."""
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise VADError(
                "Full-duplex mode requires sounddevice and numpy. Run: pip install sounddevice numpy"
            ) from exc

        self.warm_up()
        self._stop_event.clear()
        self.player.start()
        responder = threading.Thread(
            target=self._assistant_worker, name="duplex-responder", daemon=True
        )
        responder.start()
        self._emit("state", DuplexState.LISTENING)

        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.config.chunk_samples,
            ) as stream:
                while not self._stop_event.is_set():
                    data, _overflowed = stream.read(self.config.chunk_samples)
                    pcm_frame = np.ascontiguousarray(data, dtype=np.int16).tobytes()
                    prob = self._scorer.probability(pcm_frame)
                    self.handle_audio_frame(pcm_frame, prob)
        except KeyboardInterrupt:
            pass
        finally:
            self._stop_event.set()
            self.interrupts.interrupt_event.set()
            self.player.stop()
            responder.join(timeout=1.5)
            self._emit("state", DuplexState.IDLE)


def _cli_event_printer(event: DuplexEvent) -> None:
    if event.kind == "state":
        if event.state == DuplexState.LISTENING:
            print("[Call] Listening (full-duplex active)...", flush=True)
        elif event.state == DuplexState.USER_SPEAKING:
            print("\n[You] Speaking...", flush=True)
    elif event.kind == "partial_transcript":
        print(f"  (partial) {event.text}", flush=True)
    elif event.kind == "final_transcript":
        print(f"You: {event.text} ({event.latency_ms:.0f} ms STT)", flush=True)
    elif event.kind == "llm_chunk":
        print(f"Assistant: {event.text}", flush=True)
    elif event.kind == "interrupt":
        print(f"[Interrupt] {event.text}", flush=True)
    elif event.kind == "error":
        print(f"[Error] {event.text}", file=sys.stderr, flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time full-duplex local voice call (Silero VAD + faster-whisper + Kokoro-82M)."
    )
    parser.add_argument("--stt-model", default="base", choices=VALID_MODELS)
    parser.add_argument("--device", default="auto", choices=VALID_DEVICES)
    parser.add_argument("--compute-type", default="int8", choices=VALID_COMPUTE_TYPES)
    parser.add_argument("--language", default="en")
    parser.add_argument("--voice", default="af_heart", help=f"Kokoro voice ID ({', '.join(sorted(VOICE_CATALOG))}).")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--persona", default="concise", choices=("concise", "technical", "echo"))
    parser.add_argument("--vad-engine", default="silero", choices=VALID_VAD_ENGINES)
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--vad-end-threshold", type=float, default=0.35)
    parser.add_argument("--silence-duration", type=float, default=0.75)
    parser.add_argument("--partial-chunk", type=float, default=0.8)
    parser.add_argument("--barge-in-threshold", type=float, default=0.62)
    parser.add_argument("--barge-in-frames", type=int, default=4)
    parser.add_argument("--no-barge-in", action="store_true")
    parser.add_argument("--no-play", action="store_true")
    parser.add_argument("--offline", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    language = None if args.language == "auto" else args.language

    duplex_cfg = DuplexConfig(
        speech_threshold=args.vad_threshold,
        end_threshold=args.vad_end_threshold,
        min_silence_duration=args.silence_duration,
        partial_chunk_seconds=args.partial_chunk,
        barge_in_enabled=not args.no_barge_in,
        barge_in_threshold=args.barge_in_threshold,
        barge_in_min_frames=args.barge_in_frames,
    )
    stt_cfg = STTConfig(
        model_size=args.stt_model,
        device=args.device,
        compute_type=args.compute_type,
        language=language,
        local_files_only=args.offline,
    )
    tts_cfg = TTSConfig(
        voice=args.voice,
        speed=args.speed,
        local_files_only=args.offline,
    )

    try:
        session = FullDuplexCallSession(
            stt=WhisperSTT(stt_cfg),
            tts=KokoroTTS(tts_cfg),
            llm=MockStreamingLLM(persona=args.persona),
            config=duplex_cfg,
            vad_engine=args.vad_engine,
            play_audio=not args.no_play,
            on_event=_cli_event_printer,
        )
        print("\nFull-duplex local voice call started. Speak anytime — interrupt freely. Ctrl+C to end.")
        session.run()
    except (VADError, STTError, TTSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

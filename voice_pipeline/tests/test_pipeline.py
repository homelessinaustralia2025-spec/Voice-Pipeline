"""Unit tests for the local voice pipeline (no GPU or ML weights required)."""

from __future__ import annotations

import array
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from stt_whisper import (  # noqa: E402
    AudioInputError,
    STTConfig,
    TranscriptionResult,
    WhisperSTT,
    compute_rms_int16,
    save_pcm_to_wav,
)
from tts_kokoro import (  # noqa: E402
    KokoroTTS,
    SynthesisResult,
    TTSConfig,
    VoiceValidationError,
    chunk_text,
    infer_lang_code,
)
from vad_silero import (  # noqa: E402
    EnergyFallbackScorer,
    SILERO_CHUNK_SAMPLES,
    SileroVADConfig,
    UtteranceSegmenter,
)
from voice_bridge import MockLocalLLM, VoiceBridge  # noqa: E402


def _make_frame(value: int) -> bytes:
    return array.array("h", [value] * SILERO_CHUNK_SAMPLES).tobytes()


class TestSileroVAD(unittest.TestCase):
    def test_valid_and_invalid_configs(self) -> None:
        SileroVADConfig().validate()
        with self.assertRaises(ValueError):
            SileroVADConfig(speech_threshold=0.3, end_threshold=0.5).validate()
        with self.assertRaises(ValueError):
            SileroVADConfig(sample_rate=44100).validate()

    def test_preroll_and_hysteresis_capture_complete_utterance(self) -> None:
        cfg = SileroVADConfig(
            speech_threshold=0.5,
            end_threshold=0.35,
            min_speech_duration=0.064,  # 2 frames
            min_silence_duration=0.224,  # 7 frames
            pre_roll_duration=0.096,  # 3 frames
            max_speech_duration=5.0,
        )
        seg = UtteranceSegmenter(cfg)
        frame_bytes = _make_frame(1000)

        # Feed 4 quiet frames (3 kept in pre-roll ring buffer)
        for _ in range(4):
            utt, evt = seg.process_frame(_make_frame(10), 0.1)
            self.assertIsNone(utt)
            self.assertIsNone(evt)

        # Trigger speech onset
        utt, evt = seg.process_frame(frame_bytes, 0.85)
        self.assertIsNone(utt)
        self.assertIsNotNone(evt)
        self.assertEqual(evt.kind, "speech_start")

        # Keep speaking, including a hysteresis dip at 0.42 (>= end_threshold 0.35)
        for prob in (0.9, 0.42, 0.78):
            utt, evt = seg.process_frame(frame_bytes, prob)
            self.assertIsNone(utt)
            self.assertIsNone(evt)
            self.assertEqual(seg.state, "speaking")

        # Feed 6 trailing silence frames (not finished yet)
        for _ in range(6):
            utt, evt = seg.process_frame(_make_frame(0), 0.1)
            self.assertIsNone(utt)
            self.assertEqual(seg.state, "trailing_silence")

        # 7th silence frame completes utterance: 3 pre-roll + 4 speech + 7 silence = 14 frames
        utt, evt = seg.process_frame(_make_frame(0), 0.1)
        self.assertIsNotNone(utt)
        self.assertIsNotNone(evt)
        self.assertEqual(evt.kind, "speech_end")
        self.assertEqual(len(utt), 14 * len(frame_bytes))
        self.assertEqual(seg.state, "idle")

    def test_ignores_short_noise_burst(self) -> None:
        cfg = SileroVADConfig(
            speech_threshold=0.5,
            end_threshold=0.35,
            min_speech_duration=0.16,  # 5 frames
            min_silence_duration=0.224,  # 7 frames
            pre_roll_duration=0.064,
        )
        seg = UtteranceSegmenter(cfg)
        # Only 2 speech frames (too short)
        seg.process_frame(_make_frame(2000), 0.8)
        seg.process_frame(_make_frame(2000), 0.7)

        event_seen = None
        for _ in range(7):
            utt, evt = seg.process_frame(_make_frame(0), 0.05)
            self.assertIsNone(utt)
            if evt is not None:
                event_seen = evt
        self.assertIsNotNone(event_seen)
        self.assertEqual(event_seen.kind, "ignored_short")
        self.assertEqual(seg.state, "idle")

    def test_max_duration_emits_utterance(self) -> None:
        cfg = SileroVADConfig(
            min_speech_duration=0.064,
            min_silence_duration=0.224,
            pre_roll_duration=0.0,
            max_speech_duration=0.224,  # 7 frames
        )
        seg = UtteranceSegmenter(cfg)
        emitted = None
        event = None
        for _ in range(7):
            emitted, event = seg.process_frame(_make_frame(1500), 0.9)
        self.assertIsNotNone(emitted)
        self.assertIsNotNone(event)
        self.assertEqual(event.kind, "max_duration")

    def test_energy_fallback_scorer(self) -> None:
        scorer = EnergyFallbackScorer()
        self.assertEqual(scorer.probability(_make_frame(0)), 0.0)
        self.assertGreater(scorer.probability(_make_frame(8000)), 0.8)


class TestSTTWrapper(unittest.TestCase):
    def test_valid_config(self) -> None:
        STTConfig(model_size="tiny", device="cpu", compute_type="int8").validate()

    def test_invalid_model_raises(self) -> None:
        with self.assertRaises(ValueError):
            STTConfig(model_size="huge-v9").validate()

    def test_rms_silence_vs_signal(self) -> None:
        silent = array.array("h", [0] * 160).tobytes()
        loud = array.array("h", [16384] * 160).tobytes()
        self.assertEqual(compute_rms_int16(b""), 0.0)
        self.assertEqual(compute_rms_int16(silent), 0.0)
        self.assertAlmostEqual(compute_rms_int16(loud), 0.5, places=2)

    def test_save_pcm_to_wav_creates_valid_file(self) -> None:
        pcm = array.array("h", [100, -100] * 400).tobytes()
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = save_pcm_to_wav(pcm, Path(tmpdir) / "test.wav", sample_rate=16000)
            self.assertTrue(wav_path.exists())
            self.assertGreater(wav_path.stat().st_size, len(pcm))

    def test_missing_file_raises_audio_input_error(self) -> None:
        stt = WhisperSTT(STTConfig(model_size="tiny", device="cpu"))
        with self.assertRaises(AudioInputError):
            stt.transcribe_file("/nonexistent/audio_sample.wav")


class TestTTSWrapper(unittest.TestCase):
    def test_infer_lang_code(self) -> None:
        self.assertEqual(infer_lang_code("af_heart"), "a")
        self.assertEqual(infer_lang_code("bm_george"), "b")
        with self.assertRaises(VoiceValidationError):
            infer_lang_code("xx_invalid")

    def test_invalid_speed_raises(self) -> None:
        with self.assertRaises(VoiceValidationError):
            TTSConfig(voice="af_heart", speed=3.5).validate()

    def test_chunk_text_respects_max_chars(self) -> None:
        text = (
            "First short sentence. Second sentence is slightly longer to test grouping. "
            "Third sentence finishes this paragraph cleanly."
        )
        chunks = chunk_text(text, max_chars=60)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 60)

    def test_chunk_text_handles_empty(self) -> None:
        self.assertEqual(chunk_text("   "), [])

    def test_empty_synthesis_raises(self) -> None:
        tts = KokoroTTS(TTSConfig(voice="af_heart"))
        with self.assertRaises(Exception):
            tts.synthesize("   ")


class TestVoiceBridge(unittest.TestCase):
    def test_mock_llm_personas(self) -> None:
        echo = MockLocalLLM(persona="echo")
        self.assertIn("Hello world", echo.generate("Hello world", []))

        concise = MockLocalLLM(persona="concise")
        self.assertIn("24 kilohertz", concise.generate("What is the sample rate?", []))
        self.assertIn("Silero VAD", concise.generate("How does hands-free VAD work?", []))
        self.assertIn("didn't catch", concise.generate("  ", []))

    def test_bridge_run_turn_with_vad_orchestrates_pipeline(self) -> None:
        fake_vad = MagicMock()
        fake_vad.listen_once.return_value = _make_frame(500)

        fake_stt = MagicMock()
        fake_stt.transcribe_pcm.return_value = TranscriptionResult(
            text="Hands free check",
            language="en",
            language_probability=0.99,
            duration=1.1,
        )

        fake_tts = MagicMock()
        fake_tts.speak.return_value = SynthesisResult(
            text="ok",
            voice="af_heart",
            sample_rate=24000,
            duration=2.1,
            chunks=1,
            audio=[0.0],
        )

        bridge = VoiceBridge(
            stt=fake_stt,
            tts=fake_tts,
            llm=MockLocalLLM(persona="echo"),
            vad_listener=fake_vad,
            play_audio=False,
        )
        turn = bridge.run_turn_with_vad()

        self.assertEqual(turn.transcript, "Hands free check")
        self.assertEqual(turn.response, "Turn 1. You said: Hands free check")
        fake_vad.listen_once.assert_called_once()
        fake_stt.transcribe_pcm.assert_called_once()
        fake_tts.speak.assert_called_once()

    def test_bridge_run_turn_orchestrates_file_pipeline(self) -> None:
        fake_stt = MagicMock()
        fake_stt.transcribe_file.return_value = TranscriptionResult(
            text="Hello pipeline",
            language="en",
            language_probability=0.99,
            duration=1.2,
        )

        fake_tts = MagicMock()
        fake_tts.speak.return_value = SynthesisResult(
            text="ok",
            voice="af_heart",
            sample_rate=24000,
            duration=2.4,
            chunks=1,
            audio=[0.0],
        )

        bridge = VoiceBridge(
            stt=fake_stt,
            tts=fake_tts,
            llm=MockLocalLLM(persona="echo"),
            play_audio=False,
        )
        turn = bridge.run_turn(audio_file="dummy.wav")

        self.assertEqual(turn.transcript, "Hello pipeline")
        self.assertEqual(turn.response, "Turn 1. You said: Hello pipeline")
        self.assertAlmostEqual(turn.audio_duration, 2.4)
        self.assertEqual(len(bridge.history), 1)
        fake_stt.transcribe_file.assert_called_once_with("dummy.wav")
        fake_tts.speak.assert_called_once()


class TestDuplexCall(unittest.TestCase):
    def test_duplex_config_validation(self) -> None:
        from duplex_call import DuplexConfig

        DuplexConfig().validate()
        with self.assertRaises(ValueError):
            DuplexConfig(partial_chunk_seconds=0.05).validate()
        with self.assertRaises(ValueError):
            DuplexConfig(barge_in_min_frames=0).validate()

    def test_interrupt_controller_ignores_single_spike_and_triggers_sustained(self) -> None:
        from duplex_call import InterruptController

        ctrl = InterruptController(enabled=True, threshold=0.62, min_frames=3)
        # Single bleed spike does not interrupt
        self.assertFalse(ctrl.observe(0.9, assistant_active=True))
        self.assertFalse(ctrl.observe(0.1, assistant_active=True))
        self.assertEqual(ctrl.streak, 0)
        self.assertFalse(ctrl.interrupt_event.is_set())

        # Three sustained frames trigger barge-in immediately
        self.assertFalse(ctrl.observe(0.7, assistant_active=True))
        self.assertFalse(ctrl.observe(0.8, assistant_active=True))
        self.assertTrue(ctrl.observe(0.75, assistant_active=True))
        self.assertTrue(ctrl.interrupt_event.is_set())
        self.assertEqual(ctrl.interrupt_count, 1)

        ctrl.reset_turn()
        self.assertFalse(ctrl.interrupt_event.is_set())

    def test_streaming_mock_llm_stops_on_cancel(self) -> None:
        import threading
        from duplex_call import MockStreamingLLM

        cancel = threading.Event()
        llm = MockStreamingLLM(persona="concise", chunk_delay=0.0)
        chunks = []
        for chunk in llm.stream_generate("Tell me about duplex interrupt", [], cancel):
            chunks.append(chunk)
            cancel.set()
        self.assertEqual(len(chunks), 1)

    def test_playback_worker_enqueues_and_drains_on_interrupt(self) -> None:
        import threading
        from duplex_call import StreamingPlaybackWorker

        cancel = threading.Event()
        worker = StreamingPlaybackWorker(sample_rate=24000, slice_samples=1200, play_audio=False)
        added = worker.enqueue_waveform([0.0] * 4800, cancel)
        self.assertEqual(added, 4)
        self.assertEqual(worker.pending_slices, 4)
        drained = worker.interrupt()
        self.assertEqual(drained, 4)
        self.assertEqual(worker.pending_slices, 0)


class TestBrowserTool(unittest.TestCase):
    def test_validate_url_blocks_unsafe_and_private_hosts(self) -> None:
        from browser_tool import InvalidURLError, validate_url

        self.assertEqual(validate_url("docs.python.org/3/"), "https://docs.python.org/3/")
        with self.assertRaises(InvalidURLError):
            validate_url("javascript:alert(1)")
        with self.assertRaises(InvalidURLError):
            validate_url("file:///etc/passwd")
        with self.assertRaises(InvalidURLError):
            validate_url("http://127.0.0.1:8080/admin")
        with self.assertRaises(InvalidURLError):
            validate_url("http://localhost:3000")
        self.assertEqual(
            validate_url("http://127.0.0.1:3000", allow_local_hosts=True),
            "http://127.0.0.1:3000",
        )

    def test_html_to_markdown_strips_boilerplate_and_saves_tokens(self) -> None:
        from browser_tool import html_to_markdown

        raw = """
        <html>
          <head><title>Local Voice Docs</title><style>body{color:red;}</style></head>
          <body>
            <nav><a href="/home">Home</a><a href="/pricing">Pricing</a></nav>
            <div class="cookie-banner">Accept all cookies right now!</div>
            <main>
              <h1>Silero VAD Guide</h1>
              <p>Process <strong>32 ms</strong> frames at <a href="/rates">16 kHz</a>.</p>
              <pre><code>vad = SileroVADModel()</code></pre>
            </main>
            <script>console.log("tracking beacon payload");</script>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """
        title, md, stats = html_to_markdown(raw, base_url="https://example.com/docs")
        self.assertEqual(title, "Local Voice Docs")
        self.assertIn("# Silero VAD Guide", md)
        self.assertIn("**32 ms**", md)
        self.assertIn("[16 kHz](https://example.com/rates)", md)
        self.assertIn("vad = SileroVADModel()", md)
        self.assertNotIn("tracking beacon", md)
        self.assertNotIn("Accept all cookies", md)
        self.assertNotIn("Copyright 2026", md)
        self.assertGreater(stats.stripped_blocks, 0)
        self.assertGreater(stats.reduction_pct, 30.0)
        self.assertLess(stats.clean_tokens_est, stats.raw_tokens_est)

    def test_html_to_markdown_respects_context_budget(self) -> None:
        from browser_tool import html_to_markdown

        raw = "<main><h1>Long Doc</h1>" + ("<p>Sentence padding for token budget.</p>\n" * 60) + "</main>"
        _, md, stats = html_to_markdown(raw, max_chars=250)
        self.assertTrue(stats.truncated)
        self.assertIn("[truncated for context budget]", md)
        self.assertLessEqual(stats.clean_chars, 320)

    def test_extract_dom_tree_and_eyes_on_intent(self) -> None:
        from browser_tool import detect_navigation_intent, extract_dom_tree

        tree = extract_dom_tree(
            '<html><body><main id="content"><h1 class="title">Hello</h1><a href="/next">Next</a></main></body></html>'
        )
        self.assertEqual(tree.tag, "document")
        self.assertTrue(any(n.tag == "html" for n in tree.children))

        url_dec = detect_navigation_intent("Please check https://docs.python.org/3/library/asyncio.html")
        self.assertTrue(url_dec.should_navigate)
        self.assertEqual(url_dec.target_url, "https://docs.python.org/3/library/asyncio.html")

        dom_dec = detect_navigation_intent("Open docs.python.org right now")
        self.assertTrue(dom_dec.should_navigate)
        self.assertEqual(dom_dec.target_url, "https://docs.python.org")

        search_dec = detect_navigation_intent("Look up Silero VAD ONNX benchmarks")
        self.assertTrue(search_dec.should_navigate)
        self.assertIn("duckduckgo.com", search_dec.target_url or "")

        noop_dec = detect_navigation_intent("Thanks, that makes sense!")
        self.assertFalse(noop_dec.should_navigate)


if __name__ == "__main__":
    unittest.main()

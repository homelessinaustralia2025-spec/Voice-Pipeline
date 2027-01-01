# Local Voice Pipeline (Silero VAD + faster-whisper + Kokoro-82M)

A complete, 100% local hands-free voice-to-voice pipeline written in Python with zero cloud API dependencies.

- **Part 0 (`vad_silero.py`)**: Automatic speech start/stop detection via [Silero VAD](https://github.com/snakers4/silero-vad) (32 ms frames, start/end hysteresis, pre-roll ring buffer, short-noise rejection, zero manual keypresses).
- **Part 1 (`stt_whisper.py`)**: Speech-to-Text via [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) supporting in-memory PCM utterances, audio files, and microphone recording.
- **Part 2 (`tts_kokoro.py`)**: Text-to-Speech via [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (`kokoro`) with voice selection, chunking, WAV export, and local playback.
- **Part 3 (`voice_bridge.py`)**: Hands-free Voice-to-Voice Bridge combining Silero VAD, STT, a swappable local LLM interface (mocked for now), and echo-gated TTS playback.

## Project Structure

```text
voice_pipeline/
├── duplex_call.py        # Full-duplex real-time call mode with barge-in interrupts
├── browser_tool.py       # Headless playwright-stealth browser + Markdown optimizer
├── vad_silero.py         # Hands-free Silero VAD listener + hysteresis segmenter
├── stt_whisper.py        # Part 1: faster-whisper STT wrapper + CLI
├── tts_kokoro.py         # Part 2: Kokoro-82M TTS wrapper + CLI
├── voice_bridge.py       # Part 3: Hands-free voice-to-voice loop
├── download_models.py    # Pre-downloads model weights for air-gapped use
├── requirements.txt      # Python dependencies
├── tests/
│   └── test_pipeline.py  # Unit tests (no GPU or ML weights required)
└── README.md
```

## 1. System Dependencies

Install `portaudio` (microphone/speaker I/O), `ffmpeg` (audio decoding), and `espeak-ng` (phonemizer used by Kokoro):

### macOS (Homebrew)
```bash
brew install portaudio ffmpeg espeak-ng
```

### Linux (Ubuntu / Debian)
```bash
sudo apt update
sudo apt install -y portaudio19-dev ffmpeg espeak-ng libsndfile1
```

### Windows
```powershell
winget install Gyan.FFmpeg
winget install eSpeak-NG.eSpeak-NG
# sounddevice bundles PortAudio wheels on Windows.
```

## 2. Python Virtual Environment

Python 3.10–3.12 is recommended.

```bash
cd voice_pipeline
python3 -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Download Models for Offline Use

Run once while connected to download `faster-whisper`, `Kokoro-82M`, and verify the bundled `silero-vad` ONNX model locally:

```bash
python download_models.py --stt-model base --voice af_heart
```

Use `--stt-model tiny` for faster CPU transcription or smaller disk footprint (~75 MB vs ~145 MB for `base`).

After caching, run completely air-gapped by setting `HF_HUB_OFFLINE=1` and passing `--offline`.

## 4. Usage

### Real-Time Full-Duplex Voice Call (`duplex_call.py`)
```bash
# Continuous full-duplex loop with chunked Whisper STT, streaming Kokoro TTS, and barge-in interrupts
HF_HUB_OFFLINE=1 python duplex_call.py --stt-model base --voice af_heart --barge-in-threshold 0.62 --partial-chunk 0.8 --offline
```

### Local Headless Browser Tool (`browser_tool.py`)
```bash
# One-time Chromium download for local Playwright rendering
playwright install chromium

# Render a page, save cleaned Markdown for the LLM, and capture a local PNG screenshot
python browser_tool.py --url https://docs.python.org/3/ --max-chars 6000 --markdown-out page.md --screenshot shot.png

# Test "eyes on" auto-navigation from conversation context
python browser_tool.py --eyes-on --utterance "Open docs.python.org and check asyncio"
```

### Hands-Free Voice-to-Voice Bridge (`voice_bridge.py`)
```bash
# Default hands-free Silero VAD loop (no keypresses required)
HF_HUB_OFFLINE=1 python voice_bridge.py --mode vad --vad-engine silero --stt-model base --voice af_heart --offline

# Tune speech onset, hysteresis end, pre-roll, and trailing silence
python voice_bridge.py --vad-threshold 0.5 --vad-end-threshold 0.35 --pre-roll 0.3 --min-speech 0.25 --silence-duration 0.8

# Optional manual Enter-to-talk fallback
python voice_bridge.py --mode push --stt-model base --voice af_heart

# Single-turn smoke test from a WAV file
python voice_bridge.py --input-file question.wav --save-dir ./outputs --no-play
```

### Part 1: Speech-to-Text (`stt_whisper.py`)
```bash
# Transcribe an existing audio file
python stt_whisper.py --file sample.wav --model base --compute-type int8

# Hands-free microphone capture via Silero VAD
python stt_whisper.py --mic --vad-engine silero --model tiny --silence-duration 0.8
```

### Part 2: Text-to-Speech (`tts_kokoro.py`)
```bash
# List available Kokoro voices
python tts_kokoro.py --list-voices

# Synthesize and play aloud
python tts_kokoro.py --text "Hello from a fully local voice pipeline." --voice af_heart --speed 1.0

# Save to WAV without playing (headless machines)
python tts_kokoro.py --text "Saved offline." --voice bm_george --save-wav out.wav --no-play
```

## 5. How Hands-Free Silero VAD Works

1. `HandsFreeMicListener` reads mono 16 kHz audio in 512-sample (32 ms) frames.
2. `SileroVADModel` scores each frame's speech probability in `[0.0, 1.0]` using ONNX Runtime by default (with automatic PyTorch fallback).
3. `UtteranceSegmenter` applies **start/end hysteresis** (`speech_threshold=0.5`, `end_threshold=0.35`), prepends a **0.3s pre-roll buffer** so the first syllable is never clipped, ignores pops shorter than `min_speech_duration=0.25s`, and closes the utterance after `min_silence_duration=0.8s` of quiet.
4. `VoiceBridge` closes the mic stream before playing Kokoro's reply so speaker echo never triggers the next turn, then automatically resumes listening.

## 6. Swapping the Mock LLM for Ollama or llama.cpp

`VoiceBridge` accepts any object implementing `LocalLLMClient`:

```python
class LocalLLMClient(Protocol):
    def generate(self, user_text: str, history: list[tuple[str, str]]) -> str: ...
```

Pass your own local Ollama (`http://localhost:11434/api/chat`) or `llama-cpp-python` wrapper into `VoiceBridge(stt=..., tts=..., llm=your_client, vad_listener=...)`.

## 7. Available Kokoro Voices

| Voice ID | Accent | Gender | Style |
| --- | --- | --- | --- |
| `af_heart` | American English | Female | Warm, natural |
| `af_bella` | American English | Female | Expressive, bright |
| `af_nicole` | American English | Female | Soft, calm |
| `af_sarah` | American English | Female | Clear, balanced |
| `af_sky` | American English | Female | Crisp, modern |
| `am_adam` | American English | Male | Steady, grounded |
| `am_michael` | American English | Male | Warm, conversational |
| `bf_emma` | British English | Female | Clear, poised |
| `bf_isabella` | British English | Female | Gentle, articulate |
| `bm_george` | British English | Male | Measured, neutral |
| `bm_lewis` | British English | Male | Warm, narrative |

## 8. Troubleshooting

- **`silero-vad is not installed`**: Run `pip install silero-vad onnxruntime`, or pass `--vad-engine energy` as a lightweight RMS fallback.
- **VAD triggers on background chatter or keyboard clicks**: Raise `--vad-threshold` to `0.65` and increase `--min-speech` to `0.35`.
- **VAD cuts off mid-sentence during brief pauses**: Lower `--vad-end-threshold` to `0.25` and raise `--silence-duration` to `1.2`.
- **`OSError: PortAudio library not found`**: Install `portaudio` (`brew install portaudio` or `apt install portaudio19-dev`) and reinstall `sounddevice`.
- **`espeak-ng` error from Kokoro**: Confirm `espeak-ng --version` works in your shell. On Windows, restart your terminal after installing `eSpeak-NG`.
- **CUDA/cuDNN initialization error**: Pass `--device cpu --compute-type int8`. The wrapper also retries on CPU `int8` automatically when CUDA init fails.
- **No audio output on a headless server**: Pass `--no-play --save-dir ./outputs` (or `--save-wav out.wav`).

## 9. Running Unit Tests

Unit tests cover Silero VAD hysteresis, pre-roll buffering, short-noise rejection, STT/TTS configs, RMS math, WAV serialization, chunking, mock LLM behavior, and end-to-end `VoiceBridge` orchestration without downloading model weights:

```bash
python3 -m unittest discover -s tests -v
```

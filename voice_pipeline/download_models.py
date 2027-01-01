"""Pre-download local model weights for fully offline voice pipeline execution.

Run this script once while connected to the internet. Afterwards you can run
the voice pipeline air-gapped with `HF_HUB_OFFLINE=1` or `--offline`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from stt_whisper import STTConfig, VALID_MODELS, WhisperSTT
from tts_kokoro import KokoroTTS, TTSConfig, VOICE_CATALOG
from vad_silero import SileroVADConfig, SileroVADModel

logger = logging.getLogger(__name__)


def download_all(
    stt_model: str,
    voice: str,
    whisper_dir: Optional[str] = None,
) -> None:
    logger.info("Step 1/3: Downloading faster-whisper '%s' weights...", stt_model)
    stt = WhisperSTT(
        STTConfig(
            model_size=stt_model,
            device="cpu",
            compute_type="int8",
            download_root=whisper_dir,
            local_files_only=False,
        )
    )
    stt.load_model()
    logger.info("Whisper model '%s' is cached locally.", stt_model)

    logger.info("Step 2/3: Downloading Kokoro-82M weights and voice '%s'...", voice)
    tts = KokoroTTS(TTSConfig(voice=voice, local_files_only=False))
    tts.load_model()
    # Warm the requested voice tensor so it is stored locally.
    tts.synthesize("Local voice models are ready.", voice=voice, speed=1.0)
    logger.info("Kokoro-82M and voice '%s' are cached locally.", voice)

    logger.info("Step 3/3: Verifying bundled Silero VAD ONNX weights...")
    vad = SileroVADModel(SileroVADConfig(use_onnx=True))
    vad.load()
    logger.info("Silero VAD is ready for offline hands-free listening.")


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Download faster-whisper and Kokoro-82M weights for offline use."
    )
    parser.add_argument(
        "--stt-model",
        default="base",
        choices=VALID_MODELS,
        help="Whisper model size to download (default: base).",
    )
    parser.add_argument(
        "--voice",
        default="af_heart",
        choices=sorted(VOICE_CATALOG),
        help="Kokoro voice tensor to pre-cache (default: af_heart).",
    )
    parser.add_argument(
        "--whisper-dir",
        default=None,
        help="Optional directory to store faster-whisper files.",
    )
    args = parser.parse_args(argv)

    if args.whisper_dir:
        Path(args.whisper_dir).mkdir(parents=True, exist_ok=True)

    try:
        download_all(args.stt_model, args.voice, args.whisper_dir)
    except Exception as exc:
        logger.error("Model download failed: %s", exc)
        return 1

    print("\nAll requested models are cached locally.")
    print("Run offline anytime with: HF_HUB_OFFLINE=1 python voice_bridge.py --offline")
    return 0


if __name__ == "__main__":
    sys.exit(main())

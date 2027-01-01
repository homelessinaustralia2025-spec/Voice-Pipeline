import browserToolRaw from '../../voice_pipeline/browser_tool.py?raw';
import downloadModelsRaw from '../../voice_pipeline/download_models.py?raw';
import duplexCallRaw from '../../voice_pipeline/duplex_call.py?raw';
import readmeRaw from '../../voice_pipeline/README.md?raw';
import requirementsRaw from '../../voice_pipeline/requirements.txt?raw';
import sttWhisperRaw from '../../voice_pipeline/stt_whisper.py?raw';
import testPipelineRaw from '../../voice_pipeline/tests/test_pipeline.py?raw';
import ttsKokoroRaw from '../../voice_pipeline/tts_kokoro.py?raw';
import vadSileroRaw from '../../voice_pipeline/vad_silero.py?raw';
import voiceBridgeRaw from '../../voice_pipeline/voice_bridge.py?raw';
import { applyConfigToSource, type PipelineConfig } from './pipelineConfig';

export interface ProjectFile {
  path: string;
  label: string;
  role: string;
  part: string;
  language: 'python' | 'markdown' | 'text';
  rawContent: string;
  configurable: boolean;
}

export const PROJECT_FILES: ProjectFile[] = [
  {
    path: 'duplex_call.py',
    label: 'duplex_call.py',
    role: 'Full-duplex voice call wrapper with chunked Whisper STT, streaming Kokoro TTS, and barge-in interrupts.',
    part: 'Duplex Call',
    language: 'python',
    rawContent: duplexCallRaw,
    configurable: true,
  },
  {
    path: 'browser_tool.py',
    label: 'browser_tool.py',
    role: 'Headless playwright-stealth wrapper with Markdown context-window optimizer, DOM tree parser, screenshots, and Eyes-On mode.',
    part: 'Browser Tool',
    language: 'python',
    rawContent: browserToolRaw,
    configurable: true,
  },
  {
    path: 'voice_bridge.py',
    label: 'voice_bridge.py',
    role: 'Hands-free voice loop tying Silero VAD, Whisper STT, mocked local LLM, and echo-gated TTS.',
    part: 'Part 3 · Bridge',
    language: 'python',
    rawContent: voiceBridgeRaw,
    configurable: true,
  },
  {
    path: 'vad_silero.py',
    label: 'vad_silero.py',
    role: 'Silero VAD 32 ms frame monitor with start/end hysteresis, pre-roll buffer, and noise rejection.',
    part: 'Part 0 · VAD',
    language: 'python',
    rawContent: vadSileroRaw,
    configurable: true,
  },
  {
    path: 'stt_whisper.py',
    label: 'stt_whisper.py',
    role: 'faster-whisper wrapper supporting in-memory PCM buffers, audio files, and VAD mic capture.',
    part: 'Part 1 · STT',
    language: 'python',
    rawContent: sttWhisperRaw,
    configurable: true,
  },
  {
    path: 'tts_kokoro.py',
    label: 'tts_kokoro.py',
    role: 'Kokoro-82M wrapper with voice validation, text chunking, WAV export, and speaker playback.',
    part: 'Part 2 · TTS',
    language: 'python',
    rawContent: ttsKokoroRaw,
    configurable: true,
  },
  {
    path: 'download_models.py',
    label: 'download_models.py',
    role: 'One-time model downloader verifying Whisper, Kokoro-82M, and Silero VAD ONNX offline.',
    part: 'Setup',
    language: 'python',
    rawContent: downloadModelsRaw,
    configurable: true,
  },
  {
    path: 'requirements.txt',
    label: 'requirements.txt',
    role: 'Pinned minimum Python package versions including silero-vad and onnxruntime.',
    part: 'Dependencies',
    language: 'text',
    rawContent: requirementsRaw,
    configurable: false,
  },
  {
    path: 'tests/test_pipeline.py',
    label: 'tests/test_pipeline.py',
    role: 'Unit test suite covering Silero VAD hysteresis, pre-roll, STT/TTS configs, and bridge turns.',
    part: 'Tests',
    language: 'python',
    rawContent: testPipelineRaw,
    configurable: false,
  },
  {
    path: 'README.md',
    label: 'README.md',
    role: 'Complete OS-aware installation, Silero VAD tuning, offline caching, and troubleshooting guide.',
    part: 'Docs',
    language: 'markdown',
    rawContent: readmeRaw,
    configurable: false,
  },
];

export function getResolvedProjectFiles(config: PipelineConfig): Array<ProjectFile & { content: string }> {
  return PROJECT_FILES.map((file) => ({
    ...file,
    content: file.configurable
      ? applyConfigToSource(file.path, file.rawContent, config)
      : file.rawContent,
  }));
}

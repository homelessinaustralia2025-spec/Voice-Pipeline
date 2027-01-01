/**
 * Pure configuration, command generation, code patching, Silero VAD trace
 * simulation, and dry-run logic for the local voice pipeline. Zero DOM or
 * Vite imports so it can be tested directly via `npx tsx --test`.
 */

export type WhisperModel =
  | 'tiny'
  | 'tiny.en'
  | 'base'
  | 'base.en'
  | 'small'
  | 'small.en'
  | 'medium';

export type ComputeDevice = 'auto' | 'cpu' | 'cuda';
export type ComputeType = 'int8' | 'float16' | 'float32';
export type MockPersona = 'concise' | 'technical' | 'echo';
export type SetupOS = 'macos' | 'linux' | 'windows';
export type TriggerMode = 'vad' | 'push';
export type VadEngine = 'silero' | 'energy';

export interface PipelineConfig {
  triggerMode: TriggerMode;
  vadEngine: VadEngine;
  vadThreshold: number;
  vadEndThreshold: number;
  minSpeechDuration: number;
  preRollDuration: number;
  bargeInEnabled: boolean;
  bargeInThreshold: number;
  bargeInMinFrames: number;
  partialChunkSeconds: number;
  sttModel: WhisperModel;
  device: ComputeDevice;
  computeType: ComputeType;
  language: string;
  vadFilter: boolean;
  silenceDuration: number;
  maxDuration: number;
  voice: string;
  speed: number;
  persona: MockPersona;
  offlineOnly: boolean;
  eyesOn: boolean;
  browserMaxChars: number;
  browserStripBoilerplate: boolean;
}

export interface VoiceSpec {
  id: string;
  lang: 'a' | 'b';
  accent: string;
  gender: 'Female' | 'Male';
  style: string;
}

export interface WhisperModelSpec {
  id: WhisperModel;
  approxSizeMb: number;
  params: string;
  note: string;
}

export const WHISPER_MODELS: WhisperModelSpec[] = [
  { id: 'tiny', approxSizeMb: 75, params: '39M', note: 'Fastest CPU latency, multilingual' },
  { id: 'tiny.en', approxSizeMb: 75, params: '39M', note: 'Fastest CPU latency, English only' },
  { id: 'base', approxSizeMb: 145, params: '74M', note: 'Balanced speed and accuracy' },
  { id: 'base.en', approxSizeMb: 145, params: '74M', note: 'Slightly sharper English accuracy' },
  { id: 'small', approxSizeMb: 465, params: '244M', note: 'Strong accuracy on noisy audio' },
  { id: 'small.en', approxSizeMb: 465, params: '244M', note: 'Higher English accuracy' },
  { id: 'medium', approxSizeMb: 1500, params: '769M', note: 'Best local accuracy, GPU advised' },
];

export const KOKORO_VOICES: VoiceSpec[] = [
  { id: 'af_heart', lang: 'a', accent: 'American English', gender: 'Female', style: 'Warm, natural' },
  { id: 'af_bella', lang: 'a', accent: 'American English', gender: 'Female', style: 'Expressive, bright' },
  { id: 'af_nicole', lang: 'a', accent: 'American English', gender: 'Female', style: 'Soft, calm' },
  { id: 'af_sarah', lang: 'a', accent: 'American English', gender: 'Female', style: 'Clear, balanced' },
  { id: 'af_sky', lang: 'a', accent: 'American English', gender: 'Female', style: 'Crisp, modern' },
  { id: 'am_adam', lang: 'a', accent: 'American English', gender: 'Male', style: 'Steady, grounded' },
  { id: 'am_michael', lang: 'a', accent: 'American English', gender: 'Male', style: 'Warm, conversational' },
  { id: 'bf_emma', lang: 'b', accent: 'British English', gender: 'Female', style: 'Clear, poised' },
  { id: 'bf_isabella', lang: 'b', accent: 'British English', gender: 'Female', style: 'Gentle, articulate' },
  { id: 'bm_george', lang: 'b', accent: 'British English', gender: 'Male', style: 'Measured, neutral' },
  { id: 'bm_lewis', lang: 'b', accent: 'British English', gender: 'Male', style: 'Warm, narrative' },
];

export const DEFAULT_CONFIG: PipelineConfig = {
  triggerMode: 'vad',
  vadEngine: 'silero',
  vadThreshold: 0.5,
  vadEndThreshold: 0.35,
  minSpeechDuration: 0.25,
  preRollDuration: 0.3,
  bargeInEnabled: true,
  bargeInThreshold: 0.62,
  bargeInMinFrames: 4,
  partialChunkSeconds: 0.8,
  sttModel: 'base',
  device: 'auto',
  computeType: 'int8',
  language: 'en',
  vadFilter: true,
  silenceDuration: 0.8,
  maxDuration: 30,
  voice: 'af_heart',
  speed: 1.0,
  persona: 'concise',
  offlineOnly: true,
  eyesOn: true,
  browserMaxChars: 6000,
  browserStripBoilerplate: true,
};

export function clampSpeed(value: number): number {
  if (!Number.isFinite(value)) return 1.0;
  return Math.round(Math.min(2.0, Math.max(0.5, value)) * 100) / 100;
}

export function clampSilenceDuration(value: number): number {
  if (!Number.isFinite(value)) return 0.8;
  return Math.round(Math.min(4.0, Math.max(0.3, value)) * 10) / 10;
}

export function clampVadThreshold(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Math.round(Math.min(0.95, Math.max(0.15, value)) * 100) / 100;
}

export function clampVadEndThreshold(value: number, startThreshold: number): number {
  const safeStart = clampVadThreshold(startThreshold);
  if (!Number.isFinite(value)) return Math.min(0.35, safeStart);
  return Math.round(Math.min(safeStart, Math.max(0.05, value)) * 100) / 100;
}

export function clampPreRollDuration(value: number): number {
  if (!Number.isFinite(value)) return 0.3;
  return Math.round(Math.min(1.0, Math.max(0.0, value)) * 10) / 10;
}

export function clampMinSpeechDuration(value: number): number {
  if (!Number.isFinite(value)) return 0.25;
  return Math.round(Math.min(1.0, Math.max(0.1, value)) * 100) / 100;
}

export function clampPartialChunkSeconds(value: number): number {
  if (!Number.isFinite(value)) return 0.8;
  return Math.round(Math.min(2.5, Math.max(0.3, value)) * 10) / 10;
}

export function clampBrowserMaxChars(value: number): number {
  if (!Number.isFinite(value)) return 6000;
  return Math.round(Math.min(16000, Math.max(600, value)) / 100) * 100;
}

export function isDefaultConfig(config: PipelineConfig): boolean {
  return (
    config.triggerMode === DEFAULT_CONFIG.triggerMode &&
    config.vadEngine === DEFAULT_CONFIG.vadEngine &&
    config.vadThreshold === DEFAULT_CONFIG.vadThreshold &&
    config.vadEndThreshold === DEFAULT_CONFIG.vadEndThreshold &&
    config.minSpeechDuration === DEFAULT_CONFIG.minSpeechDuration &&
    config.preRollDuration === DEFAULT_CONFIG.preRollDuration &&
    config.bargeInEnabled === DEFAULT_CONFIG.bargeInEnabled &&
    config.bargeInThreshold === DEFAULT_CONFIG.bargeInThreshold &&
    config.bargeInMinFrames === DEFAULT_CONFIG.bargeInMinFrames &&
    config.partialChunkSeconds === DEFAULT_CONFIG.partialChunkSeconds &&
    config.sttModel === DEFAULT_CONFIG.sttModel &&
    config.device === DEFAULT_CONFIG.device &&
    config.computeType === DEFAULT_CONFIG.computeType &&
    config.language === DEFAULT_CONFIG.language &&
    config.vadFilter === DEFAULT_CONFIG.vadFilter &&
    config.silenceDuration === DEFAULT_CONFIG.silenceDuration &&
    config.maxDuration === DEFAULT_CONFIG.maxDuration &&
    config.voice === DEFAULT_CONFIG.voice &&
    config.speed === DEFAULT_CONFIG.speed &&
    config.persona === DEFAULT_CONFIG.persona &&
    config.offlineOnly === DEFAULT_CONFIG.offlineOnly &&
    config.eyesOn === DEFAULT_CONFIG.eyesOn &&
    config.browserMaxChars === DEFAULT_CONFIG.browserMaxChars &&
    config.browserStripBoilerplate === DEFAULT_CONFIG.browserStripBoilerplate
  );
}

export function buildDownloadCommand(config: PipelineConfig): string {
  return `python download_models.py --stt-model ${config.sttModel} --voice ${config.voice}`;
}

export function buildBrowserCommand(
  config: PipelineConfig,
  targetUrl = 'https://docs.python.org/3/',
): string {
  const parts = ['python browser_tool.py', `--url "${targetUrl}"`];
  if (config.browserMaxChars !== 6000) {
    parts.push(`--max-chars ${config.browserMaxChars}`);
  }
  if (!config.browserStripBoilerplate) {
    parts.push('--keep-boilerplate');
  }
  if (config.eyesOn) {
    parts.push('--eyes-on');
  }
  parts.push('--markdown-out page.md', '--screenshot shot.png');
  return parts.join(' ');
}

export function buildDuplexCommand(config: PipelineConfig): string {
  const parts: string[] = [];
  if (config.offlineOnly) parts.push('HF_HUB_OFFLINE=1');
  parts.push('python duplex_call.py');
  parts.push(`--stt-model ${config.sttModel}`);
  parts.push(`--voice ${config.voice}`);
  if (config.speed !== 1.0) parts.push(`--speed ${config.speed.toFixed(1)}`);
  if (config.device !== 'auto') parts.push(`--device ${config.device}`);
  if (config.computeType !== 'int8') parts.push(`--compute-type ${config.computeType}`);
  if (config.vadThreshold !== 0.5) parts.push(`--vad-threshold ${config.vadThreshold.toFixed(2)}`);
  if (config.vadEndThreshold !== 0.35) parts.push(`--vad-end-threshold ${config.vadEndThreshold.toFixed(2)}`);
  if (config.partialChunkSeconds !== 0.8) parts.push(`--partial-chunk ${config.partialChunkSeconds.toFixed(1)}`);
  if (!config.bargeInEnabled) {
    parts.push('--no-barge-in');
  } else if (config.bargeInThreshold !== 0.62) {
    parts.push(`--barge-in-threshold ${config.bargeInThreshold.toFixed(2)}`);
  }
  if (config.offlineOnly) parts.push('--offline');
  return parts.join(' ');
}

export function buildBridgeCommand(config: PipelineConfig): string {
  const parts: string[] = [];
  if (config.offlineOnly) {
    parts.push('HF_HUB_OFFLINE=1');
  }
  parts.push('python voice_bridge.py');
  if (config.triggerMode !== 'vad') {
    parts.push(`--mode ${config.triggerMode}`);
  }
  if (config.triggerMode === 'vad' && config.vadEngine !== 'silero') {
    parts.push(`--vad-engine ${config.vadEngine}`);
  }
  if (config.triggerMode === 'vad' && config.vadThreshold !== 0.5) {
    parts.push(`--vad-threshold ${config.vadThreshold.toFixed(2)}`);
  }
  if (config.triggerMode === 'vad' && config.vadEndThreshold !== 0.35) {
    parts.push(`--vad-end-threshold ${config.vadEndThreshold.toFixed(2)}`);
  }
  if (config.triggerMode === 'vad' && config.preRollDuration !== 0.3) {
    parts.push(`--pre-roll ${config.preRollDuration.toFixed(1)}`);
  }
  if (config.triggerMode === 'vad' && config.minSpeechDuration !== 0.25) {
    parts.push(`--min-speech ${config.minSpeechDuration.toFixed(2)}`);
  }
  parts.push(`--stt-model ${config.sttModel}`);
  if (config.device !== 'auto') {
    parts.push(`--device ${config.device}`);
  }
  if (config.computeType !== 'int8') {
    parts.push(`--compute-type ${config.computeType}`);
  }
  if (config.language !== 'en') {
    parts.push(`--language ${config.language}`);
  }
  parts.push(`--voice ${config.voice}`);
  if (config.speed !== 1.0) {
    parts.push(`--speed ${config.speed.toFixed(1)}`);
  }
  if (config.persona !== 'concise') {
    parts.push(`--persona ${config.persona}`);
  }
  if (config.silenceDuration !== 0.8) {
    parts.push(`--silence-duration ${config.silenceDuration.toFixed(1)}`);
  }
  if (config.offlineOnly) {
    parts.push('--offline');
  }
  return parts.join(' ');
}

export function buildSttCommand(config: PipelineConfig): string {
  const parts = [
    'python stt_whisper.py --mic',
    `--vad-engine ${config.vadEngine}`,
    `--model ${config.sttModel}`,
    `--device ${config.device}`,
    `--compute-type ${config.computeType}`,
    `--language ${config.language}`,
    `--silence-duration ${config.silenceDuration.toFixed(1)}`,
  ];
  if (config.vadThreshold !== 0.5) parts.push(`--vad-threshold ${config.vadThreshold.toFixed(2)}`);
  if (config.vadEndThreshold !== 0.35) parts.push(`--vad-end-threshold ${config.vadEndThreshold.toFixed(2)}`);
  if (!config.vadFilter) parts.push('--no-vad');
  if (config.offlineOnly) parts.push('--offline');
  return parts.join(' ');
}

export function buildTtsCommand(
  config: PipelineConfig,
  sampleText = 'Hello from your local voice pipeline.',
): string {
  const escaped = sampleText.replace(/"/g, '\\"');
  const parts = [
    `python tts_kokoro.py --text "${escaped}"`,
    `--voice ${config.voice}`,
    `--speed ${config.speed.toFixed(1)}`,
  ];
  if (config.offlineOnly) parts.push('--offline');
  return parts.join(' ');
}

/**
 * Applies selected UI configuration defaults to the raw Python source strings
 * so downloaded bundles and in-app previews match the user's configuration.
 */
export function applyConfigToSource(
  filename: string,
  rawContent: string,
  config: PipelineConfig,
): string {
  if (filename === 'browser_tool.py') {
    return rawContent
      .replace(/(max_markdown_chars: int = )[0-9]+/, `$1${config.browserMaxChars}`)
      .replace(
        /(strip_boilerplate: bool = )(?:True|False)/,
        `$1${config.browserStripBoilerplate ? 'True' : 'False'}`,
      )
      .replace(/(eyes_on: bool = )(?:True|False)/, `$1${config.eyesOn ? 'True' : 'False'}`)
      .replace(/(parser\.add_argument\(\s*"--max-chars",\s*type=int,\s*default=)[0-9]+/, `$1${config.browserMaxChars}`);
  }

  if (filename === 'duplex_call.py') {
    return rawContent
      .replace(/(parser\.add_argument\("--stt-model",\s*default=")(?:[^"]+)(")/, `$1${config.sttModel}$2`)
      .replace(/(parser\.add_argument\("--device",\s*default=")(?:[^"]+)(")/, `$1${config.device}$2`)
      .replace(/(parser\.add_argument\("--compute-type",\s*default=")(?:[^"]+)(")/, `$1${config.computeType}$2`)
      .replace(/(parser\.add_argument\("--language",\s*default=")(?:[^"]+)(")/, `$1${config.language}$2`)
      .replace(/(parser\.add_argument\("--voice",\s*default=")(?:[^"]+)(")/, `$1${config.voice}$2`)
      .replace(/(parser\.add_argument\("--speed",\s*type=float,\s*default=)[0-9.]+/, `$1${config.speed.toFixed(1)}`)
      .replace(/(parser\.add_argument\("--persona",\s*default=")(?:[^"]+)(")/, `$1${config.persona}$2`)
      .replace(/(parser\.add_argument\("--vad-engine",\s*default=")(?:[^"]+)(")/, `$1${config.vadEngine}$2`)
      .replace(/(parser\.add_argument\("--vad-threshold",\s*type=float,\s*default=)[0-9.]+/, `$1${config.vadThreshold.toFixed(2)}`)
      .replace(/(parser\.add_argument\("--vad-end-threshold",\s*type=float,\s*default=)[0-9.]+/, `$1${config.vadEndThreshold.toFixed(2)}`)
      .replace(/(parser\.add_argument\("--silence-duration",\s*type=float,\s*default=)[0-9.]+/, `$1${config.silenceDuration.toFixed(1)}`)
      .replace(/(parser\.add_argument\("--partial-chunk",\s*type=float,\s*default=)[0-9.]+/, `$1${config.partialChunkSeconds.toFixed(1)}`)
      .replace(/(parser\.add_argument\("--barge-in-threshold",\s*type=float,\s*default=)[0-9.]+/, `$1${config.bargeInThreshold.toFixed(2)}`)
      .replace(/(parser\.add_argument\("--barge-in-frames",\s*type=int,\s*default=)[0-9]+/, `$1${config.bargeInMinFrames}`);
  }

  if (filename === 'vad_silero.py') {
    return rawContent
      .replace(/(speech_threshold: float = )[0-9.]+/, `$1${config.vadThreshold.toFixed(2)}`)
      .replace(/(end_threshold: float = )[0-9.]+/, `$1${config.vadEndThreshold.toFixed(2)}`)
      .replace(/(min_speech_duration: float = )[0-9.]+/, `$1${config.minSpeechDuration.toFixed(2)}`)
      .replace(/(min_silence_duration: float = )[0-9.]+/, `$1${config.silenceDuration.toFixed(1)}`)
      .replace(/(pre_roll_duration: float = )[0-9.]+/, `$1${config.preRollDuration.toFixed(1)}`)
      .replace(/(max_speech_duration: float = )[0-9.]+/, `$1${config.maxDuration.toFixed(1)}`);
  }

  if (filename === 'voice_bridge.py') {
    return rawContent
      .replace(
        /(parser\.add_argument\(\s*"--mode",\s*default=")(?:[^"]+)(")/,
        `$1${config.triggerMode}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--vad-engine",\s*default=")(?:[^"]+)(")/,
        `$1${config.vadEngine}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--vad-threshold",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.vadThreshold.toFixed(2)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--vad-end-threshold",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.vadEndThreshold.toFixed(2)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--min-speech",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.minSpeechDuration.toFixed(2)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--pre-roll",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.preRollDuration.toFixed(1)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--stt-model",\s*default=")(?:[^"]+)(")/,
        `$1${config.sttModel}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--device",\s*default=")(?:[^"]+)(")/,
        `$1${config.device}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--compute-type",\s*default=")(?:[^"]+)(")/,
        `$1${config.computeType}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--language",\s*default=")(?:[^"]+)(")/,
        `$1${config.language}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--voice",\s*default=")(?:[^"]+)(")/,
        `$1${config.voice}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--speed",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.speed.toFixed(1)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--persona",\s*default=")(?:[^"]+)(")/,
        `$1${config.persona}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--silence-duration",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.silenceDuration.toFixed(1)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--max-duration",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.maxDuration.toFixed(1)}$2`,
      )
      .replace(
        /(help="Whisper model size \(default: )[^)]+(\)\.")/,
        `$1${config.sttModel}$2`,
      )
      .replace(
        /(help="Compute device for Whisper \(default: )[^)]+(\)\.")/,
        `$1${config.device}$2`,
      )
      .replace(
        /(help="Whisper quantization type \(default: )[^)]+(\)\.")/,
        `$1${config.computeType}$2`,
      )
      .replace(
        /(help=f"Kokoro voice ID \(default: )[^)]+(\)\.)/,
        `$1${config.voice}$2`,
      );
  }

  if (filename === 'stt_whisper.py') {
    return rawContent
      .replace(/(model_size: str = ")(?:[^"]+)(")/, `$1${config.sttModel}$2`)
      .replace(/(device: str = ")(?:[^"]+)(")/, `$1${config.device}$2`)
      .replace(/(compute_type: str = ")(?:[^"]+)(")/, `$1${config.computeType}$2`)
      .replace(
        /(language: Optional\[str\] = )(?:"[^"]+"|None)/,
        `$1${config.language === 'auto' ? 'None' : `"${config.language}"`}`,
      )
      .replace(/(vad_filter: bool = )(?:True|False)/, `$1${config.vadFilter ? 'True' : 'False'}`)
      .replace(/(local_files_only: bool = )(?:True|False)/, `$1${config.offlineOnly ? 'True' : 'False'}`)
      .replace(
        /(parser\.add_argument\(\s*"--vad-engine",\s*default=")(?:[^"]+)(")/,
        `$1${config.vadEngine}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--vad-threshold",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.vadThreshold.toFixed(2)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--vad-end-threshold",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.vadEndThreshold.toFixed(2)}$2`,
      )
      .replace(
        /(parser\.add_argument\(\s*"--silence-duration",\s*type=float,\s*default=)[0-9.]+(,)/,
        `$1${config.silenceDuration.toFixed(1)}$2`,
      );
  }

  if (filename === 'tts_kokoro.py') {
    return rawContent
      .replace(/(voice: str = ")(?:[^"]+)(")/, `$1${config.voice}$2`)
      .replace(/(speed: float = )[0-9.]+/, `$1${config.speed.toFixed(1)}`)
      .replace(/(local_files_only: bool = )(?:True|False)/, `$1${config.offlineOnly ? 'True' : 'False'}`);
  }

  if (filename === 'download_models.py') {
    return rawContent
      .replace(/(parser\.add_argument\(\s*"--stt-model",\s*default=")(?:[^"]+)(")/, `$1${config.sttModel}$2`)
      .replace(/(parser\.add_argument\(\s*"--voice",\s*default=")(?:[^"]+)(")/, `$1${config.voice}$2`);
  }

  return rawContent;
}

/**
 * Mirrors Python's `chunk_text()` in `tts_kokoro.py` for browser dry runs.
 */
export function chunkTextForKokoro(text: string, maxChars = 240): string[] {
  const cleaned = text.replace(/\s+/g, ' ').trim();
  if (!cleaned) return [];
  const sentences = cleaned.split(/(?<=[.!?])\s+/);
  const chunks: string[] = [];
  let current = '';

  for (const sentence of sentences) {
    if (sentence.length > maxChars) {
      if (current) {
        chunks.push(current);
        current = '';
      }
      const words = sentence.split(' ');
      let part = '';
      for (const word of words) {
        const candidate = part ? `${part} ${word}` : word;
        if (candidate.length <= maxChars) {
          part = candidate;
        } else {
          if (part) chunks.push(part);
          part = word;
        }
      }
      if (part) chunks.push(part);
      continue;
    }

    const candidate = current ? `${current} ${sentence}` : sentence;
    if (candidate.length <= maxChars) {
      current = candidate;
    } else {
      if (current) chunks.push(current);
      current = sentence;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

/**
 * Deterministic mirror of `MockLocalLLM.generate()` in `voice_bridge.py`.
 */
export function generateMockLlmReply(
  userText: string,
  persona: MockPersona,
  turnNumber: number,
): string {
  const trimmed = userText.trim();
  const normalized = trimmed.toLowerCase();

  if (!normalized) {
    return "I didn't catch any words. Please try speaking again.";
  }

  if (persona === 'echo') {
    return `Turn ${turnNumber}. You said: ${trimmed}`;
  }

  let reply: string;
  if (normalized.includes('sample rate') || normalized.includes('khz')) {
    reply =
      'Silero VAD and Whisper both run at 16 kilohertz mono, while Kokoro-82M synthesizes playback audio at 24 kilohertz.';
  } else if (
    normalized.includes('vad') ||
    normalized.includes('hands-free') ||
    normalized.includes('hands free')
  ) {
    reply =
      'Silero VAD monitors 32 millisecond microphone frames locally and starts capturing automatically when you speak, including a pre-roll buffer.';
  } else if (normalized.includes('weather')) {
    reply =
      "I'm running completely offline without internet access, so I can't check live weather. Once you connect a local tool, I'll read it right back.";
  } else if (normalized.includes('timer') || normalized.includes('remind')) {
    reply =
      'Local timer intent received. In the full agent loop, this hook will trigger your local scheduler without leaving your machine.';
  } else if (/\b(hello|hi|hey)\b/.test(normalized)) {
    reply =
      'Hello! Hands-free mode is active with Silero VAD. Speech recognition and synthesis are both running entirely on your device.';
  } else if (normalized.includes('recursion')) {
    reply =
      'Recursion is when a function calls itself on a smaller version of the same problem until it hits a base case and unwinds.';
  } else {
    reply = `I heard: ${trimmed}. That response was generated by the mock local language model and is ready to be swapped for Ollama or llama.cpp.`;
  }

  if (persona === 'technical') {
    return `${reply} Pipeline turn ${turnNumber} completed locally.`;
  }
  return reply;
}

export interface VadTraceFrame {
  index: number;
  prob: number;
  state: 'idle' | 'pre_roll' | 'speaking' | 'trailing_silence' | 'ignored';
}

export interface VadTraceSummary {
  frames: VadTraceFrame[];
  outcome: 'emitted' | 'ignored_short';
  preRollMs: number;
  speechMs: number;
  silenceTailMs: number;
  totalMs: number;
  startThreshold: number;
  endThreshold: number;
}

/**
 * Simulates the exact `UtteranceSegmenter` hysteresis + pre-roll state machine
 * over a realistic sequence of 32ms Silero VAD frame probabilities.
 */
export function simulateVadTrace(
  config: PipelineConfig,
  scenario: 'speech' | 'short_noise' = 'speech',
): VadTraceSummary {
  const frameMs = 32;
  const probs =
    scenario === 'short_noise'
      ? [
          0.04, 0.06, 0.05, 0.08, 0.07, 0.05,
          0.74, 0.81, 0.62, // ~96ms pop/click
          0.12, 0.08, 0.05, 0.04, 0.05, 0.06, 0.04, 0.03, 0.05, 0.04, 0.04,
          0.03, 0.04, 0.03, 0.04,
        ]
      : [
          0.05, 0.06, 0.04, 0.08, 0.07, 0.09, 0.06,
          0.72, 0.88, 0.92, 0.89, 0.85,
          // brief mid-word dip staying above end_threshold (hysteresis test)
          0.42, 0.39,
          0.83, 0.91, 0.94, 0.87, 0.79, 0.68,
          0.22, 0.14, 0.09, 0.06, 0.05, 0.04, 0.05, 0.03,
        ];

  const preRollCount = Math.max(0, Math.round((config.preRollDuration * 1000) / frameMs));
  const minSpeechCount = Math.max(1, Math.round((config.minSpeechDuration * 1000) / frameMs));

  let state: 'idle' | 'speaking' | 'trailing_silence' = 'idle';
  let speechFrames = 0;
  let silenceFrames = 0;
  let startIdx = -1;
  const frames: VadTraceFrame[] = [];

  for (let i = 0; i < probs.length; i += 1) {
    const p = probs[i];
    if (state === 'idle') {
      if (p >= config.vadThreshold) {
        state = 'speaking';
        startIdx = i;
        speechFrames = 1;
        silenceFrames = 0;
        frames.push({ index: i, prob: p, state: 'speaking' });
      } else {
        frames.push({ index: i, prob: p, state: 'idle' });
      }
      continue;
    }

    if (p >= config.vadEndThreshold) {
      state = 'speaking';
      speechFrames += 1;
      silenceFrames = 0;
      frames.push({ index: i, prob: p, state: 'speaking' });
    } else {
      state = 'trailing_silence';
      silenceFrames += 1;
      frames.push({ index: i, prob: p, state: 'trailing_silence' });
    }
  }

  const emitted = startIdx !== -1 && speechFrames >= minSpeechCount;

  if (startIdx !== -1) {
    if (emitted) {
      const preStart = Math.max(0, startIdx - preRollCount);
      for (let i = preStart; i < startIdx; i += 1) {
        frames[i].state = 'pre_roll';
      }
    } else {
      for (let i = startIdx; i < frames.length; i += 1) {
        if (frames[i].state === 'speaking' || frames[i].state === 'trailing_silence') {
          frames[i].state = 'ignored';
        }
      }
    }
  }

  const preRollFramesActual = frames.filter((f) => f.state === 'pre_roll').length;
  const preRollMs = preRollFramesActual * frameMs;
  const speechMs = speechFrames * frameMs;
  const silenceTailMs = silenceFrames * frameMs;

  return {
    frames,
    outcome: emitted ? 'emitted' : 'ignored_short',
    preRollMs,
    speechMs,
    silenceTailMs,
    totalMs: emitted ? preRollMs + speechMs + silenceTailMs : 0,
    startThreshold: config.vadThreshold,
    endThreshold: config.vadEndThreshold,
  };
}

export interface DryRunTurn {
  id: string;
  timestamp: string;
  inputText: string;
  transcript: string;
  response: string;
  triggerMode: TriggerMode;
  vadEngine: VadEngine;
  vadTrace?: VadTraceSummary;
  sttModel: WhisperModel;
  computeType: ComputeType;
  voice: string;
  speed: number;
  persona: MockPersona;
  chunks: string[];
  estimatedSttSec: number;
  estimatedLlmSec: number;
  estimatedTtsSec: number;
  estimatedAudioSec: number;
  isError?: boolean;
  errorStage?: 'VAD' | 'STT' | 'TTS';
  errorMessage?: string;
}

export function estimateAudioDurationSec(text: string, speed: number): number {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  if (words === 0) return 0;
  const baseSeconds = words / 2.6;
  return Math.round((baseSeconds / Math.max(0.5, speed)) * 100) / 100;
}

export function getWhisperEstimateMultiplier(model: WhisperModel): number {
  switch (model) {
    case 'tiny':
    case 'tiny.en':
      return 0.18;
    case 'base':
    case 'base.en':
      return 0.28;
    case 'small':
    case 'small.en':
      return 0.52;
    case 'medium':
      return 0.95;
  }
}

export function createDryRunTurn(
  inputText: string,
  config: PipelineConfig,
  turnNumber: number,
  options?: { simulateError?: 'missing_mic' | 'offline_weights' | 'short_noise' },
): DryRunTurn {
  const id = `turn-${Date.now()}-${turnNumber}`;
  const timestamp = new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });

  if (options?.simulateError === 'short_noise') {
    const vadTrace = simulateVadTrace(config, 'short_noise');
    return {
      id,
      timestamp,
      inputText: '(keyboard click / noise burst)',
      transcript: '',
      response: '',
      triggerMode: config.triggerMode,
      vadEngine: config.vadEngine,
      vadTrace,
      sttModel: config.sttModel,
      computeType: config.computeType,
      voice: config.voice,
      speed: config.speed,
      persona: config.persona,
      chunks: [],
      estimatedSttSec: 0,
      estimatedLlmSec: 0,
      estimatedTtsSec: 0,
      estimatedAudioSec: 0,
      isError: true,
      errorStage: 'VAD',
      errorMessage: `Ignored short noise burst (${vadTrace.speechMs} ms < min_speech_duration ${Math.round(
        config.minSpeechDuration * 1000,
      )} ms). Whisper STT was skipped so no false turn ran.`,
    };
  }

  if (options?.simulateError === 'missing_mic') {
    return {
      id,
      timestamp,
      inputText: '',
      transcript: '',
      response: '',
      triggerMode: config.triggerMode,
      vadEngine: config.vadEngine,
      sttModel: config.sttModel,
      computeType: config.computeType,
      voice: config.voice,
      speed: config.speed,
      persona: config.persona,
      chunks: [],
      estimatedSttSec: 0,
      estimatedLlmSec: 0,
      estimatedTtsSec: 0,
      estimatedAudioSec: 0,
      isError: true,
      errorStage: 'STT',
      errorMessage:
        'AudioInputError: Failed to read from microphone. Verify microphone permissions and that PortAudio sees a default input device.',
    };
  }

  if (options?.simulateError === 'offline_weights') {
    return {
      id,
      timestamp,
      inputText: inputText.trim(),
      transcript: inputText.trim(),
      response: '',
      triggerMode: config.triggerMode,
      vadEngine: config.vadEngine,
      sttModel: config.sttModel,
      computeType: config.computeType,
      voice: config.voice,
      speed: config.speed,
      persona: config.persona,
      chunks: [],
      estimatedSttSec: 0,
      estimatedLlmSec: 0,
      estimatedTtsSec: 0,
      estimatedAudioSec: 0,
      isError: true,
      errorStage: 'TTS',
      errorMessage: `ModelLoadError: Kokoro voice '${config.voice}' not found in local cache while HF_HUB_OFFLINE=1. Run 'python download_models.py --stt-model ${config.sttModel} --voice ${config.voice}' once while connected.`,
    };
  }

  const transcript = inputText.replace(/\s+/g, ' ').trim();
  const response = generateMockLlmReply(transcript, config.persona, turnNumber);
  const chunks = chunkTextForKokoro(response);
  const vadTrace = config.triggerMode === 'vad' ? simulateVadTrace(config, 'speech') : undefined;
  const inputAudioSec = estimateAudioDurationSec(transcript, 1.0);
  const estimatedAudioSec = estimateAudioDurationSec(response, config.speed);
  const sttMult = getWhisperEstimateMultiplier(config.sttModel);
  const estimatedSttSec = Math.round(Math.max(0.15, inputAudioSec * sttMult) * 100) / 100;
  const estimatedLlmSec = 0.01;
  const estimatedTtsSec = Math.round(Math.max(0.22, estimatedAudioSec * 0.24) * 100) / 100;

  return {
    id,
    timestamp,
    inputText: transcript,
    transcript,
    response,
    triggerMode: config.triggerMode,
    vadEngine: config.vadEngine,
    vadTrace,
    sttModel: config.sttModel,
    computeType: config.computeType,
    voice: config.voice,
    speed: config.speed,
    persona: config.persona,
    chunks,
    estimatedSttSec,
    estimatedLlmSec,
    estimatedTtsSec,
    estimatedAudioSec,
  };
}

export function getSetupCommands(os: SetupOS): {
  systemDepsLabel: string;
  systemDepsCmd: string;
  venvCmd: string;
  note: string;
} {
  if (os === 'macos') {
    return {
      systemDepsLabel: 'Install PortAudio, ffmpeg, and espeak-ng via Homebrew',
      systemDepsCmd: 'brew install portaudio ffmpeg espeak-ng',
      venvCmd: `python3 -m venv .venv\nsource .venv/bin/activate\npip install --upgrade pip\npip install -r requirements.txt`,
      note: 'Apple Silicon (M1–M4) runs Silero VAD ONNX and faster-whisper CPU int8 smoothly without CUDA.',
    };
  }
  if (os === 'linux') {
    return {
      systemDepsLabel: 'Install system audio libraries (Ubuntu / Debian)',
      systemDepsCmd: 'sudo apt update && sudo apt install -y portaudio19-dev ffmpeg espeak-ng libsndfile1',
      venvCmd: `python3 -m venv .venv\nsource .venv/bin/activate\npip install --upgrade pip\npip install -r requirements.txt`,
      note: 'For NVIDIA GPUs, ensure matching CUDA/cuDNN libraries are available; otherwise Whisper automatically falls back to CPU int8.',
    };
  }
  return {
    systemDepsLabel: 'Install ffmpeg and eSpeak-NG via winget (PowerShell)',
    systemDepsCmd: 'winget install Gyan.FFmpeg\nwinget install eSpeak-NG.eSpeak-NG',
    venvCmd: `py -3 -m venv .venv\n.venv\\Scripts\\Activate.ps1\npython -m pip install --upgrade pip\npip install -r requirements.txt`,
    note: 'Restart PowerShell after installing eSpeak-NG so Kokoro locates the phonemizer binary on PATH. Windows sounddevice wheels bundle PortAudio.',
  };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

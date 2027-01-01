import { ArrowRight, RotateCcw } from 'lucide-react';
import { useState } from 'react';
import {
  DEFAULT_CONFIG,
  KOKORO_VOICES,
  WHISPER_MODELS,
  buildBridgeCommand,
  clampMinSpeechDuration,
  clampPreRollDuration,
  clampSilenceDuration,
  clampSpeed,
  clampVadEndThreshold,
  clampVadThreshold,
  isDefaultConfig,
  type ComputeDevice,
  type ComputeType,
  type MockPersona,
  type PipelineConfig,
  type TriggerMode,
  type VadEngine,
  type WhisperModel,
} from '../lib/pipelineConfig';
import { PROJECT_FILES } from '../lib/rawFiles';
import { CopyButton } from './CopyButton';

type StageKey = 'vad' | 'stt' | 'llm' | 'tts';

interface OverviewViewProps {
  config: PipelineConfig;
  onChangeConfig: (next: PipelineConfig) => void;
  onOpenFile: (path: string) => void;
  onNavigateTab: (tab: 'call' | 'browser' | 'source' | 'dryrun' | 'setup') => void;
}

const STAGE_DETAILS: Record<
  StageKey,
  {
    title: string;
    file: string;
    rate: string;
    summary: string;
    points: string[];
  }
> = {
  vad: {
    title: '00. Hands-Free Silero VAD',
    file: 'vad_silero.py',
    rate: '16 kHz · 32 ms frames',
    summary:
      'Monitors incoming 512-sample frames locally using Silero VAD (ONNX Runtime), starts capturing automatically when speech begins, and stops on trailing silence.',
    points: [
      'Start/end hysteresis prevents brief mid-word pauses from cutting you off',
      'Pre-roll ring buffer preserves the opening syllable before speech triggers',
      'Microphone stream closes during TTS playback to prevent speaker echo triggers',
    ],
  },
  stt: {
    title: '01. Speech-to-Text (faster-whisper)',
    file: 'stt_whisper.py',
    rate: '16 kHz mono PCM',
    summary:
      'Transcribes the emitted utterance buffer directly in memory (or reads files on disk) using CTranslate2 quantized models with zero cloud calls.',
    points: [
      'Automatic CUDA float16 probe with fallback to CPU int8',
      'Optional Silero VAD filter inside Whisper decoding to drop dead air',
      'Typed exceptions for missing weights, mic access, and bad files',
    ],
  },
  llm: {
    title: '02. Local LLM Interface (Mocked)',
    file: 'voice_bridge.py',
    rate: 'In-process protocol',
    summary:
      'Implements the LocalLLMClient protocol with a deterministic MockLocalLLM so the hands-free loop works offline today and swaps cleanly to Ollama or llama.cpp later.',
    points: [
      'Receives transcribed text plus full turn history list',
      'Three built-in mock personas: concise, technical, and echo',
      'Zero external HTTP calls or cloud API keys required',
    ],
  },
  tts: {
    title: '03. Text-to-Speech (Kokoro-82M)',
    file: 'tts_kokoro.py',
    rate: '24 kHz float32 WAV',
    summary:
      'Splits replies into sentence-aware chunks, runs Kokoro KPipeline locally using the selected voice tensor, optionally exports WAV audio, and plays aloud.',
    points: [
      '11 curated American and British English voices validated at startup',
      'Sentence-boundary chunker prevents pauses or overflow on long answers',
      'Supports --no-play and --save-wav for headless server runs',
    ],
  },
};

export function OverviewView({
  config,
  onChangeConfig,
  onOpenFile,
  onNavigateTab,
}: OverviewViewProps) {
  const [selectedStage, setSelectedStage] = useState<StageKey>('vad');
  const activeStage = STAGE_DETAILS[selectedStage];
  const activeModel = WHISPER_MODELS.find((m) => m.id === config.sttModel) ?? WHISPER_MODELS[2];
  const activeVoice = KOKORO_VOICES.find((v) => v.id === config.voice) ?? KOKORO_VOICES[0];
  const bridgeCmd = buildBridgeCommand(config);
  const modified = !isDefaultConfig(config);

  const update = <K extends keyof PipelineConfig>(key: K, value: PipelineConfig[K]) => {
    onChangeConfig({ ...config, [key]: value });
  };

  const progressX =
    selectedStage === 'vad'
      ? '120'
      : selectedStage === 'stt'
        ? '240'
        : selectedStage === 'llm'
          ? '360'
          : '480';

  return (
    <div className="space-y-10">
      {/* Hero Split */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-6 flex flex-col justify-between space-y-6">
          <div className="space-y-4">
            <p className="text-xs font-medium text-[#4B5563]">
              Silero VAD · faster-whisper · Kokoro-82M · Zero cloud calls
            </p>
            <h1 className="text-[clamp(2rem,3.4vw,2.85rem)] font-bold leading-[1.08] tracking-[-0.025em] text-[#111827] max-w-xl [text-wrap:balance]">
              Hands-free local voice pipeline in Python
            </h1>
            <p className="text-[15px] leading-relaxed text-[#4B5563] max-w-xl">
              Speak naturally with no keypresses. Silero VAD automatically detects when you start
              and stop talking, hands the utterance to faster-whisper, queries a swappable local
              LLM interface, and plays back 24 kHz speech from Kokoro-82M.
            </p>
          </div>

          <div className="space-y-3">
            <div className="flex items-start justify-between gap-3 bg-white border border-[#E2E6EC] rounded-lg px-4 py-3">
              <code className="font-mono text-xs leading-relaxed text-[#111827] whitespace-pre-wrap break-words tabular-nums">
                {bridgeCmd}
              </code>
              <CopyButton text={bridgeCmd} label="Copy" ariaLabel="Copy voice bridge CLI command" />
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigateTab('call')}
                className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <span>Open Voice Call</span>
                <ArrowRight className="w-4 h-4" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onNavigateTab('browser')}
                className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-[#111827] bg-white border border-[#E2E6EC] hover:bg-[#F1F4F8] rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <span>Open Browser Tool</span>
              </button>
              <button
                type="button"
                onClick={() => onOpenFile('browser_tool.py')}
                className="px-2 py-2 text-sm font-medium text-[#4B5563] hover:text-[#111827] transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                Inspect browser_tool.py
              </button>
            </div>
          </div>
        </div>

        {/* Interactive Signal Flow Diagram (4 stages) */}
        <div className="lg:col-span-6 bg-white border border-[#E2E6EC] rounded-xl p-6 flex flex-col justify-between gap-5">
          <div className="flex items-center justify-between gap-4">
            <h2 className="text-base font-semibold text-[#111827]">Pipeline Signal Flow</h2>
            <span className="text-xs text-[#6B7280]">Select a stage to inspect</span>
          </div>

          <div className="flex flex-col gap-3">
            <svg
              viewBox="0 0 600 84"
              className="w-full h-auto"
              role="img"
              aria-label="Audio signal flow from microphone input through Silero VAD, Whisper STT, local mock LLM, and Kokoro 24 kHz output"
            >
              <line x1="20" y1="42" x2="580" y2="42" stroke="#E2E6EC" strokeWidth="2" />
              <line x1="20" y1="42" x2={progressX} y2="42" stroke="#1D4ED8" strokeWidth="2" />
              {/* Input waveform bars (16 kHz) */}
              {[
                { x: 24, h: 12 },
                { x: 32, h: 28 },
                { x: 40, h: 42 },
                { x: 48, h: 24 },
                { x: 56, h: 36 },
                { x: 64, h: 16 },
              ].map((bar) => (
                <rect
                  key={bar.x}
                  x={bar.x}
                  y={42 - bar.h / 2}
                  width="4"
                  height={bar.h}
                  rx="2"
                  fill={selectedStage === 'vad' || selectedStage === 'stt' ? '#1D4ED8' : '#94A3B8'}
                />
              ))}

              {/* VAD Node */}
              <circle
                cx="120"
                cy="42"
                r="9.5"
                fill={selectedStage === 'vad' ? '#1D4ED8' : '#FFFFFF'}
                stroke="#1D4ED8"
                strokeWidth="2.5"
              />
              <text x="120" y="72" textAnchor="middle" fill="#374151" fontSize="11" fontWeight="600">
                Silero VAD
              </text>

              {/* STT Node */}
              <circle
                cx="240"
                cy="42"
                r="9.5"
                fill={selectedStage === 'stt' ? '#1D4ED8' : '#FFFFFF'}
                stroke={selectedStage === 'vad' ? '#94A3B8' : '#1D4ED8'}
                strokeWidth="2.5"
              />
              <text x="240" y="72" textAnchor="middle" fill="#374151" fontSize="11" fontWeight="600">
                STT
              </text>

              {/* Mock LLM Node */}
              <circle
                cx="360"
                cy="42"
                r="9.5"
                fill={selectedStage === 'llm' ? '#1D4ED8' : '#FFFFFF'}
                stroke={selectedStage === 'llm' || selectedStage === 'tts' ? '#1D4ED8' : '#94A3B8'}
                strokeWidth="2.5"
              />
              <text x="360" y="72" textAnchor="middle" fill="#374151" fontSize="11" fontWeight="600">
                Mock LLM
              </text>

              {/* TTS Node */}
              <circle
                cx="480"
                cy="42"
                r="9.5"
                fill={selectedStage === 'tts' ? '#1D4ED8' : '#FFFFFF'}
                stroke={selectedStage === 'tts' ? '#1D4ED8' : '#94A3B8'}
                strokeWidth="2.5"
              />
              <text x="480" y="72" textAnchor="middle" fill="#374151" fontSize="11" fontWeight="600">
                TTS
              </text>

              {/* Output waveform bars (24 kHz) */}
              {[
                { x: 528, h: 14 },
                { x: 536, h: 34 },
                { x: 544, h: 46 },
                { x: 552, h: 28 },
                { x: 560, h: 38 },
                { x: 568, h: 18 },
              ].map((bar) => (
                <rect
                  key={bar.x}
                  x={bar.x}
                  y={42 - bar.h / 2}
                  width="4"
                  height={bar.h}
                  rx="2"
                  fill={selectedStage === 'tts' ? '#1D4ED8' : '#94A3B8'}
                />
              ))}
              <text x="44" y="14" textAnchor="middle" fill="#6B7280" fontSize="10">
                16 kHz in
              </text>
              <text x="550" y="14" textAnchor="middle" fill="#6B7280" fontSize="10">
                24 kHz out
              </text>
            </svg>

            <div className="grid grid-cols-4 gap-1 p-1 bg-[#F1F4F8] rounded-lg" role="group" aria-label="Pipeline stage selector">
              {([
                { key: 'vad', label: 'VAD' },
                { key: 'stt', label: 'STT' },
                { key: 'llm', label: 'Mock LLM' },
                { key: 'tts', label: 'TTS' },
              ] as const).map((item) => (
                <button
                  key={item.key}
                  type="button"
                  aria-pressed={selectedStage === item.key}
                  onClick={() => setSelectedStage(item.key)}
                  className={`px-2 py-1.5 text-xs font-medium rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                    selectedStage === item.key
                      ? 'bg-white text-[#111827] shadow-xs'
                      : 'text-[#4B5563] hover:text-[#111827]'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div className="border-t border-[#E2E6EC] pt-4 space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-sm font-semibold text-[#111827]">{activeStage.title}</h3>
              <span className="font-mono text-xs text-[#6B7280] tabular-nums">{activeStage.rate}</span>
            </div>
            <p className="text-sm leading-relaxed text-[#4B5563]">{activeStage.summary}</p>
            <ul className="space-y-1.5 text-xs text-[#4B5563]">
              {activeStage.points.map((pt) => (
                <li key={pt} className="flex items-start gap-2">
                  <span className="text-[#1D4ED8] mt-[1px]" aria-hidden="true">–</span>
                  <span>{pt}</span>
                </li>
              ))}
            </ul>
            <button
              type="button"
              onClick={() => onOpenFile(activeStage.file)}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] cursor-pointer"
            >
              <span>Open {activeStage.file}</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      </section>

      {/* 4-column unboxed hairline summary strip */}
      <section
        aria-label="Pipeline specification summary"
        className="grid grid-cols-2 lg:grid-cols-4 border-y border-[#E2E6EC] divide-y lg:divide-y-0 lg:divide-x divide-[#E2E6EC]"
      >
        <div className="py-5 pr-4">
          <p className="text-xs text-[#6B7280]">Capture Trigger</p>
          <p className="mt-1 text-xl font-semibold text-[#111827] font-mono tabular-nums">
            {config.triggerMode === 'vad' ? `${config.vadEngine} VAD` : 'push-to-talk'}
          </p>
          <p className="mt-0.5 text-xs text-[#6B7280] tabular-nums">
            {config.triggerMode === 'vad'
              ? `start ${config.vadThreshold.toFixed(2)} · end ${config.vadEndThreshold.toFixed(2)} · ${config.preRollDuration.toFixed(1)}s pre-roll`
              : 'Press Enter per turn'}
          </p>
        </div>
        <div className="py-5 pl-4 lg:px-6">
          <p className="text-xs text-[#6B7280]">Whisper Model</p>
          <p className="mt-1 text-xl font-semibold text-[#111827] font-mono tabular-nums">
            {activeModel.id}
          </p>
          <p className="mt-0.5 text-xs text-[#6B7280] tabular-nums">
            ~{activeModel.approxSizeMb} MB · {activeModel.params} params
          </p>
        </div>
        <div className="py-5 pr-4 lg:px-6">
          <p className="text-xs text-[#6B7280]">Kokoro Voice</p>
          <p className="mt-1 text-xl font-semibold text-[#111827] font-mono tabular-nums">
            {activeVoice.id}
          </p>
          <p className="mt-0.5 text-xs text-[#6B7280] tabular-nums">
            {activeVoice.accent} · {config.speed.toFixed(1)}x speed
          </p>
        </div>
        <div className="py-5 pl-4 lg:pl-6">
          <p className="text-xs text-[#6B7280]">Network Dependency</p>
          <p className="mt-1 text-xl font-semibold text-[#111827] font-mono tabular-nums">
            0 calls
          </p>
          <p className="mt-0.5 text-xs text-[#6B7280]">
            {config.offlineOnly ? 'Air-gapped HF_HUB_OFFLINE=1' : 'Downloads missing weights once'}
          </p>
        </div>
      </section>

      {/* Live Pipeline Configurator */}
      <section className="bg-white border border-[#E2E6EC] rounded-xl p-6 space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-[#111827]">Default Pipeline Configuration</h2>
            <p className="text-sm text-[#4B5563]">
              Tune Silero VAD detection, Whisper STT, and Kokoro TTS defaults. Changes sync to the CLI commands, source files, and zip archive.
            </p>
          </div>
          {modified && (
            <button
              type="button"
              onClick={() => onChangeConfig(DEFAULT_CONFIG)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#374151] bg-white border border-[#E2E6EC] hover:bg-[#F1F4F8] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Reset Defaults</span>
            </button>
          )}
        </div>

        {/* Hands-free Silero VAD Controls */}
        <div className="border-t border-[#E2E6EC] pt-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#111827]">Silero VAD Speech Detection</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            <div className="space-y-1.5">
              <label htmlFor="cfg-trigger-mode" className="block text-xs font-medium text-[#374151]">
                Trigger Mode
              </label>
              <select
                id="cfg-trigger-mode"
                value={config.triggerMode}
                onChange={(e) => update('triggerMode', e.target.value as TriggerMode)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                <option value="vad">Hands-free (Auto VAD)</option>
                <option value="push">Manual (Enter-to-talk)</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-vad-engine" className="block text-xs font-medium text-[#374151]">
                VAD Engine
              </label>
              <select
                id="cfg-vad-engine"
                value={config.vadEngine}
                disabled={config.triggerMode !== 'vad'}
                onChange={(e) => update('vadEngine', e.target.value as VadEngine)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] disabled:bg-[#F7F8FA] disabled:text-[#6B7280] focus:border-[#1D4ED8]"
              >
                <option value="silero">Silero VAD (ONNX)</option>
                <option value="energy">RMS Energy Fallback</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-vad-start" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                <span>Speech Start Threshold</span>
                <span className="font-mono tabular-nums text-[#111827]">{config.vadThreshold.toFixed(2)}</span>
              </label>
              <input
                id="cfg-vad-start"
                type="range"
                min="0.2"
                max="0.9"
                step="0.05"
                disabled={config.triggerMode !== 'vad'}
                value={config.vadThreshold}
                onChange={(e) => {
                  const nextStart = clampVadThreshold(Number(e.target.value));
                  onChangeConfig({
                    ...config,
                    vadThreshold: nextStart,
                    vadEndThreshold: clampVadEndThreshold(config.vadEndThreshold, nextStart),
                  });
                }}
                className="w-full h-10 accent-[#1D4ED8] cursor-pointer disabled:opacity-40"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-vad-end" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                <span>End Hysteresis Threshold</span>
                <span className="font-mono tabular-nums text-[#111827]">{config.vadEndThreshold.toFixed(2)}</span>
              </label>
              <input
                id="cfg-vad-end"
                type="range"
                min="0.05"
                max={config.vadThreshold}
                step="0.05"
                disabled={config.triggerMode !== 'vad'}
                value={config.vadEndThreshold}
                onChange={(e) =>
                  update('vadEndThreshold', clampVadEndThreshold(Number(e.target.value), config.vadThreshold))
                }
                className="w-full h-10 accent-[#1D4ED8] cursor-pointer disabled:opacity-40"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-preroll" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                <span>Pre-Roll Buffer</span>
                <span className="font-mono tabular-nums text-[#111827]">{config.preRollDuration.toFixed(1)}s</span>
              </label>
              <input
                id="cfg-preroll"
                type="range"
                min="0.0"
                max="1.0"
                step="0.1"
                disabled={config.triggerMode !== 'vad'}
                value={config.preRollDuration}
                onChange={(e) => update('preRollDuration', clampPreRollDuration(Number(e.target.value)))}
                className="w-full h-10 accent-[#1D4ED8] cursor-pointer disabled:opacity-40"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-min-speech" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                <span>Min Speech Duration</span>
                <span className="font-mono tabular-nums text-[#111827]">{config.minSpeechDuration.toFixed(2)}s</span>
              </label>
              <input
                id="cfg-min-speech"
                type="range"
                min="0.1"
                max="1.0"
                step="0.05"
                disabled={config.triggerMode !== 'vad'}
                value={config.minSpeechDuration}
                onChange={(e) => update('minSpeechDuration', clampMinSpeechDuration(Number(e.target.value)))}
                className="w-full h-10 accent-[#1D4ED8] cursor-pointer disabled:opacity-40"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-silence" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                <span>Trailing Silence Stop</span>
                <span className="font-mono tabular-nums text-[#111827]">{config.silenceDuration.toFixed(1)}s</span>
              </label>
              <input
                id="cfg-silence"
                type="range"
                min="0.3"
                max="3.0"
                step="0.1"
                value={config.silenceDuration}
                onChange={(e) => update('silenceDuration', clampSilenceDuration(Number(e.target.value)))}
                className="w-full h-10 accent-[#1D4ED8] cursor-pointer"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-persona" className="block text-xs font-medium text-[#374151]">
                Mock LLM Mode
              </label>
              <select
                id="cfg-persona"
                value={config.persona}
                onChange={(e) => update('persona', e.target.value as MockPersona)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                <option value="concise">concise (Helpful offline replies)</option>
                <option value="technical">technical (Includes turn notes)</option>
                <option value="echo">echo (Repeats transcript)</option>
              </select>
            </div>
          </div>
        </div>

        {/* STT & TTS Controls */}
        <div className="border-t border-[#E2E6EC] pt-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#111827]">STT &amp; TTS Model Settings</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            <div className="space-y-1.5">
              <label htmlFor="cfg-stt-model" className="block text-xs font-medium text-[#374151]">
                Whisper Model
              </label>
              <select
                id="cfg-stt-model"
                value={config.sttModel}
                onChange={(e) => update('sttModel', e.target.value as WhisperModel)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                {WHISPER_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} (~{m.approxSizeMb} MB)
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-device" className="block text-xs font-medium text-[#374151]">
                Compute Device
              </label>
              <select
                id="cfg-device"
                value={config.device}
                onChange={(e) => update('device', e.target.value as ComputeDevice)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                <option value="auto">auto (CUDA if available)</option>
                <option value="cpu">cpu</option>
                <option value="cuda">cuda</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-compute-type" className="block text-xs font-medium text-[#374151]">
                Quantization
              </label>
              <select
                id="cfg-compute-type"
                value={config.computeType}
                onChange={(e) => update('computeType', e.target.value as ComputeType)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                <option value="int8">int8 (recommended on CPU)</option>
                <option value="float16">float16 (GPU)</option>
                <option value="float32">float32</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-language" className="block text-xs font-medium text-[#374151]">
                Input Language
              </label>
              <select
                id="cfg-language"
                value={config.language}
                onChange={(e) => update('language', e.target.value)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                <option value="en">en (English)</option>
                <option value="auto">auto (Detect language)</option>
                <option value="es">es (Spanish)</option>
                <option value="fr">fr (French)</option>
                <option value="de">de (German)</option>
                <option value="ja">ja (Japanese)</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-voice" className="block text-xs font-medium text-[#374151]">
                Kokoro Voice
              </label>
              <select
                id="cfg-voice"
                value={config.voice}
                onChange={(e) => update('voice', e.target.value)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                {KOKORO_VOICES.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.id} — {v.accent} ({v.gender})
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="cfg-speed" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                <span>Speech Speed</span>
                <span className="font-mono tabular-nums text-[#111827]">{config.speed.toFixed(1)}x</span>
              </label>
              <input
                id="cfg-speed"
                type="range"
                min="0.5"
                max="2.0"
                step="0.1"
                value={config.speed}
                onChange={(e) => update('speed', clampSpeed(Number(e.target.value)))}
                className="w-full h-10 accent-[#1D4ED8] cursor-pointer"
              />
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-6 border-t border-[#E2E6EC] pt-4 text-sm text-[#374151]">
          <label className="inline-flex items-center gap-2.5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={config.vadFilter}
              onChange={(e) => update('vadFilter', e.target.checked)}
              className="w-4 h-4 rounded accent-[#1D4ED8]"
            />
            <span>Enable internal Whisper Silero VAD filter</span>
          </label>
          <label className="inline-flex items-center gap-2.5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={config.offlineOnly}
              onChange={(e) => update('offlineOnly', e.target.checked)}
              className="w-4 h-4 rounded accent-[#1D4ED8]"
            />
            <span>Enforce air-gapped offline mode (--offline)</span>
          </label>
        </div>
      </section>

      {/* Project Modules Table */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold text-[#111827]">Included Project Files</h2>
          <span className="text-xs text-[#6B7280] tabular-nums">
            {PROJECT_FILES.length} files · Verified with Python 3.11 unittest
          </span>
        </div>

        <div className="bg-white border border-[#E2E6EC] rounded-xl overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#E2E6EC] text-xs font-medium text-[#6B7280]">
                <th className="py-3 px-5">File</th>
                <th className="py-3 px-4">Component</th>
                <th className="py-3 px-4">Responsibility</th>
                <th className="py-3 px-5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E6EC] text-sm">
              {PROJECT_FILES.map((file) => (
                <tr key={file.path} className="hover:bg-[#F7F8FA] transition-colors duration-100">
                  <td className="py-3.5 px-5 font-mono text-xs font-medium text-[#111827] whitespace-nowrap">
                    {file.path}
                  </td>
                  <td className="py-3.5 px-4 text-xs text-[#4B5563] whitespace-nowrap">
                    {file.part}
                  </td>
                  <td className="py-3.5 px-4 text-xs text-[#4B5563] leading-relaxed">
                    {file.role}
                  </td>
                  <td className="py-3.5 px-5 text-right whitespace-nowrap">
                    <button
                      type="button"
                      onClick={() => onOpenFile(file.path)}
                      className="text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] cursor-pointer"
                    >
                      Open
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

import { useState } from 'react';
import {
  KOKORO_VOICES,
  buildBridgeCommand,
  buildDownloadCommand,
  buildSttCommand,
  buildTtsCommand,
  getSetupCommands,
  type PipelineConfig,
  type SetupOS,
} from '../lib/pipelineConfig';
import { CopyButton } from './CopyButton';

interface SetupGuideViewProps {
  config: PipelineConfig;
  onSelectVoice: (voiceId: string) => void;
}

const TROUBLESHOOTING = [
  {
    symptom: 'silero-vad is not installed',
    fix: 'Install via pip install silero-vad onnxruntime, or pass --vad-engine energy as a lightweight RMS fallback.',
  },
  {
    symptom: 'VAD triggers on clicks or chatter',
    fix: 'Raise --vad-threshold to 0.65 and increase --min-speech to 0.35 seconds to filter brief ambient pops.',
  },
  {
    symptom: 'VAD cuts off mid-sentence pauses',
    fix: 'Lower --vad-end-threshold to 0.25 and raise --silence-duration to 1.2 seconds for longer breathing pauses.',
  },
  {
    symptom: 'OSError: PortAudio library not found',
    fix: 'Install PortAudio via Homebrew (brew install portaudio) or apt (sudo apt install portaudio19-dev), then reinstall sounddevice.',
  },
  {
    symptom: 'Kokoro espeak-ng lookup error',
    fix: 'Verify espeak-ng --version runs in your shell. On Windows, open a fresh terminal after winget finishes installing eSpeak-NG.',
  },
  {
    symptom: 'CUDA or cuDNN initialization failure',
    fix: 'Pass --device cpu --compute-type int8. WhisperSTT also retries once on CPU int8 automatically when CUDA init fails.',
  },
  {
    symptom: 'No output device on headless Linux',
    fix: 'Pass --no-play --save-dir ./outputs (or --save-wav out.wav on tts_kokoro.py) to persist WAV files without speaker hardware.',
  },
];

export function SetupGuideView({ config, onSelectVoice }: SetupGuideViewProps) {
  const [os, setOs] = useState<SetupOS>('macos');
  const setup = getSetupCommands(os);
  const downloadCmd = buildDownloadCommand(config);
  const sttCmd = buildSttCommand(config);
  const ttsCmd = buildTtsCommand(config);
  const bridgeCmd = buildBridgeCommand(config);

  return (
    <div className="space-y-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-[-0.02em] text-[#111827]">
            Local Setup Guide
          </h1>
          <p className="text-sm text-[#4B5563]">
            Step-by-step installation instructions generated for your selected OS and pipeline configuration.
          </p>
        </div>

        <div className="inline-flex items-center gap-1 p-1 bg-[#F1F4F8] rounded-lg" role="group" aria-label="Operating system selector">
          {([
            { id: 'macos', label: 'macOS' },
            { id: 'linux', label: 'Linux' },
            { id: 'windows', label: 'Windows' },
          ] as const).map((item) => (
            <button
              key={item.id}
              type="button"
              aria-pressed={os === item.id}
              onClick={() => setOs(item.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                os === item.id
                  ? 'bg-white text-[#111827] shadow-xs'
                  : 'text-[#4B5563] hover:text-[#111827]'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Sequential Setup Steps */}
      <div className="bg-white border border-[#E2E6EC] rounded-xl divide-y divide-[#E2E6EC]">
        <div className="p-6 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-semibold text-[#111827]">
              01. {setup.systemDepsLabel}
            </h2>
            <CopyButton text={setup.systemDepsCmd} label="Copy" ariaLabel="Copy system dependency install command" />
          </div>
          <pre className="p-4 bg-[#FAFBFC] border border-[#E2E6EC] rounded-lg font-mono text-xs leading-relaxed text-[#111827] overflow-x-auto">
            <code>{setup.systemDepsCmd}</code>
          </pre>
          <p className="text-xs text-[#6B7280]">{setup.note}</p>
        </div>

        <div className="p-6 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-semibold text-[#111827]">
              02. Create virtual environment and install Python packages
            </h2>
            <CopyButton text={setup.venvCmd} label="Copy" ariaLabel="Copy virtual environment setup commands" />
          </div>
          <pre className="p-4 bg-[#FAFBFC] border border-[#E2E6EC] rounded-lg font-mono text-xs leading-relaxed text-[#111827] overflow-x-auto">
            <code>{setup.venvCmd}</code>
          </pre>
        </div>

        <div className="p-6 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-semibold text-[#111827]">
              03. Pre-download weights once for offline execution
            </h2>
            <CopyButton text={downloadCmd} label="Copy" ariaLabel="Copy model download command" />
          </div>
          <pre className="p-4 bg-[#FAFBFC] border border-[#E2E6EC] rounded-lg font-mono text-xs leading-relaxed text-[#111827] overflow-x-auto">
            <code>{downloadCmd}</code>
          </pre>
          <p className="text-xs text-[#6B7280]">
            Downloads faster-whisper ({config.sttModel}) and Kokoro-82M ({config.voice}), and verifies bundled Silero VAD ONNX weights for offline hands-free listening.
          </p>
        </div>

        <div className="p-6 space-y-4">
          <h2 className="text-base font-semibold text-[#111827]">
            04. Run each part or the full voice bridge
          </h2>
          <div className="space-y-3">
            {[
              { label: 'Part 1 — STT (microphone)', cmd: sttCmd },
              { label: 'Part 2 — TTS (Kokoro-82M)', cmd: ttsCmd },
              { label: 'Part 3 — Voice-to-Voice Bridge', cmd: bridgeCmd },
              { label: 'Unit tests (no weights required)', cmd: 'python3 -m unittest discover -s tests -v' },
            ].map((row) => (
              <div key={row.label} className="space-y-1.5">
                <div className="flex items-center justify-between gap-3">
                  <p className="text-xs font-medium text-[#374151]">{row.label}</p>
                  <CopyButton text={row.cmd} label="Copy" ariaLabel={`Copy command for ${row.label}`} />
                </div>
                <pre className="px-4 py-3 bg-[#FAFBFC] border border-[#E2E6EC] rounded-lg font-mono text-xs text-[#111827] overflow-x-auto">
                  <code>{row.cmd}</code>
                </pre>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Kokoro Voice Catalog */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold text-[#111827]">Kokoro-82M Voice Catalog</h2>
          <span className="text-xs text-[#6B7280] tabular-nums">
            {KOKORO_VOICES.length} English voices · Active: {config.voice}
          </span>
        </div>

        <div className="bg-white border border-[#E2E6EC] rounded-xl overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#E2E6EC] text-xs font-medium text-[#6B7280]">
                <th className="py-3 px-5">Voice ID</th>
                <th className="py-3 px-4">Accent</th>
                <th className="py-3 px-4">Gender</th>
                <th className="py-3 px-4">Character</th>
                <th className="py-3 px-5 text-right">Select</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E6EC] text-sm">
              {KOKORO_VOICES.map((voice) => {
                const isSelected = voice.id === config.voice;
                return (
                  <tr
                    key={voice.id}
                    className={isSelected ? 'bg-[#EFF6FF]/60' : 'hover:bg-[#F7F8FA] transition-colors duration-100'}
                  >
                    <td className="py-3 px-5 font-mono text-xs font-medium text-[#111827] whitespace-nowrap">
                      {voice.id}
                    </td>
                    <td className="py-3 px-4 text-xs text-[#4B5563] whitespace-nowrap">
                      {voice.accent}
                    </td>
                    <td className="py-3 px-4 text-xs text-[#4B5563] whitespace-nowrap">
                      {voice.gender}
                    </td>
                    <td className="py-3 px-4 text-xs text-[#4B5563]">
                      {voice.style}
                    </td>
                    <td className="py-3 px-5 text-right whitespace-nowrap">
                      {isSelected ? (
                        <span className="text-xs font-medium text-[#15803D]">Selected</span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => onSelectVoice(voice.id)}
                          aria-label={`Use voice ${voice.id}`}
                          className="text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] cursor-pointer"
                        >
                          Use Voice
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Troubleshooting */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-[#111827]">Troubleshooting</h2>
        <div className="bg-white border border-[#E2E6EC] rounded-xl divide-y divide-[#E2E6EC]">
          {TROUBLESHOOTING.map((item) => (
            <div key={item.symptom} className="px-6 py-4 grid grid-cols-1 md:grid-cols-12 gap-2 md:gap-6">
              <p className="md:col-span-4 font-mono text-xs font-medium text-[#111827]">
                {item.symptom}
              </p>
              <p className="md:col-span-8 text-xs leading-relaxed text-[#4B5563]">
                {item.fix}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

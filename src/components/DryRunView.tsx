import { AlertCircle, Play, Square, Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import {
  KOKORO_VOICES,
  createDryRunTurn,
  type DryRunTurn,
  type MockPersona,
  type PipelineConfig,
  type VadTraceSummary,
} from '../lib/pipelineConfig';

interface DryRunViewProps {
  config: PipelineConfig;
  history: DryRunTurn[];
  onAddTurn: (turn: DryRunTurn) => void;
  onClearHistory: () => void;
  onChangePersona: (persona: MockPersona) => void;
}

const SAMPLE_PROMPTS = [
  { label: 'How Silero VAD works', text: 'How does hands-free Silero VAD detect my voice?' },
  { label: 'Sample rate check', text: 'What is the sample rate used by Whisper and Kokoro?' },
  { label: 'Offline weather test', text: 'What is the weather outside right now?' },
  { label: 'Set timer intent', text: 'Remind me to stretch in ten minutes.' },
];

function VadProbabilityChart({ trace }: { trace: VadTraceSummary }) {
  const width = 560;
  const height = 104;
  const padX = 8;
  const padY = 10;
  const usableW = width - padX * 2;
  const usableH = height - padY * 2;
  const gap = 3;
  const barW = Math.max(4, (usableW - gap * (trace.frames.length - 1)) / trace.frames.length);
  const startY = padY + (1 - trace.startThreshold) * usableH;
  const endY = padY + (1 - trace.endThreshold) * usableH;

  return (
    <div className="space-y-2">
      <div className="bg-[#FAFBFC] border border-[#E2E6EC] rounded-lg p-3">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto"
          role="img"
          aria-label={`Silero VAD 32 ms frame probability timeline showing ${trace.outcome === 'emitted' ? 'captured utterance with pre-roll and trailing silence' : 'rejected short noise burst'}`}
        >
          {/* Hysteresis threshold lines */}
          <line
            x1={padX}
            y1={startY}
            x2={width - padX}
            y2={startY}
            stroke="#1D4ED8"
            strokeWidth="1"
            strokeDasharray="4 3"
          />
          <line
            x1={padX}
            y1={endY}
            x2={width - padX}
            y2={endY}
            stroke="#64748B"
            strokeWidth="1"
            strokeDasharray="3 3"
          />

          {trace.frames.map((frame, i) => {
            const x = padX + i * (barW + gap);
            const h = Math.max(3, frame.prob * usableH);
            const y = padY + usableH - h;
            const fill =
              frame.state === 'speaking'
                ? '#1D4ED8'
                : frame.state === 'pre_roll'
                  ? '#60A5FA'
                  : frame.state === 'trailing_silence'
                    ? '#94A3B8'
                    : frame.state === 'ignored'
                      ? '#D97706'
                      : '#CBD5E1';
            return (
              <rect
                key={frame.index}
                x={x}
                y={y}
                width={barW}
                height={h}
                rx="2"
                fill={fill}
              />
            );
          })}
        </svg>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#6B7280] tabular-nums">
        <span>
          Start {trace.startThreshold.toFixed(2)} · End {trace.endThreshold.toFixed(2)} · 32 ms frames
        </span>
        {trace.outcome === 'emitted' ? (
          <span>
            Pre-roll {trace.preRollMs} ms · Speech {trace.speechMs} ms · Silence tail {trace.silenceTailMs} ms
          </span>
        ) : (
          <span className="text-[#B45309] font-medium">
            Rejected noise burst ({trace.speechMs} ms)
          </span>
        )}
      </div>
    </div>
  );
}

export function DryRunView({
  config,
  history,
  onAddTurn,
  onClearHistory,
  onChangePersona,
}: DryRunViewProps) {
  const [inputText, setInputText] = useState(SAMPLE_PROMPTS[0].text);
  const [validationError, setValidationError] = useState('');
  const [activeTurnId, setActiveTurnId] = useState<string | null>(history[0]?.id ?? null);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [speechNotice, setSpeechNotice] = useState('');

  const activeTurn = history.find((t) => t.id === activeTurnId) ?? history[0] ?? null;
  const activeVoice = KOKORO_VOICES.find((v) => v.id === config.voice) ?? KOKORO_VOICES[0];

  useEffect(() => {
    return () => {
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const stopSpeech = () => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingId(null);
  };

  const handleRun = (simulateError?: 'missing_mic' | 'offline_weights' | 'short_noise') => {
    setSpeechNotice('');
    if (!simulateError && !inputText.trim()) {
      setValidationError('Enter a spoken phrase to run through the voice bridge.');
      return;
    }
    setValidationError('');
    const nextTurn = createDryRunTurn(inputText, config, history.length + 1, { simulateError });
    onAddTurn(nextTurn);
    setActiveTurnId(nextTurn.id);
  };

  const handleSpeakPreview = (turn: DryRunTurn) => {
    if (speakingId === turn.id) {
      stopSpeech();
      return;
    }
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      setSpeechNotice('Browser speech preview is unavailable in this environment. Run tts_kokoro.py locally for neural audio.');
      return;
    }
    stopSpeech();
    setSpeechNotice('');
    const utterance = new SpeechSynthesisUtterance(turn.response);
    utterance.rate = turn.speed;
    utterance.onend = () => setSpeakingId(null);
    utterance.onerror = () => {
      setSpeakingId(null);
      setSpeechNotice('Could not play browser preview audio. Use tts_kokoro.py locally for Kokoro-82M playback.');
    };
    setSpeakingId(turn.id);
    window.speechSynthesis.speak(utterance);
  };

  return (
    <div className="space-y-6">
      <div className="space-y-1">
        <h1 className="text-2xl font-bold tracking-[-0.02em] text-[#111827]">
          Hands-Free Dry Run
        </h1>
        <p className="text-sm text-[#4B5563]">
          Step through Silero VAD auto-triggering, Whisper STT, Mock LLM, and Kokoro-82M synthesis locally with zero network calls.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Input Controls */}
        <section className="lg:col-span-5 bg-white border border-[#E2E6EC] rounded-xl p-6 space-y-5 flex flex-col justify-between">
          <div className="space-y-5">
            <div className="space-y-1">
              <h2 className="text-base font-semibold text-[#111827]">Simulated Spoken Input</h2>
              <p className="text-xs text-[#6B7280]">
                {config.triggerMode === 'vad'
                  ? `${config.vadEngine} VAD (${config.vadThreshold.toFixed(2)}/${config.vadEndThreshold.toFixed(2)})`
                  : 'Push-to-talk'}{' '}
                · {config.sttModel} · {activeVoice.id} · {config.speed.toFixed(1)}x
              </p>
            </div>

            <div className="space-y-2">
              <label htmlFor="dryrun-input" className="block text-xs font-medium text-[#374151]">
                Spoken phrase
              </label>
              <textarea
                id="dryrun-input"
                rows={3}
                value={inputText}
                onChange={(e) => {
                  setInputText(e.target.value);
                  if (validationError) setValidationError('');
                }}
                placeholder="Type what you would say into the microphone..."
                className="w-full px-3.5 py-2.5 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] placeholder:text-[#6B7280] focus:border-[#1D4ED8] focus:ring-1 focus:ring-[#1D4ED8] resize-y"
              />
              {validationError && (
                <p role="alert" className="flex items-center gap-1.5 text-xs font-medium text-[#B91C1C]">
                  <AlertCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{validationError}</span>
                </p>
              )}
            </div>

            <div className="space-y-2">
              <p className="text-xs font-medium text-[#374151]">Quick phrases</p>
              <div className="flex flex-wrap gap-2">
                {SAMPLE_PROMPTS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => {
                      setInputText(preset.text);
                      setValidationError('');
                    }}
                    className="px-2.5 py-1.5 text-xs font-medium text-[#374151] bg-[#F7F8FA] border border-[#E2E6EC] hover:bg-[#EFF6FF] hover:text-[#1D4ED8] hover:border-[#BFDBFE] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="dryrun-persona" className="block text-xs font-medium text-[#374151]">
                Mock LLM response mode
              </label>
              <select
                id="dryrun-persona"
                value={config.persona}
                onChange={(e) => onChangePersona(e.target.value as MockPersona)}
                className="w-full h-10 px-3 text-sm bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                <option value="concise">concise — Friendly offline replies</option>
                <option value="technical">technical — Adds turn completion note</option>
                <option value="echo">echo — Repeats transcript verbatim</option>
              </select>
            </div>
          </div>

          <div className="space-y-3 pt-2">
            <button
              type="button"
              onClick={() => handleRun()}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors duration-150 cursor-pointer"
            >
              <Play className="w-4 h-4" aria-hidden="true" />
              <span>Run Pipeline</span>
            </button>

            <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-[#E2E6EC]">
              <span className="text-xs text-[#6B7280]">Edge cases:</span>
              <button
                type="button"
                onClick={() => handleRun('short_noise')}
                className="text-xs font-medium text-[#B45309] hover:text-[#92400E] cursor-pointer"
              >
                Short click / noise
              </button>
              <span aria-hidden="true" className="text-[#CBD2DC]">·</span>
              <button
                type="button"
                onClick={() => handleRun('missing_mic')}
                className="text-xs font-medium text-[#B45309] hover:text-[#92400E] cursor-pointer"
              >
                Missing mic
              </button>
              <span aria-hidden="true" className="text-[#CBD2DC]">·</span>
              <button
                type="button"
                onClick={() => handleRun('offline_weights')}
                className="text-xs font-medium text-[#B45309] hover:text-[#92400E] cursor-pointer"
              >
                Offline weights
              </button>
            </div>
          </div>
        </section>

        {/* Execution Trace */}
        <section className="lg:col-span-7 bg-white border border-[#E2E6EC] rounded-xl p-6 space-y-5 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-[#111827]">Execution Trace</h2>
            {activeTurn && (
              <span className="text-xs text-[#6B7280] font-mono tabular-nums">
                {activeTurn.timestamp} ·{' '}
                {activeTurn.isError
                  ? activeTurn.errorStage === 'VAD'
                    ? 'Noise ignored'
                    : `Error in ${activeTurn.errorStage}`
                  : 'Completed'}
              </span>
            )}
          </div>

          {!activeTurn ? (
            <div className="py-16 text-center space-y-2 border-t border-[#E2E6EC] my-auto">
              <p className="text-sm font-medium text-[#374151]">No dry run yet</p>
              <p className="text-xs text-[#6B7280] max-w-sm mx-auto">
                Click Run Pipeline to inspect the Silero VAD trigger timeline, Whisper transcript, mocked LLM reply, and Kokoro-82M chunking plan.
              </p>
            </div>
          ) : activeTurn.isError ? (
            <div className="border-t border-[#E2E6EC] pt-5 space-y-4">
              {activeTurn.vadTrace && <VadProbabilityChart trace={activeTurn.vadTrace} />}
              <div
                className={`p-4 rounded-lg space-y-1.5 border ${
                  activeTurn.errorStage === 'VAD'
                    ? 'bg-[#FFFBEB] border-[#FDE68A]'
                    : 'bg-[#FEF2F2] border-[#FECACA]'
                }`}
              >
                <p
                  className={`text-xs font-semibold ${
                    activeTurn.errorStage === 'VAD' ? 'text-[#B45309]' : 'text-[#B91C1C]'
                  }`}
                >
                  {activeTurn.errorStage === 'VAD'
                    ? 'Silero VAD Rejected Transient Noise'
                    : `${activeTurn.errorStage} Stage Raised Exception`}
                </p>
                <p
                  className={`font-mono text-xs leading-relaxed ${
                    activeTurn.errorStage === 'VAD' ? 'text-[#78350F]' : 'text-[#7F1D1D]'
                  }`}
                >
                  {activeTurn.errorMessage}
                </p>
              </div>
              <p className="text-xs text-[#4B5563]">
                {activeTurn.errorStage === 'VAD'
                  ? 'Short clicks, coughs, and key presses stay below min_speech_duration and never trigger unnecessary Whisper transcription.'
                  : 'The Python wrapper raises typed exceptions (VADError, AudioInputError, ModelLoadError, SynthesisError) so callers can recover cleanly.'}
              </p>
            </div>
          ) : (
            <div className="divide-y divide-[#E2E6EC] border-t border-[#E2E6EC]">
              {/* Stage 0: Silero VAD */}
              {activeTurn.vadTrace && (
                <div className="py-4 space-y-2.5">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h3 className="text-sm font-semibold text-[#111827]">00. Silero VAD Gate</h3>
                    <span className="font-mono text-xs text-[#6B7280] tabular-nums">
                      {activeTurn.vadEngine} · emitted {activeTurn.vadTrace.totalMs} ms PCM
                    </span>
                  </div>
                  <VadProbabilityChart trace={activeTurn.vadTrace} />
                </div>
              )}

              {/* Stage 1 */}
              <div className="py-4 space-y-1.5">
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-[#111827]">01. STT Transcription</h3>
                  <span className="font-mono text-xs text-[#6B7280] tabular-nums">
                    {activeTurn.sttModel} · est. {activeTurn.estimatedSttSec.toFixed(2)}s
                  </span>
                </div>
                <p className="text-sm text-[#1F2937]">{activeTurn.transcript}</p>
                <p className="font-mono text-[11px] text-[#6B7280]">
                  WhisperSTT.transcribe_pcm(utterance) → {activeTurn.computeType}
                </p>
              </div>

              {/* Stage 2 */}
              <div className="py-4 space-y-1.5">
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-[#111827]">02. Mock Local LLM</h3>
                  <span className="font-mono text-xs text-[#6B7280] tabular-nums">
                    {activeTurn.persona} · est. {activeTurn.estimatedLlmSec.toFixed(2)}s
                  </span>
                </div>
                <p className="text-sm text-[#1F2937] leading-relaxed">{activeTurn.response}</p>
                <p className="font-mono text-[11px] text-[#6B7280]">
                  MockLocalLLM.generate(transcript, history)
                </p>
              </div>

              {/* Stage 3 */}
              <div className="py-4 space-y-3">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-[#111827]">03. Kokoro-82M Synthesis</h3>
                  <span className="font-mono text-xs text-[#6B7280] tabular-nums">
                    {activeTurn.voice} · {activeTurn.chunks.length} chunk{activeTurn.chunks.length === 1 ? '' : 's'} · est. {activeTurn.estimatedAudioSec.toFixed(2)}s audio
                  </span>
                </div>
                <div className="space-y-1.5">
                  {activeTurn.chunks.map((chunk, i) => (
                    <div key={i} className="text-xs text-[#4B5563] font-mono bg-[#F7F8FA] px-3 py-2 rounded-md">
                      Chunk {i + 1}: {chunk}
                    </div>
                  ))}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                  <button
                    type="button"
                    onClick={() => handleSpeakPreview(activeTurn)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#1D4ED8] bg-[#EFF6FF] hover:bg-[#DBEAFE] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {speakingId === activeTurn.id ? (
                      <>
                        <Square className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Stop Preview</span>
                      </>
                    ) : (
                      <>
                        <Play className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Play Browser Preview</span>
                      </>
                    )}
                  </button>
                  <span className="text-[11px] text-[#6B7280]">
                    Mic pauses during playback to prevent speaker echo triggers
                  </span>
                </div>
                {speechNotice && (
                  <p className="text-xs text-[#B45309]">{speechNotice}</p>
                )}
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Turn History */}
      <section className="bg-white border border-[#E2E6EC] rounded-xl overflow-hidden">
        <div className="flex items-center justify-between gap-4 px-5 py-3.5 border-b border-[#E2E6EC]">
          <h2 className="text-sm font-semibold text-[#111827]">
            Dry Run History ({history.length})
          </h2>
          {history.length > 0 && (
            <button
              type="button"
              onClick={() => {
                stopSpeech();
                onClearHistory();
                setActiveTurnId(null);
              }}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#4B5563] hover:text-[#B91C1C] cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Clear History</span>
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <div className="px-5 py-8 text-center text-xs text-[#6B7280]">
            Completed runs are saved locally in your browser so you can compare VAD thresholds, models, and personas.
          </div>
        ) : (
          <div className="divide-y divide-[#E2E6EC]">
            {history.map((turn) => {
              const selected = activeTurn?.id === turn.id;
              return (
                <button
                  key={turn.id}
                  type="button"
                  onClick={() => setActiveTurnId(turn.id)}
                  className={`w-full text-left px-5 py-3 flex flex-wrap items-center justify-between gap-3 transition-colors duration-100 cursor-pointer ${
                    selected ? 'bg-[#EFF6FF]' : 'bg-white hover:bg-[#F7F8FA]'
                  }`}
                >
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <p className="text-sm font-medium text-[#111827] truncate">
                      {turn.isError
                        ? turn.errorStage === 'VAD'
                          ? 'Silero VAD rejected short noise'
                          : `${turn.errorStage} error test`
                        : turn.transcript}
                    </p>
                    <p className="text-xs text-[#6B7280] truncate">
                      {turn.isError ? turn.errorMessage : turn.response}
                    </p>
                  </div>
                  <span className="font-mono text-xs text-[#6B7280] whitespace-nowrap tabular-nums">
                    {turn.sttModel} · {turn.voice} · {turn.timestamp}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}

import {
  ArrowRight,
  Hand,
  Mic,
  MicOff,
  Phone,
  PhoneOff,
  Play,
  Trash2,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  DUPLEX_SAMPLE_PHRASES,
  buildPartialTranscriptSteps,
  buildStreamingAssistantChunks,
  createInterruptState,
  formatCallDuration,
  getDuplexStateLabel,
  observeInterruptFrame,
  resetInterruptForTurn,
  type DuplexCallState,
  type InterruptState,
  type TranscriptEntry,
} from '../lib/duplexEngine';
import {
  KOKORO_VOICES,
  WHISPER_MODELS,
  buildDuplexCommand,
  clampPartialChunkSeconds,
  clampSilenceDuration,
  clampSpeed,
  clampVadEndThreshold,
  clampVadThreshold,
  type ComputeDevice,
  type ComputeType,
  type PipelineConfig,
  type WhisperModel,
} from '../lib/pipelineConfig';
import { CopyButton } from './CopyButton';

interface VoiceCallViewProps {
  config: PipelineConfig;
  onChangeConfig: (next: PipelineConfig) => void;
  onOpenFile: (path: string) => void;
}

function nowTimestamp(): string {
  return new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function VoiceCallView({
  config,
  onChangeConfig,
  onOpenFile,
}: VoiceCallViewProps) {
  const [callActive, setCallActive] = useState(false);
  const [callState, setCallState] = useState<DuplexCallState>('idle');
  const [micMuted, setMicMuted] = useState(false);
  const [audioSource, setAudioSource] = useState<'none' | 'live_mic' | 'simulated'>('none');
  const [micNote, setMicNote] = useState<string | null>(null);
  const [durationSec, setDurationSec] = useState(0);
  const [selectedPhraseIdx, setSelectedPhraseIdx] = useState(0);
  const [speakPreview, setSpeakPreview] = useState(false);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [interrupts, setInterrupts] = useState<InterruptState>(createInterruptState);
  const [turnCount, setTurnCount] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const callStateRef = useRef<DuplexCallState>('idle');
  const callActiveRef = useRef(false);
  const micMutedRef = useRef(false);
  const turnCountRef = useRef(0);
  const interruptsRef = useRef<InterruptState>(createInterruptState());
  const configRef = useRef(config);
  const speakPreviewRef = useRef(speakPreview);

  const timersRef = useRef<number[]>([]);
  const durationTimerRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const wavePhaseRef = useRef(0);
  const activeAssistantEntryIdRef = useRef<string | null>(null);
  const activeUserEntryIdRef = useRef<string | null>(null);
  const turnCancelledRef = useRef(false);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    callStateRef.current = callState;
  }, [callState]);

  useEffect(() => {
    callActiveRef.current = callActive;
  }, [callActive]);

  useEffect(() => {
    micMutedRef.current = micMuted;
  }, [micMuted]);

  useEffect(() => {
    configRef.current = config;
  }, [config]);

  useEffect(() => {
    speakPreviewRef.current = speakPreview;
  }, [speakPreview]);

  useEffect(() => {
    interruptsRef.current = interrupts;
  }, [interrupts]);

  useEffect(() => {
    turnCountRef.current = turnCount;
  }, [turnCount]);

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [transcript]);

  const clearTurnTimers = useCallback(() => {
    for (const id of timersRef.current) {
      window.clearTimeout(id);
    }
    timersRef.current = [];
  }, []);

  const schedule = useCallback((fn: () => void, delayMs: number) => {
    const id = window.setTimeout(() => {
      timersRef.current = timersRef.current.filter((item) => item !== id);
      fn();
    }, delayMs);
    timersRef.current.push(id);
  }, []);

  const stopSpeechSynthesis = useCallback(() => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore browser speech synthesis cancellation errors.
      }
    }
  }, []);

  const releaseMicrophone = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {
        // Ignore close errors if context was already closed.
      });
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
  }, []);

  const triggerInterrupt = useCallback(
    (source: 'manual' | 'vad' = 'manual') => {
      if (!callActiveRef.current) return;
      if (callStateRef.current !== 'speaking' && callStateRef.current !== 'thinking') return;

      turnCancelledRef.current = true;
      clearTurnTimers();
      stopSpeechSynthesis();

      const nextInterrupts =
        source === 'manual'
          ? {
              streak: 0,
              triggered: true,
              totalInterrupts: interruptsRef.current.totalInterrupts + 1,
            }
          : interruptsRef.current;

      interruptsRef.current = nextInterrupts;
      setInterrupts(nextInterrupts);

      const activeAssistantId = activeAssistantEntryIdRef.current;
      if (activeAssistantId) {
        setTranscript((prev) =>
          prev.map((entry) =>
            entry.id === activeAssistantId ? { ...entry, wasInterrupted: true } : entry,
          ),
        );
        activeAssistantEntryIdRef.current = null;
      }

      setTranscript((prev) => [
        ...prev,
        {
          id: `sys-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          role: 'system',
          text:
            source === 'vad'
              ? 'Interrupted by voice activity — playback queue drained'
              : 'Interrupted by user — playback queue drained',
          timestamp: nowTimestamp(),
        },
      ]);

      setCallState('interrupted');
      schedule(() => {
        if (!callActiveRef.current) return;
        const reset = resetInterruptForTurn(interruptsRef.current);
        interruptsRef.current = reset;
        setInterrupts(reset);
        setCallState('listening');
      }, 950);
    },
    [clearTurnTimers, schedule, stopSpeechSynthesis],
  );

  const handleStartCall = async () => {
    clearTurnTimers();
    stopSpeechSynthesis();
    turnCancelledRef.current = false;
    setDurationSec(0);
    setMicMuted(false);
    setMicNote(null);
    const freshInterrupts = createInterruptState();
    interruptsRef.current = freshInterrupts;
    setInterrupts(freshInterrupts);
    setCallActive(true);
    setCallState('listening');

    if (durationTimerRef.current !== null) {
      window.clearInterval(durationTimerRef.current);
    }
    durationTimerRef.current = window.setInterval(() => {
      setDurationSec((s) => s + 1);
    }, 1000);

    // Attempt local microphone access for live waveform visualization; fall back cleanly.
    if (
      typeof navigator !== 'undefined' &&
      navigator.mediaDevices &&
      typeof navigator.mediaDevices.getUserMedia === 'function'
    ) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
        if (!callActiveRef.current) {
          for (const track of stream.getTracks()) track.stop();
          return;
        }
        streamRef.current = stream;
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (AudioCtx) {
          const ctx = new AudioCtx();
          const source = ctx.createMediaStreamSource(stream);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 256;
          analyser.smoothingTimeConstant = 0.72;
          source.connect(analyser);
          audioCtxRef.current = ctx;
          analyserRef.current = analyser;
        }
        setAudioSource('live_mic');
        setMicNote('Local browser mic active for waveform preview.');
      } catch {
        setAudioSource('simulated');
        setMicNote('Microphone unavailable — using simulated duplex audio preview.');
      }
    } else {
      setAudioSource('simulated');
      setMicNote('Using simulated duplex audio preview.');
    }
  };

  const handleEndCall = useCallback(() => {
    turnCancelledRef.current = true;
    clearTurnTimers();
    stopSpeechSynthesis();
    releaseMicrophone();
    if (durationTimerRef.current !== null) {
      window.clearInterval(durationTimerRef.current);
      durationTimerRef.current = null;
    }
    activeAssistantEntryIdRef.current = null;
    activeUserEntryIdRef.current = null;
    setCallActive(false);
    setCallState('idle');
    setAudioSource('none');
    setMicMuted(false);
  }, [clearTurnTimers, releaseMicrophone, stopSpeechSynthesis]);

  const handleToggleMute = () => {
    setMicMuted((prev) => {
      const next = !prev;
      if (streamRef.current) {
        for (const track of streamRef.current.getAudioTracks()) {
          track.enabled = !next;
        }
      }
      return next;
    });
  };

  const handleSimulateSpeech = () => {
    if (!callActiveRef.current || micMutedRef.current) return;

    // Interrupt immediately if assistant is currently speaking or thinking.
    if (callStateRef.current === 'speaking' || callStateRef.current === 'thinking') {
      triggerInterrupt('manual');
    }

    clearTurnTimers();
    stopSpeechSynthesis();
    turnCancelledRef.current = false;

    const reset = resetInterruptForTurn(interruptsRef.current);
    interruptsRef.current = reset;
    setInterrupts(reset);

    const phrase = DUPLEX_SAMPLE_PHRASES[selectedPhraseIdx]?.text ?? DUPLEX_SAMPLE_PHRASES[0].text;
    const partials = buildPartialTranscriptSteps(phrase);
    const nextTurn = turnCountRef.current + 1;
    turnCountRef.current = nextTurn;
    setTurnCount(nextTurn);

    const userId = `user-${Date.now()}-${nextTurn}`;
    activeUserEntryIdRef.current = userId;
    setCallState('user_speaking');

    setTranscript((prev) => [
      ...prev,
      {
        id: userId,
        role: 'user',
        text: partials[0] ?? phrase,
        timestamp: nowTimestamp(),
        isPartial: true,
      },
    ]);

    const chunkIntervalMs = Math.max(320, Math.round(configRef.current.partialChunkSeconds * 550));
    partials.forEach((stepText, idx) => {
      if (idx === 0) return;
      schedule(() => {
        if (!callActiveRef.current || turnCancelledRef.current) return;
        setTranscript((prev) =>
          prev.map((entry) =>
            entry.id === userId ? { ...entry, text: stepText, isPartial: idx < partials.length - 1 } : entry,
          ),
        );
      }, idx * chunkIntervalMs);
    });

    const finalizeAtMs = Math.max(chunkIntervalMs, (partials.length - 1) * chunkIntervalMs) + 260;

    schedule(() => {
      if (!callActiveRef.current || turnCancelledRef.current) return;
      setTranscript((prev) =>
        prev.map((entry) => (entry.id === userId ? { ...entry, text: phrase, isPartial: false } : entry)),
      );
      activeUserEntryIdRef.current = null;
      setCallState('thinking');
    }, finalizeAtMs);

    const chunks = buildStreamingAssistantChunks(phrase, configRef.current.persona, nextTurn);
    const speakStartMs = finalizeAtMs + 520;

    schedule(() => {
      if (!callActiveRef.current || turnCancelledRef.current) return;
      const assistantId = `assistant-${Date.now()}-${nextTurn}`;
      activeAssistantEntryIdRef.current = assistantId;
      setCallState('speaking');

      setTranscript((prev) => [
        ...prev,
        {
          id: assistantId,
          role: 'assistant',
          text: chunks[0] ?? '',
          voice: configRef.current.voice,
          timestamp: nowTimestamp(),
        },
      ]);

      if (
        speakPreviewRef.current &&
        typeof window !== 'undefined' &&
        'speechSynthesis' in window
      ) {
        try {
          const utterance = new SpeechSynthesisUtterance(chunks.join(' '));
          utterance.rate = Math.min(2, Math.max(0.5, configRef.current.speed));
          window.speechSynthesis.speak(utterance);
        } catch {
          // Ignore synthesis errors in restricted environments.
        }
      }

      const chunkSpacingMs = Math.max(1050, Math.round(1600 / Math.max(0.5, configRef.current.speed)));
      chunks.forEach((chunk, idx) => {
        if (idx === 0) return;
        schedule(() => {
          if (!callActiveRef.current || turnCancelledRef.current) return;
          setTranscript((prev) =>
            prev.map((entry) =>
              entry.id === assistantId
                ? { ...entry, text: chunks.slice(0, idx + 1).join(' ') }
                : entry,
            ),
          );
        }, idx * chunkSpacingMs);
      });

      const finishMs = chunks.length * chunkSpacingMs + 300;
      schedule(() => {
        if (!callActiveRef.current || turnCancelledRef.current) return;
        activeAssistantEntryIdRef.current = null;
        setCallState('listening');
      }, finishMs);
    }, speakStartMs);
  };

  // Cleanup everything on unmount
  useEffect(() => {
    return () => {
      turnCancelledRef.current = true;
      clearTurnTimers();
      stopSpeechSynthesis();
      releaseMicrophone();
      if (durationTimerRef.current !== null) {
        window.clearInterval(durationTimerRef.current);
      }
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
      }
    };
  }, [clearTurnTimers, releaseMicrophone, stopSpeechSynthesis]);

  // Dual-channel waveform canvas renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const freqData = new Uint8Array(64);
    let lastVadCheck = 0;

    const drawFrame = (ts: number) => {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.max(240, Math.round(rect.width * dpr));
      const targetH = Math.max(120, Math.round(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const w = canvas.width;
      const h = canvas.height;
      const midY = h / 2;
      const state = callStateRef.current;
      const muted = micMutedRef.current;
      const active = callActiveRef.current;

      ctx.clearRect(0, 0, w, h);

      // Subtle horizontal center baseline and upper/lower guides
      ctx.strokeStyle = '#E2E6EC';
      ctx.lineWidth = Math.max(1, dpr);
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(w, midY);
      ctx.stroke();

      ctx.strokeStyle = '#F1F4F8';
      ctx.beginPath();
      ctx.moveTo(0, h * 0.25);
      ctx.lineTo(w, h * 0.25);
      ctx.moveTo(0, h * 0.75);
      ctx.lineTo(w, h * 0.75);
      ctx.stroke();

      if (!prefersReducedMotion) {
        wavePhaseRef.current += active ? 0.085 : 0.025;
      }
      const phase = wavePhaseRef.current;

      // Sample real mic amplitude when available
      let liveMicLevel = 0;
      if (active && !muted && analyserRef.current) {
        analyserRef.current.getByteTimeDomainData(freqData);
        let sumSq = 0;
        for (let i = 0; i < freqData.length; i += 1) {
          const norm = (freqData[i] - 128) / 128;
          sumSq += norm * norm;
        }
        liveMicLevel = Math.min(1, Math.sqrt(sumSq / freqData.length) * 3.8);

        // Drive live barge-in interrupt check at ~32ms intervals when speaking with a real mic
        if (state === 'speaking' && ts - lastVadCheck >= 32) {
          lastVadCheck = ts;
          const approxSpeechProb = Math.min(0.99, Math.max(0.02, liveMicLevel * 1.4));
          const updated = observeInterruptFrame(interruptsRef.current, approxSpeechProb, true, {
            enabled: configRef.current.bargeInEnabled,
            threshold: configRef.current.bargeInThreshold,
            minFrames: configRef.current.bargeInMinFrames,
          });
          interruptsRef.current = updated;
          if (updated.triggered) {
            triggerInterrupt('vad');
          }
        }
      }

      const barCount = 56;
      const paddingX = 16 * dpr;
      const usableW = Math.max(100, w - paddingX * 2);
      const step = usableW / barCount;
      const barW = Math.max(2 * dpr, step * 0.44);

      for (let i = 0; i < barCount; i += 1) {
        const t = i / (barCount - 1);
        const envelope = Math.sin(t * Math.PI);
        const x = paddingX + i * step + (step - barW) / 2;

        // Channel 1: Microphone (top half, acoustic cobalt #1D4ED8)
        let micAmp = 0.04;
        if (active && !muted) {
          if (state === 'user_speaking' || state === 'interrupted') {
            micAmp = 0.25 + 0.65 * envelope * Math.abs(Math.sin(phase * 1.8 + i * 0.38));
          } else if (analyserRef.current && liveMicLevel > 0.03) {
            const sampleBias = Math.abs((freqData[i % freqData.length] - 128) / 128);
            micAmp = 0.08 + Math.min(0.85, (liveMicLevel + sampleBias * 0.6) * envelope);
          } else {
            micAmp = 0.05 + 0.05 * envelope * Math.abs(Math.sin(phase + i * 0.22));
          }
        }
        const micBarH = Math.max(3 * dpr, micAmp * (h * 0.38));
        ctx.fillStyle = state === 'interrupted' ? '#B91C1C' : muted ? '#CBD2DC' : '#1D4ED8';
        ctx.beginPath();
        ctx.roundRect(x, midY - micBarH - 2 * dpr, barW, micBarH, 2 * dpr);
        ctx.fill();

        // Channel 2: Kokoro-82M TTS Output (bottom half, teal #0F766E)
        let ttsAmp = 0.04;
        if (state === 'speaking') {
          ttsAmp = 0.2 + 0.7 * envelope * Math.abs(Math.sin(phase * 1.45 - i * 0.31 + Math.cos(phase * 0.6 + i * 0.14)));
        } else if (state === 'thinking') {
          ttsAmp = 0.08 + 0.14 * envelope * Math.abs(Math.sin(phase * 0.9 + i * 0.25));
        }
        const ttsBarH = Math.max(3 * dpr, ttsAmp * (h * 0.38));
        ctx.fillStyle = state === 'speaking' ? '#0F766E' : state === 'thinking' ? '#5EEAD4' : '#CBD2DC';
        ctx.beginPath();
        ctx.roundRect(x, midY + 2 * dpr, barW, ttsBarH, 2 * dpr);
        ctx.fill();
      }

      if (!prefersReducedMotion) {
        rafRef.current = window.requestAnimationFrame(drawFrame);
      }
    };

    rafRef.current = window.requestAnimationFrame(drawFrame);
    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [triggerInterrupt]);

  const update = <K extends keyof PipelineConfig>(key: K, value: PipelineConfig[K]) => {
    onChangeConfig({ ...config, [key]: value });
  };

  const duplexCmd = buildDuplexCommand(config);
  const canInterrupt = callActive && (callState === 'speaking' || callState === 'thinking');
  const activeVoice = KOKORO_VOICES.find((v) => v.id === config.voice) ?? KOKORO_VOICES[0];
  const stateLabel = getDuplexStateLabel(callState);

  return (
    <div className="space-y-6">
      <div className="space-y-1.5">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-[-0.02em] text-[#111827]">
          Full-Duplex Voice Call
        </h1>
        <p className="text-sm text-[#4B5563] max-w-2xl">
          Continuous Silero VAD monitoring with incremental Whisper chunking, interruptible Kokoro-82M playback, and live barge-in detection.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Call Stage + Streaming Transcript */}
        <section className="lg:col-span-8 flex flex-col gap-5">
          <div className="bg-white border border-[#E2E6EC] rounded-xl p-5 sm:p-6 space-y-5">
            {/* Call status header */}
            <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[#E2E6EC]">
              <div className="space-y-0.5">
                <p
                  data-testid="duplex-call-state"
                  className={`text-base font-semibold ${
                    callState === 'interrupted'
                      ? 'text-[#B91C1C]'
                      : callState === 'speaking'
                        ? 'text-[#0F766E]'
                        : callState === 'user_speaking'
                          ? 'text-[#1D4ED8]'
                          : 'text-[#111827]'
                  }`}
                >
                  {stateLabel}
                </p>
                <p className="text-xs text-[#6B7280] tabular-nums">
                  {audioSource === 'live_mic'
                    ? 'Live Mic'
                    : audioSource === 'simulated'
                      ? 'Simulated Audio'
                      : 'Audio Inactive'}
                  {' · '}
                  {config.sttModel}
                  {' · '}
                  {activeVoice.id}
                </p>
              </div>

              <div className="flex items-center gap-5 text-xs text-[#4B5563] tabular-nums">
                <div>
                  <span className="text-[#6B7280]">Duration </span>
                  <span data-testid="duplex-duration" className="font-mono font-semibold text-[#111827]">
                    {formatCallDuration(durationSec)}
                  </span>
                </div>
                <div>
                  <span className="text-[#6B7280]">Interrupts </span>
                  <span data-testid="duplex-interrupt-count" className="font-mono font-semibold text-[#111827]">
                    {interrupts.totalInterrupts}
                  </span>
                </div>
              </div>
            </div>

            {/* Dual-channel waveform */}
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-3 text-xs text-[#6B7280]">
                <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                  <span className="inline-block w-2.5 h-2.5 rounded-xs bg-[#1D4ED8] shrink-0" aria-hidden="true" />
                  <span>
                    <span className="sm:hidden">Mic · 16 kHz</span>
                    <span className="hidden sm:inline">Microphone in · 16 kHz Silero VAD</span>
                  </span>
                </span>
                <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                  <span className="inline-block w-2.5 h-2.5 rounded-xs bg-[#0F766E] shrink-0" aria-hidden="true" />
                  <span>
                    <span className="sm:hidden">Kokoro · 24 kHz</span>
                    <span className="hidden sm:inline">Kokoro TTS out · 24 kHz</span>
                  </span>
                </span>
              </div>
              <div className="rounded-lg border border-[#E2E6EC] bg-[#F7F8FA] p-2">
                <canvas
                  ref={canvasRef}
                  data-testid="duplex-waveform"
                  aria-label="Dual-channel waveform showing microphone input and Kokoro TTS output"
                  className="w-full h-40 block"
                />
              </div>
              {micNote && <p className="text-xs text-[#6B7280]">{micNote}</p>}
            </div>

            {/* Call Controls */}
            <div className="flex flex-wrap items-center gap-2.5 pt-1">
              {!callActive ? (
                <button
                  type="button"
                  onClick={handleStartCall}
                  className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Phone className="w-4 h-4" aria-hidden="true" />
                  <span>Start Call</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleEndCall}
                  className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-[#B91C1C] hover:bg-[#991B1B] rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <PhoneOff className="w-4 h-4" aria-hidden="true" />
                  <span>End Call</span>
                </button>
              )}

              <button
                type="button"
                disabled={!callActive}
                onClick={handleToggleMute}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-sm font-medium text-[#111827] bg-white border border-[#E2E6EC] hover:bg-[#F1F4F8] disabled:opacity-45 disabled:cursor-not-allowed rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                {micMuted ? (
                  <>
                    <MicOff className="w-4 h-4 text-[#B91C1C]" aria-hidden="true" />
                    <span>Unmute Mic</span>
                  </>
                ) : (
                  <>
                    <Mic className="w-4 h-4" aria-hidden="true" />
                    <span>Mute Mic</span>
                  </>
                )}
              </button>

              <button
                type="button"
                disabled={!canInterrupt}
                onClick={() => triggerInterrupt('manual')}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-sm font-medium text-[#111827] bg-white border border-[#E2E6EC] hover:bg-[#F1F4F8] disabled:opacity-45 disabled:cursor-not-allowed rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Hand className="w-4 h-4" aria-hidden="true" />
                <span>Interrupt Now</span>
              </button>
            </div>

            {/* Simulated turn trigger bar */}
            <div className="border-t border-[#E2E6EC] pt-4 flex flex-col sm:flex-row sm:items-center gap-3">
              <label htmlFor="duplex-phrase" className="sr-only">
                Sample spoken phrase
              </label>
              <select
                id="duplex-phrase"
                value={selectedPhraseIdx}
                onChange={(e) => setSelectedPhraseIdx(Number(e.target.value))}
                className="flex-1 h-9 px-3 text-xs bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
              >
                {DUPLEX_SAMPLE_PHRASES.map((phrase, idx) => (
                  <option key={phrase.label} value={idx}>
                    {phrase.label} — &ldquo;{phrase.text}&rdquo;
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={!callActive || micMuted}
                onClick={handleSimulateSpeech}
                className="inline-flex items-center justify-center gap-1.5 px-3.5 h-9 text-xs font-medium text-[#1D4ED8] bg-[#EFF6FF] hover:bg-[#DBEAFE] disabled:opacity-45 disabled:cursor-not-allowed rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Simulate Speech</span>
              </button>
            </div>

            <label className="inline-flex items-center gap-2 text-xs text-[#4B5563] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={speakPreview}
                onChange={(e) => setSpeakPreview(e.target.checked)}
                className="w-3.5 h-3.5 rounded accent-[#1D4ED8]"
              />
              <span>Preview replies aloud with local browser speech synthesis</span>
            </label>
          </div>

          {/* Streaming transcript feed */}
          <div className="bg-white border border-[#E2E6EC] rounded-xl flex-1 flex flex-col min-h-[260px]">
            <div className="px-5 py-3.5 border-b border-[#E2E6EC] flex items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-[#111827]">Live Transcript</h2>
              {transcript.length > 0 && (
                <button
                  type="button"
                  onClick={() => setTranscript([])}
                  className="inline-flex items-center gap-1 text-xs text-[#6B7280] hover:text-[#111827] cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Clear</span>
                </button>
              )}
            </div>

            <div className="p-5 flex-1 overflow-y-auto space-y-3 max-h-[340px]" aria-live="polite">
              {transcript.length === 0 ? (
                <p className="text-sm text-[#6B7280]">
                  Start a call and click Simulate Speech to preview incremental Whisper transcripts, streaming replies, and barge-in interruption.
                </p>
              ) : (
                transcript.map((entry) => {
                  if (entry.role === 'system') {
                    return (
                      <div
                        key={entry.id}
                        className="text-xs text-[#B91C1C] font-medium py-1.5 border-y border-[#FEE2E2] flex items-center justify-between gap-3"
                      >
                        <span>{entry.text}</span>
                        <span className="font-mono text-[11px] text-[#6B7280] tabular-nums shrink-0">
                          {entry.timestamp}
                        </span>
                      </div>
                    );
                  }
                  const isUser = entry.role === 'user';
                  return (
                    <div key={entry.id} className="space-y-1">
                      <div className="flex items-baseline justify-between gap-2 text-xs">
                        <span className={isUser ? 'font-semibold text-[#1D4ED8]' : 'font-semibold text-[#0F766E]'}>
                          {isUser ? 'You' : `Assistant (${entry.voice ?? config.voice})`}
                          {entry.isPartial ? ' · partial' : ''}
                          {entry.wasInterrupted ? ' · interrupted' : ''}
                        </span>
                        <span className="font-mono text-[11px] text-[#6B7280] tabular-nums">
                          {entry.timestamp}
                        </span>
                      </div>
                      <p className={`text-sm leading-relaxed ${entry.isPartial ? 'text-[#4B5563] italic' : 'text-[#111827]'}`}>
                        {entry.text}
                      </p>
                    </div>
                  );
                })
              )}
              <div ref={transcriptEndRef} />
            </div>
          </div>
        </section>

        {/* Settings Sidebar */}
        <aside className="lg:col-span-4 flex flex-col gap-5">
          <div className="bg-white border border-[#E2E6EC] rounded-xl p-5 space-y-5">
            <h2 className="text-base font-semibold text-[#111827]">Call Settings</h2>

            {/* Voice Selection */}
            <div className="space-y-3 border-t border-[#E2E6EC] pt-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-[#6B7280]">
                Voice Selection
              </h3>
              <div className="space-y-1.5">
                <label htmlFor="call-voice" className="block text-xs font-medium text-[#374151]">
                  Kokoro-82M Voice
                </label>
                <select
                  id="call-voice"
                  value={config.voice}
                  onChange={(e) => update('voice', e.target.value)}
                  className="w-full h-9 px-3 text-xs bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
                >
                  {KOKORO_VOICES.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.id} — {v.accent} ({v.gender})
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-1">
                <label htmlFor="call-speed" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                  <span>Speech Speed</span>
                  <span className="font-mono tabular-nums text-[#111827]">{config.speed.toFixed(1)}x</span>
                </label>
                <input
                  id="call-speed"
                  type="range"
                  min="0.5"
                  max="2.0"
                  step="0.1"
                  value={config.speed}
                  onChange={(e) => update('speed', clampSpeed(Number(e.target.value)))}
                  className="w-full accent-[#1D4ED8] cursor-pointer"
                />
              </div>
            </div>

            {/* VAD Sensitivity */}
            <div className="space-y-3 border-t border-[#E2E6EC] pt-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-[#6B7280]">
                VAD Sensitivity
              </h3>
              <label className="inline-flex items-center gap-2 text-xs text-[#374151] cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={config.bargeInEnabled}
                  onChange={(e) => update('bargeInEnabled', e.target.checked)}
                  className="w-3.5 h-3.5 rounded accent-[#1D4ED8]"
                />
                <span>Enable barge-in interrupt detection</span>
              </label>

              <div className="space-y-1">
                <label htmlFor="call-barge-threshold" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                  <span>Interrupt Threshold</span>
                  <span className="font-mono tabular-nums text-[#111827]">{config.bargeInThreshold.toFixed(2)}</span>
                </label>
                <input
                  id="call-barge-threshold"
                  type="range"
                  min="0.35"
                  max="0.90"
                  step="0.01"
                  disabled={!config.bargeInEnabled}
                  value={config.bargeInThreshold}
                  onChange={(e) => update('bargeInThreshold', Number(e.target.value))}
                  className="w-full accent-[#1D4ED8] cursor-pointer disabled:opacity-40"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="call-vad-start" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                  <span>Speech Start Threshold</span>
                  <span className="font-mono tabular-nums text-[#111827]">{config.vadThreshold.toFixed(2)}</span>
                </label>
                <input
                  id="call-vad-start"
                  type="range"
                  min="0.20"
                  max="0.90"
                  step="0.05"
                  value={config.vadThreshold}
                  onChange={(e) => {
                    const nextStart = clampVadThreshold(Number(e.target.value));
                    onChangeConfig({
                      ...config,
                      vadThreshold: nextStart,
                      vadEndThreshold: clampVadEndThreshold(config.vadEndThreshold, nextStart),
                    });
                  }}
                  className="w-full accent-[#1D4ED8] cursor-pointer"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="call-vad-end" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                  <span>End Hysteresis</span>
                  <span className="font-mono tabular-nums text-[#111827]">{config.vadEndThreshold.toFixed(2)}</span>
                </label>
                <input
                  id="call-vad-end"
                  type="range"
                  min="0.05"
                  max={config.vadThreshold}
                  step="0.05"
                  value={config.vadEndThreshold}
                  onChange={(e) =>
                    update('vadEndThreshold', clampVadEndThreshold(Number(e.target.value), config.vadThreshold))
                  }
                  className="w-full accent-[#1D4ED8] cursor-pointer"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="call-silence" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                  <span>Trailing Silence Stop</span>
                  <span className="font-mono tabular-nums text-[#111827]">{config.silenceDuration.toFixed(1)}s</span>
                </label>
                <input
                  id="call-silence"
                  type="range"
                  min="0.3"
                  max="3.0"
                  step="0.1"
                  value={config.silenceDuration}
                  onChange={(e) => update('silenceDuration', clampSilenceDuration(Number(e.target.value)))}
                  className="w-full accent-[#1D4ED8] cursor-pointer"
                />
              </div>
            </div>

            {/* Model Choice */}
            <div className="space-y-3 border-t border-[#E2E6EC] pt-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-[#6B7280]">
                Model Choice
              </h3>
              <div className="space-y-1.5">
                <label htmlFor="call-stt-model" className="block text-xs font-medium text-[#374151]">
                  Whisper STT Model
                </label>
                <select
                  id="call-stt-model"
                  value={config.sttModel}
                  onChange={(e) => update('sttModel', e.target.value as WhisperModel)}
                  className="w-full h-9 px-3 text-xs bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
                >
                  {WHISPER_MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id} (~{m.approxSizeMb} MB)
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <label htmlFor="call-device" className="block text-xs font-medium text-[#374151]">
                    Device
                  </label>
                  <select
                    id="call-device"
                    value={config.device}
                    onChange={(e) => update('device', e.target.value as ComputeDevice)}
                    className="w-full h-9 px-2.5 text-xs bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
                  >
                    <option value="auto">auto</option>
                    <option value="cpu">cpu</option>
                    <option value="cuda">cuda</option>
                  </select>
                </div>
                <div className="space-y-1.5">
                  <label htmlFor="call-quant" className="block text-xs font-medium text-[#374151]">
                    Quantization
                  </label>
                  <select
                    id="call-quant"
                    value={config.computeType}
                    onChange={(e) => update('computeType', e.target.value as ComputeType)}
                    className="w-full h-9 px-2.5 text-xs bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
                  >
                    <option value="int8">int8</option>
                    <option value="float16">float16</option>
                    <option value="float32">float32</option>
                  </select>
                </div>
              </div>

              <div className="space-y-1">
                <label htmlFor="call-chunk" className="flex items-center justify-between text-xs font-medium text-[#374151]">
                  <span>Partial Chunk Interval</span>
                  <span className="font-mono tabular-nums text-[#111827]">
                    {config.partialChunkSeconds.toFixed(1)}s
                  </span>
                </label>
                <input
                  id="call-chunk"
                  type="range"
                  min="0.3"
                  max="2.5"
                  step="0.1"
                  value={config.partialChunkSeconds}
                  onChange={(e) =>
                    update('partialChunkSeconds', clampPartialChunkSeconds(Number(e.target.value)))
                  }
                  className="w-full accent-[#1D4ED8] cursor-pointer"
                />
              </div>
            </div>
          </div>

          {/* Live Python CLI card */}
          <div className="bg-white border border-[#E2E6EC] rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-[#111827]">Run Locally</h3>
              <CopyButton text={duplexCmd} label="Copy" ariaLabel="Copy duplex call CLI command" />
            </div>
            <code
              data-testid="duplex-cli-command"
              className="block font-mono text-[11px] leading-relaxed text-[#111827] bg-[#F7F8FA] border border-[#E2E6EC] rounded-lg p-3 whitespace-pre-wrap break-words tabular-nums"
            >
              {duplexCmd}
            </code>
            <button
              type="button"
              onClick={() => onOpenFile('duplex_call.py')}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] cursor-pointer"
            >
              <span>Open duplex_call.py</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
}

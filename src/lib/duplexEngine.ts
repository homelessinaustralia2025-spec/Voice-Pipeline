/**
 * Pure state helpers and streaming simulation utilities for the full-duplex
 * local voice call mode. Zero DOM or Vite imports so it can be unit-tested
 * directly via `npx tsx --test`.
 */

import type { MockPersona } from './pipelineConfig';

export type DuplexCallState =
  | 'idle'
  | 'listening'
  | 'user_speaking'
  | 'thinking'
  | 'speaking'
  | 'interrupted';

export interface TranscriptEntry {
  id: string;
  role: 'user' | 'assistant' | 'system';
  text: string;
  timestamp: string;
  voice?: string;
  isPartial?: boolean;
  wasInterrupted?: boolean;
}

export interface InterruptOptions {
  enabled: boolean;
  threshold: number;
  minFrames: number;
}

export interface InterruptState {
  streak: number;
  triggered: boolean;
  totalInterrupts: number;
}

export const DUPLEX_SAMPLE_PHRASES: Array<{ label: string; text: string }> = [
  {
    label: 'How interrupt works',
    text: 'Explain how real time interrupt detection works in duplex mode',
  },
  {
    label: 'Sample rates',
    text: 'What sample rates do Silero VAD, Whisper, and Kokoro use?',
  },
  {
    label: 'Local LLM swap',
    text: 'How do I swap the mock LLM for Ollama or llama.cpp?',
  },
  {
    label: 'Hands-free greeting',
    text: 'Hey there, can you hear me clearly without echo?',
  },
];

export function createInterruptState(): InterruptState {
  return {
    streak: 0,
    triggered: false,
    totalInterrupts: 0,
  };
}

export function resetInterruptForTurn(state: InterruptState): InterruptState {
  return {
    ...state,
    streak: 0,
    triggered: false,
  };
}

export function observeInterruptFrame(
  state: InterruptState,
  speechProb: number,
  assistantActive: boolean,
  options: InterruptOptions,
): InterruptState {
  if (!options.enabled || !assistantActive || state.triggered) {
    return state.streak === 0 ? state : { ...state, streak: 0 };
  }

  const safeMinFrames = Math.max(1, Math.floor(options.minFrames));
  if (speechProb >= options.threshold) {
    const nextStreak = state.streak + 1;
    if (nextStreak >= safeMinFrames) {
      return {
        streak: nextStreak,
        triggered: true,
        totalInterrupts: state.totalInterrupts + 1,
      };
    }
    return {
      ...state,
      streak: nextStreak,
    };
  }

  return state.streak === 0 ? state : { ...state, streak: 0 };
}

export function formatCallDuration(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function getDuplexStateLabel(state: DuplexCallState): string {
  switch (state) {
    case 'idle':
      return 'Ready';
    case 'listening':
      return 'Listening';
    case 'user_speaking':
      return 'You are speaking';
    case 'thinking':
      return 'Transcribing & thinking';
    case 'speaking':
      return 'Assistant speaking';
    case 'interrupted':
      return 'Interrupted — listening';
  }
}

export function buildPartialTranscriptSteps(text: string): string[] {
  const words = text.replace(/\s+/g, ' ').trim().split(' ').filter(Boolean);
  if (words.length <= 2) {
    return words.length ? [words.join(' ')] : [];
  }

  const steps: string[] = [];
  const stepSize = Math.max(2, Math.ceil(words.length / 4));
  for (let i = stepSize; i < words.length; i += stepSize) {
    steps.push(words.slice(0, i).join(' '));
  }
  const full = words.join(' ');
  if (steps[steps.length - 1] !== full) {
    steps.push(full);
  }
  return steps;
}

export function buildStreamingAssistantChunks(
  userText: string,
  persona: MockPersona,
  turnNumber: number,
): string[] {
  const normalized = userText.trim().toLowerCase();

  if (persona === 'echo') {
    return [
      `Turn ${turnNumber} received locally.`,
      `You said: ${userText.trim()}.`,
      'Kokoro streams each sentence in 50 millisecond playback slices.',
      'Speak at any time to interrupt this response.',
    ];
  }

  let base: string[];
  if (normalized.includes('interrupt') || normalized.includes('barge') || normalized.includes('duplex')) {
    base = [
      'Full-duplex mode keeps your microphone open while Kokoro plays audio.',
      'Silero VAD needs 4 consecutive speech frames, or 128 milliseconds, before interrupting so brief speaker bleed is ignored.',
      'When triggered, the playback queue drains immediately and streaming generation cancels cleanly.',
    ];
  } else if (normalized.includes('sample rate') || normalized.includes('khz')) {
    base = [
      'Silero VAD and faster-whisper both consume 16 kilohertz mono PCM audio.',
      'Whisper processes incremental chunks while you speak, then finalizes the full utterance on silence.',
      'Kokoro-82M synthesizes 24 kilohertz speech in interruptible 50 millisecond slices.',
    ];
  } else if (normalized.includes('ollama') || normalized.includes('llama') || normalized.includes('swap')) {
    base = [
      'Duplex mode calls a small StreamingLocalLLMClient protocol that yields text chunks.',
      'Replace MockStreamingLLM with an Ollama or llama.cpp local server iterator.',
      'Keep checking the cooperative cancel_event between chunks so barge-in stops generation instantly.',
    ];
  } else if (/\b(hello|hi|hey|hear me)\b/.test(normalized)) {
    base = [
      'Yes, loud and clear.',
      'Continuous Silero VAD monitoring and faster-whisper chunking are active.',
      'Try interrupting me mid-sentence to verify the playback queue stops right away.',
    ];
  } else {
    base = [
      `I heard: ${userText.trim()}.`,
      'That reply streamed sentence by sentence through the local duplex bridge.',
      'Your microphone stayed active throughout playback for zero-keypress barge-in.',
    ];
  }

  if (persona === 'technical') {
    return [...base, `Completed duplex turn ${turnNumber} with zero cloud calls.`];
  }
  return base;
}

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildPartialTranscriptSteps,
  buildStreamingAssistantChunks,
  createInterruptState,
  formatCallDuration,
  getDuplexStateLabel,
  observeInterruptFrame,
  resetInterruptForTurn,
} from './duplexEngine';

test('interrupt controller ignores single bleed spike and triggers on sustained speech', () => {
  const opts = { enabled: true, threshold: 0.62, minFrames: 3 };
  let state = createInterruptState();

  state = observeInterruptFrame(state, 0.9, true, opts);
  assert.equal(state.triggered, false);
  assert.equal(state.streak, 1);

  // Brief quiet frame resets streak
  state = observeInterruptFrame(state, 0.12, true, opts);
  assert.equal(state.streak, 0);
  assert.equal(state.triggered, false);

  // Sustained speech across 3 frames triggers interrupt
  state = observeInterruptFrame(state, 0.72, true, opts);
  state = observeInterruptFrame(state, 0.81, true, opts);
  state = observeInterruptFrame(state, 0.75, true, opts);
  assert.equal(state.triggered, true);
  assert.equal(state.totalInterrupts, 1);

  state = resetInterruptForTurn(state);
  assert.equal(state.triggered, false);
  assert.equal(state.totalInterrupts, 1);
});

test('interrupt controller respects disabled flag and inactive assistant', () => {
  const opts = { enabled: false, threshold: 0.5, minFrames: 1 };
  let state = createInterruptState();
  state = observeInterruptFrame(state, 0.95, true, opts);
  assert.equal(state.triggered, false);

  const activeOpts = { enabled: true, threshold: 0.5, minFrames: 1 };
  state = observeInterruptFrame(state, 0.95, false, activeOpts);
  assert.equal(state.triggered, false);
});

test('formats call durations, labels, partials, and streaming reply chunks', () => {
  assert.equal(formatCallDuration(0), '00:00');
  assert.equal(formatCallDuration(75), '01:15');
  assert.equal(getDuplexStateLabel('interrupted'), 'Interrupted — listening');

  const partials = buildPartialTranscriptSteps('How does real time interrupt detection work');
  assert.ok(partials.length >= 2);
  assert.equal(partials[partials.length - 1], 'How does real time interrupt detection work');

  const chunks = buildStreamingAssistantChunks('Explain duplex interrupt', 'technical', 2);
  assert.equal(chunks.length, 4);
  assert.match(chunks[1], /128 milliseconds/);
  assert.match(chunks[3], /turn 2/);
});

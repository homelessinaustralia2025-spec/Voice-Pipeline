import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_CONFIG,
  applyConfigToSource,
  buildBridgeCommand,
  buildDownloadCommand,
  buildSttCommand,
  buildTtsCommand,
  chunkTextForKokoro,
  clampMinSpeechDuration,
  clampPreRollDuration,
  clampSilenceDuration,
  clampSpeed,
  clampVadEndThreshold,
  clampVadThreshold,
  createDryRunTurn,
  generateMockLlmReply,
  getSetupCommands,
  isDefaultConfig,
  simulateVadTrace,
} from './pipelineConfig';

test('default config detection and clamping helpers', () => {
  assert.equal(isDefaultConfig(DEFAULT_CONFIG), true);
  assert.equal(isDefaultConfig({ ...DEFAULT_CONFIG, sttModel: 'tiny' }), false);
  assert.equal(clampSpeed(0.1), 0.5);
  assert.equal(clampSpeed(3.0), 2.0);
  assert.equal(clampSilenceDuration(0.1), 0.3);
  assert.equal(clampSilenceDuration(9.0), 4.0);
  assert.equal(clampVadThreshold(0.01), 0.15);
  assert.equal(clampVadEndThreshold(0.8, 0.5), 0.5);
  assert.equal(clampPreRollDuration(-1), 0.0);
  assert.equal(clampMinSpeechDuration(2.0), 1.0);
});

test('CLI commands reflect Silero VAD and model configuration', () => {
  const custom = {
    ...DEFAULT_CONFIG,
    vadThreshold: 0.65,
    vadEndThreshold: 0.25,
    preRollDuration: 0.4,
    minSpeechDuration: 0.3,
    sttModel: 'tiny' as const,
    voice: 'bm_george',
    speed: 1.2,
    device: 'cpu' as const,
    persona: 'technical' as const,
    offlineOnly: true,
  };
  assert.equal(buildDownloadCommand(custom), 'python download_models.py --stt-model tiny --voice bm_george');
  const bridge = buildBridgeCommand(custom);
  assert.match(bridge, /^HF_HUB_OFFLINE=1 python voice_bridge\.py/);
  assert.match(bridge, /--vad-threshold 0\.65/);
  assert.match(bridge, /--vad-end-threshold 0\.25/);
  assert.match(bridge, /--pre-roll 0\.4/);
  assert.match(bridge, /--min-speech 0\.30/);
  assert.match(bridge, /--stt-model tiny/);
  assert.match(bridge, /--voice bm_george/);
  assert.match(bridge, /--offline$/);
  assert.match(buildSttCommand(custom), /--vad-engine silero/);
  assert.match(buildTtsCommand(custom, 'Hi "there"'), /--text "Hi \\"there\\""/);
});

test('applyConfigToSource patches vad_silero.py and voice_bridge.py defaults', () => {
  const vadSample = `
    speech_threshold: float = 0.5
    end_threshold: float = 0.35
    pre_roll_duration: float = 0.3
  `;
  const patchedVad = applyConfigToSource('vad_silero.py', vadSample, {
    ...DEFAULT_CONFIG,
    vadThreshold: 0.65,
    vadEndThreshold: 0.3,
    preRollDuration: 0.5,
  });
  assert.match(patchedVad, /speech_threshold: float = 0\.65/);
  assert.match(patchedVad, /end_threshold: float = 0\.30/);
  assert.match(patchedVad, /pre_roll_duration: float = 0\.5/);

  const bridgeSample = `
    parser.add_argument("--mode", default="vad")
    parser.add_argument("--stt-model", default="base", choices=VALID_MODELS)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0, help="rate")
  `;
  const patchedBridge = applyConfigToSource('voice_bridge.py', bridgeSample, {
    ...DEFAULT_CONFIG,
    triggerMode: 'push',
    sttModel: 'tiny',
    voice: 'bm_george',
    speed: 1.3,
  });
  assert.match(patchedBridge, /default="push"/);
  assert.match(patchedBridge, /default="tiny"/);
  assert.match(patchedBridge, /default="bm_george"/);
  assert.match(patchedBridge, /default=1\.3,/);
});

test('simulateVadTrace handles speech with hysteresis and rejects short noise', () => {
  const speechTrace = simulateVadTrace(DEFAULT_CONFIG, 'speech');
  assert.equal(speechTrace.outcome, 'emitted');
  assert.ok(speechTrace.preRollMs > 0);
  assert.ok(speechTrace.speechMs >= 250);
  assert.ok(speechTrace.frames.some((f) => f.state === 'pre_roll'));
  assert.ok(speechTrace.frames.some((f) => f.state === 'trailing_silence'));

  const noiseTrace = simulateVadTrace(DEFAULT_CONFIG, 'short_noise');
  assert.equal(noiseTrace.outcome, 'ignored_short');
  assert.equal(noiseTrace.totalMs, 0);
  assert.ok(noiseTrace.frames.some((f) => f.state === 'ignored'));
});

test('chunkTextForKokoro groups sentences and handles long strings', () => {
  assert.deepEqual(chunkTextForKokoro('   '), []);
  const text =
    'One short sentence here. Another concise sentence follows. And a final sentence wraps up.';
  const chunks = chunkTextForKokoro(text, 55);
  assert.ok(chunks.length >= 2);
  for (const chunk of chunks) {
    assert.ok(chunk.length <= 55);
  }
});

test('mock LLM replies and dry run turns behave deterministically', () => {
  assert.match(generateMockLlmReply('What is the sample rate?', 'concise', 1), /Silero VAD/);
  assert.match(generateMockLlmReply('How does hands-free VAD work?', 'concise', 1), /32 millisecond/);
  assert.equal(generateMockLlmReply('Test phrase', 'echo', 3), 'Turn 3. You said: Test phrase');
  assert.match(generateMockLlmReply('Hello', 'technical', 2), /turn 2 completed locally/);

  const okTurn = createDryRunTurn('What is recursion?', DEFAULT_CONFIG, 1);
  assert.equal(okTurn.isError, undefined);
  assert.ok(okTurn.vadTrace);
  assert.equal(okTurn.vadTrace?.outcome, 'emitted');
  assert.match(okTurn.response, /base case/);

  const noiseTurn = createDryRunTurn('', DEFAULT_CONFIG, 2, { simulateError: 'short_noise' });
  assert.equal(noiseTurn.isError, true);
  assert.equal(noiseTurn.errorStage, 'VAD');
  assert.equal(noiseTurn.vadTrace?.outcome, 'ignored_short');
});

test('setup commands cover all desktop operating systems', () => {
  assert.match(getSetupCommands('macos').systemDepsCmd, /brew install/);
  assert.match(getSetupCommands('linux').systemDepsCmd, /apt install/);
  assert.match(getSetupCommands('windows').systemDepsCmd, /winget install/);
});

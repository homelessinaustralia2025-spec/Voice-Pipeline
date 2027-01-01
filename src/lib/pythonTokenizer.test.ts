import test from 'node:test';
import assert from 'node:assert/strict';
import { tokenizeDocument, tokenizeLine } from './pythonTokenizer';

test('tokenizes Python keywords, strings, comments, numbers, and decorators', () => {
  const decoratorTokens = tokenizeLine('  @dataclasses.dataclass(frozen=True)', 'python');
  assert.equal(decoratorTokens[1]?.type, 'decorator');
  assert.equal(decoratorTokens[1]?.text, '@dataclasses.dataclass');

  const lineTokens = tokenizeLine('def greet(n=42): return "hi"  # note', 'python');
  assert.ok(lineTokens.some((t) => t.type === 'keyword' && t.text === 'def'));
  assert.ok(lineTokens.some((t) => t.type === 'number' && t.text === '42'));
  assert.ok(lineTokens.some((t) => t.type === 'string' && t.text === '"hi"'));
  assert.ok(lineTokens.some((t) => t.type === 'comment' && t.text === '# note'));
});

test('tracks multi-line Python docstrings without false keyword highlights', () => {
  const doc = ['"""Module docs.', 'Runs locally for 100% offline use.', '"""', 'x = 1'].join('\n');
  const lines = tokenizeDocument(doc, 'python');
  assert.deepEqual(lines[0], [{ type: 'string', text: '"""Module docs.' }]);
  assert.deepEqual(lines[1], [{ type: 'string', text: 'Runs locally for 100% offline use.' }]);
  assert.deepEqual(lines[2], [{ type: 'string', text: '"""' }]);
  assert.ok(lines[3]?.some((t) => t.type === 'number' && t.text === '1'));
});

test('preserves full text without loss across languages', () => {
  const pyLine = '    msg = f"rate={16000}"  # sample rate';
  assert.equal(tokenizeLine(pyLine, 'python').map((t) => t.text).join(''), pyLine);

  const mdDoc = ['## Local Setup', '```bash', 'pip install kokoro', '```'].join('\n');
  const mdLines = tokenizeDocument(mdDoc, 'markdown');
  assert.equal(mdLines[0]?.[0]?.type, 'heading');
  assert.equal(mdLines[1]?.[0]?.type, 'comment');
  assert.equal(mdLines[2]?.[0]?.type, 'string');
  assert.equal(mdLines[3]?.[0]?.type, 'comment');

  const reqLine = 'faster-whisper>=1.1.0  # Part 1 STT';
  assert.equal(tokenizeLine(reqLine, 'text').map((t) => t.text).join(''), reqLine);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  LOCAL_SAMPLE_PAGES,
  buildDomTree,
  detectEyesOnIntent,
  flattenDomNodes,
  normalizeBrowserUrl,
  optimizeHtmlToMarkdown,
} from './browserEngine';

test('normalizeBrowserUrl allows http/https and blocks unsafe schemes or private hosts', () => {
  const ok = normalizeBrowserUrl('docs.python.org/3/');
  assert.equal(ok.ok, true);
  if (ok.ok) assert.equal(ok.url, 'https://docs.python.org/3/');

  assert.equal(normalizeBrowserUrl('javascript:alert(1)').ok, false);
  assert.equal(normalizeBrowserUrl('file:///etc/passwd').ok, false);
  assert.equal(normalizeBrowserUrl('http://127.0.0.1:8080').ok, false);
  assert.equal(normalizeBrowserUrl('http://localhost:3000').ok, false);
  assert.equal(normalizeBrowserUrl('http://127.0.0.1:3000', true).ok, true);
});

test('optimizeHtmlToMarkdown removes boilerplate and shrinks token count', () => {
  const page = LOCAL_SAMPLE_PAGES[0];
  const result = optimizeHtmlToMarkdown(page.rawHtml, {
    baseUrl: page.url,
    maxChars: 6000,
    stripBoilerplate: true,
  });

  assert.equal(result.title, 'Silero VAD v5 — Local Speech Detection');
  assert.match(result.markdown, /# Silero VAD v5 Integration/);
  assert.doesNotMatch(result.markdown, /doctype/i);
  assert.doesNotMatch(result.markdown, /Accept All/);
  assert.doesNotMatch(result.markdown, /__telemetry/);
  assert.doesNotMatch(result.markdown, /Subscribe to our weekly/);
  assert.ok(result.stats.strippedBlocks >= 4);
  assert.ok(result.stats.reductionPct > 40);
  assert.ok(result.stats.cleanTokens < result.stats.rawTokens);
});

test('optimizeHtmlToMarkdown enforces maxChars budget truncation', () => {
  const html = `<main><h1>Big</h1>${'<p>Context window padding text line.</p>\n'.repeat(50)}</main>`;
  const result = optimizeHtmlToMarkdown(html, { maxChars: 240 });
  assert.equal(result.stats.truncated, true);
  assert.match(result.markdown, /\[truncated for context budget\]/);
});

test('buildDomTree and flattenDomNodes filter headings, links, and code', () => {
  const page = LOCAL_SAMPLE_PAGES[1];
  const tree = buildDomTree(page.rawHtml);
  assert.equal(tree.tag, 'document');

  const headings = flattenDomNodes(tree, 'headings');
  assert.ok(headings.some((n) => n.tag === 'h1'));
  const links = flattenDomNodes(tree, 'links');
  assert.ok(links.some((n) => n.href.includes('/duplex')));
  const code = flattenDomNodes(tree, 'code', 'WhisperSTT');
  assert.equal(code.length, 1);
});

test('detectEyesOnIntent routes URLs, local voice topics, and searches', () => {
  const url = detectEyesOnIntent('Open https://docs.python.org/3/library/asyncio.html');
  assert.equal(url.shouldNavigate, true);
  assert.equal(url.targetUrl, 'https://docs.python.org/3/library/asyncio.html');

  const topic = detectEyesOnIntent('Can you check the Kokoro voice table?');
  assert.equal(topic.shouldNavigate, true);
  assert.equal(topic.targetUrl, LOCAL_SAMPLE_PAGES[2].url);

  const search = detectEyesOnIntent('Look up local playwright stealth docs');
  assert.equal(search.shouldNavigate, true);
  assert.match(search.targetUrl ?? '', /duckduckgo\.com/);

  const noop = detectEyesOnIntent('Great, continue speaking.');
  assert.equal(noop.shouldNavigate, false);
});

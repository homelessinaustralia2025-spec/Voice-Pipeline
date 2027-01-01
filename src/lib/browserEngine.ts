/**
 * Pure client-side mirror of `voice_pipeline/browser_tool.py`:
 * URL validation, HTML-to-Markdown context-window optimizer, compact DOM tree
 * parser, Eyes-On intent detection, and offline local sample pages.
 * Zero DOM or Vite imports so it can be unit-tested via `npx tsx --test`.
 */

export interface BrowserOptimizationStats {
  rawChars: number;
  cleanChars: number;
  rawTokens: number;
  cleanTokens: number;
  reductionPct: number;
  truncated: boolean;
  strippedBlocks: number;
}

export interface OptimizedPageResult {
  title: string;
  markdown: string;
  stats: BrowserOptimizationStats;
}

export interface DomNode {
  uid: string;
  tag: string;
  depth: number;
  nodeId: string;
  classes: string[];
  href: string;
  role: string;
  textPreview: string;
  selector: string;
  children: DomNode[];
}

export type DomFilterKind = 'all' | 'headings' | 'links' | 'landmarks' | 'code';

export interface EyesOnDecision {
  shouldNavigate: boolean;
  targetUrl: string | null;
  reason: string;
  confidence: number;
}

export interface SampleWebPage {
  url: string;
  shortLabel: string;
  title: string;
  description: string;
  rawHtml: string;
}

export const LOCAL_SAMPLE_PAGES: SampleWebPage[] = [
  {
    url: 'https://docs.localvoice.dev/silero-vad',
    shortLabel: 'Silero VAD',
    title: 'Silero VAD v5 — Local Speech Detection',
    description: '32 ms frame inference, hysteresis tuning, and echo gating.',
    rawHtml: `<!doctype html>
<html>
<head>
  <title>Silero VAD v5 — Local Speech Detection</title>
  <style>
    body { font-family: system-ui, sans-serif; color: #111827; margin: 0; padding: 24px; line-height: 1.55; background: #ffffff; }
    nav.topbar { display: flex; gap: 16px; padding-bottom: 12px; border-bottom: 1px solid #e2e6ec; font-size: 13px; color: #4b5563; }
    .cookie-banner { background: #fef3c7; border: 1px solid #fcd34d; padding: 10px 14px; border-radius: 6px; margin: 14px 0; font-size: 12px; color: #78350f; }
    h1 { font-size: 24px; margin: 18px 0 8px; }
    h2 { font-size: 17px; margin: 18px 0 6px; }
    p { font-size: 14px; color: #374151; margin: 0 0 10px; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px 14px; border-radius: 8px; font-size: 12px; overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }
    th, td { border: 1px solid #e2e6ec; padding: 8px 10px; text-align: left; }
    th { background: #f8fafc; font-weight: 600; }
    aside.sidebar { margin-top: 18px; padding: 12px; background: #f8fafc; border: 1px solid #e2e6ec; border-radius: 8px; font-size: 12px; color: #6b7280; }
    footer { margin-top: 20px; padding-top: 12px; border-top: 1px solid #e2e6ec; font-size: 12px; color: #6b7280; }
  </style>
</head>
<body>
  <nav class="topbar" role="navigation">
    <span>Home</span><span>Docs</span><span>Benchmarks</span><span>Community</span><span>Pricing</span>
  </nav>
  <div class="cookie-banner">We use strictly necessary cookies to remember theme preferences. Click Accept All or manage tracking consent settings before continuing.</div>
  <main id="content" role="main">
    <h1 class="page-title">Silero VAD v5 Integration</h1>
    <p>Silero VAD processes <strong>16 kHz mono PCM</strong> audio in <strong>512-sample (32 ms)</strong> frames locally through ONNX Runtime with zero cloud requests.</p>
    <h2>Recommended Hysteresis Thresholds</h2>
    <table>
      <tr><th>Parameter</th><th>Default</th><th>Effect</th></tr>
      <tr><td>speech_threshold</td><td>0.50</td><td>Minimum probability to enter speaking state</td></tr>
      <tr><td>end_threshold</td><td>0.35</td><td>Lower floor to ignore brief mid-word dips</td></tr>
      <tr><td>pre_roll_duration</td><td>0.30s</td><td>Ring buffer preserving the opening syllable</td></tr>
    </table>
    <h2>Quick Python Setup</h2>
    <pre><code>from vad_silero import SileroVADConfig, UtteranceSegmenter

cfg = SileroVADConfig(speech_threshold=0.50, end_threshold=0.35)
segmenter = UtteranceSegmenter(cfg)</code></pre>
    <ul>
      <li>Rejects clicks and pops shorter than <code>min_speech_duration</code>.</li>
      <li>Supports 4-frame (128 ms) sustained barge-in interrupts in <a href="https://docs.localvoice.dev/duplex">duplex call mode</a>.</li>
      <li>Falls back to RMS energy scoring when ONNX Runtime is unavailable.</li>
    </ul>
    <blockquote>Keep the start threshold at least 0.10 above the end threshold so pauses never double-trigger utterances.</blockquote>
  </main>
  <aside class="sidebar newsletter">Subscribe to our weekly audio engineering digest for release announcements, sponsors, and webinar links.</aside>
  <script>window.__telemetry = { page: "silero", ads: true, track: function() { return "stripped"; } };</script>
  <footer>Copyright 2026 LocalVoice Docs · Privacy · Terms · Status · Sitemap</footer>
</body>
</html>`,
  },
  {
    url: 'https://docs.localvoice.dev/faster-whisper',
    shortLabel: 'faster-whisper',
    title: 'faster-whisper — Local Speech Recognition',
    description: 'CTranslate2 quantization, model sizes, and chunked streaming.',
    rawHtml: `<!doctype html>
<html>
<head>
  <title>faster-whisper — Local Speech Recognition</title>
  <style>
    body { font-family: system-ui, sans-serif; color: #111827; margin: 0; padding: 24px; line-height: 1.55; background: #ffffff; }
    nav.topbar { display: flex; gap: 16px; padding-bottom: 12px; border-bottom: 1px solid #e2e6ec; font-size: 13px; color: #4b5563; }
    .promo-banner { background: #eff6ff; border: 1px solid #bfdbfe; padding: 10px 14px; border-radius: 6px; margin: 14px 0; font-size: 12px; color: #1e40af; }
    h1 { font-size: 24px; margin: 18px 0 8px; }
    h2 { font-size: 17px; margin: 18px 0 6px; }
    p { font-size: 14px; color: #374151; margin: 0 0 10px; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px 14px; border-radius: 8px; font-size: 12px; overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }
    th, td { border: 1px solid #e2e6ec; padding: 8px 10px; text-align: left; }
    th { background: #f8fafc; font-weight: 600; }
    footer { margin-top: 20px; padding-top: 12px; border-top: 1px solid #e2e6ec; font-size: 12px; color: #6b7280; }
  </style>
</head>
<body>
  <nav class="topbar" role="navigation">
    <span>Models</span><span>CLI Flags</span><span>Quantization</span><span>GitHub</span>
  </nav>
  <div class="promo-banner">Download weights once with download_models.py to run completely air-gapped with HF_HUB_OFFLINE=1.</div>
  <main id="whisper-main" role="main">
    <h1 class="page-title">faster-whisper Model Guide</h1>
    <p><strong>faster-whisper</strong> reimplements OpenAI Whisper using CTranslate2, delivering up to 4x faster inference with lower RAM usage on both CPU and CUDA.</p>
    <h2>Model Footprint Comparison</h2>
    <table>
      <tr><th>Model</th><th>Size</th><th>Params</th><th>Best For</th></tr>
      <tr><td>tiny.en</td><td>~75 MB</td><td>39M</td><td>Lowest latency on laptops</td></tr>
      <tr><td>base</td><td>~145 MB</td><td>74M</td><td>Balanced speed and accuracy</td></tr>
      <tr><td>small.en</td><td>~465 MB</td><td>244M</td><td>Noisy rooms and technical terms</td></tr>
    </table>
    <h2>In-Memory PCM Transcription</h2>
    <pre><code>stt = WhisperSTT(STTConfig(model_size="base", compute_type="int8"))
result = stt.transcribe_pcm(pcm_bytes, sample_rate=16000)</code></pre>
    <p>In <a href="https://docs.localvoice.dev/duplex">full-duplex mode</a>, partial chunks are decoded every <strong>0.8s</strong> so transcripts appear while the user is still speaking.</p>
  </main>
  <script>/* analytics loader placeholder */ var trackingPixel = "https://tracker.invalid/px";</script>
  <footer>LocalVoice Open Documentation · Apache-2.0 · Offline Snapshot</footer>
</body>
</html>`,
  },
  {
    url: 'https://docs.localvoice.dev/kokoro-voices',
    shortLabel: 'Kokoro-82M',
    title: 'Kokoro-82M — Local Voice Catalog',
    description: '11 validated English voices, 24 kHz output, and streaming slices.',
    rawHtml: `<!doctype html>
<html>
<head>
  <title>Kokoro-82M — Local Voice Catalog</title>
  <style>
    body { font-family: system-ui, sans-serif; color: #111827; margin: 0; padding: 24px; line-height: 1.55; background: #ffffff; }
    nav.topbar { display: flex; gap: 16px; padding-bottom: 12px; border-bottom: 1px solid #e2e6ec; font-size: 13px; color: #4b5563; }
    h1 { font-size: 24px; margin: 18px 0 8px; }
    h2 { font-size: 17px; margin: 18px 0 6px; }
    p { font-size: 14px; color: #374151; margin: 0 0 10px; }
    table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }
    th, td { border: 1px solid #e2e6ec; padding: 8px 10px; text-align: left; }
    th { background: #f8fafc; font-weight: 600; }
    .cookie-banner { background: #f3f4f6; padding: 8px 12px; font-size: 12px; color: #6b7280; margin: 10px 0; }
    footer { margin-top: 20px; padding-top: 12px; border-top: 1px solid #e2e6ec; font-size: 12px; color: #6b7280; }
  </style>
</head>
<body>
  <nav class="topbar" role="navigation">
    <span>Voices</span><span>Languages</span><span>Phonemizer</span><span>Exports</span>
  </nav>
  <div class="cookie-banner">Cookie preference banner removed automatically by the context-window optimizer.</div>
  <main id="kokoro-catalog" role="main">
    <h1 class="page-title">Kokoro-82M Voice Reference</h1>
    <p>Kokoro-82M generates natural <strong>24 kHz float32 audio</strong> locally using eSpeak-NG phonemization and sentence-aware chunking.</p>
    <h2>Curated English Voices</h2>
    <table>
      <tr><th>Voice ID</th><th>Accent</th><th>Style</th></tr>
      <tr><td>af_heart</td><td>American English</td><td>Warm, natural</td></tr>
      <tr><td>af_bella</td><td>American English</td><td>Expressive, bright</td></tr>
      <tr><td>am_michael</td><td>American English</td><td>Warm, conversational</td></tr>
      <tr><td>bf_emma</td><td>British English</td><td>Clear, poised</td></tr>
      <tr><td>bm_george</td><td>British English</td><td>Measured, neutral</td></tr>
    </table>
    <h2>Interruptible Playback</h2>
    <p>In duplex calls, audio chunks are sliced into <strong>50 ms (1,200 sample)</strong> frames so barge-in stops speaker output almost immediately without waiting for the sentence to finish.</p>
    <p>Return to <a href="https://docs.localvoice.dev/silero-vad">Silero VAD tuning</a> to adjust interrupt sensitivity.</p>
  </main>
  <script>console.info("social widget skipped during markdown optimization");</script>
  <footer>Kokoro-82M Local Reference · Zero external CDN dependencies</footer>
</body>
</html>`,
  },
  {
    url: 'https://docs.localvoice.dev/duplex',
    shortLabel: 'Duplex Mode',
    title: 'Full-Duplex Architecture & Barge-In',
    description: 'Continuous mic capture, partial decoding, and cancel events.',
    rawHtml: `<!doctype html>
<html>
<head>
  <title>Full-Duplex Architecture &amp; Barge-In</title>
  <style>
    body { font-family: system-ui, sans-serif; color: #111827; margin: 0; padding: 24px; line-height: 1.55; background: #ffffff; }
    nav.topbar { display: flex; gap: 16px; padding-bottom: 12px; border-bottom: 1px solid #e2e6ec; font-size: 13px; color: #4b5563; }
    .ad-slot { background: #f9fafb; border: 1px dashed #cbd5e1; padding: 8px 12px; margin: 12px 0; font-size: 12px; color: #64748b; }
    h1 { font-size: 24px; margin: 18px 0 8px; }
    h2 { font-size: 17px; margin: 18px 0 6px; }
    p { font-size: 14px; color: #374151; margin: 0 0 10px; }
    ol { font-size: 14px; color: #374151; padding-left: 20px; }
    li { margin-bottom: 6px; }
    footer { margin-top: 20px; padding-top: 12px; border-top: 1px solid #e2e6ec; font-size: 12px; color: #6b7280; }
  </style>
</head>
<body>
  <nav class="topbar" role="navigation">
    <span>Overview</span><span>Threading</span><span>LLM Protocol</span><span>Troubleshooting</span>
  </nav>
  <div class="ad-slot">Sponsored placeholder block stripped before reaching the local LLM context window.</div>
  <main id="duplex-guide" role="main">
    <h1 class="page-title">Full-Duplex Call Loop</h1>
    <p>Unlike push-to-talk or echo-gated loops, full-duplex mode keeps the microphone stream open continuously while Kokoro-82M speaks.</p>
    <h2>Execution Order</h2>
    <ol>
      <li>Capture thread feeds 32 ms frames into Silero VAD continuously.</li>
      <li>Partial Whisper worker decodes every 0.8s while the user speaks.</li>
      <li>Streaming local LLM yields sentences while checking a cooperative <code>cancel_event</code>.</li>
      <li>Playback queue emits 50 ms slices and drains immediately after 4 sustained speech frames (128 ms).</li>
    </ol>
    <p>Pair with <a href="https://docs.localvoice.dev/faster-whisper">faster-whisper base/tiny</a> for responsive CPU latency, or browse <a href="https://docs.localvoice.dev/kokoro-voices">Kokoro voices</a>.</p>
  </main>
  <script>/* ads and analytics stripped */</script>
  <footer>LocalVoice Architecture Notes · Offline Preview</footer>
</body>
</html>`,
  },
];

const BLOCKED_TAGS = new Set([
  'script',
  'style',
  'noscript',
  'template',
  'svg',
  'canvas',
  'iframe',
  'object',
  'embed',
  'head',
]);

const BOILERPLATE_TAGS = new Set(['nav', 'footer', 'aside', 'form']);

const VOID_TAGS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
]);

const BOILERPLATE_HINT_RE =
  /\b(cookie|consent|banner|modal|popup|newsletter|promo|ad-|ads-|advert|ad-slot|sidebar|social-share|share-bar|breadcrumbs?|tracking|subscribe)\b/i;

export function estimateTokens(text: string): number {
  if (!text) return 0;
  return Math.max(1, Math.ceil(text.length / 4));
}

export function normalizeBrowserUrl(
  rawUrl: string,
  allowLocalHosts = false,
): { ok: true; url: string } | { ok: false; error: string } {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return { ok: false, error: 'Enter a valid http:// or https:// URL.' };
  }
  const lower = trimmed.toLowerCase();
  if (
    lower.startsWith('javascript:') ||
    lower.startsWith('data:') ||
    lower.startsWith('vbscript:') ||
    lower.startsWith('file:') ||
    lower.startsWith('mailto:') ||
    lower.startsWith('ftp:')
  ) {
    return { ok: false, error: 'Blocked unsafe URL scheme. Only http and https are allowed.' };
  }

  const candidate = trimmed.includes('://') ? trimmed : `https://${trimmed}`;
  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return { ok: false, error: `Could not parse URL "${rawUrl}".` };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { ok: false, error: `Unsupported protocol "${parsed.protocol}".` };
  }

  const host = parsed.hostname.toLowerCase();
  const isLocal =
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '::1' ||
    host === '[::1]' ||
    host === '0.0.0.0' ||
    host.endsWith('.local') ||
    /^10\.\d+\.\d+\.\d+$/.test(host) ||
    /^192\.168\.\d+\.\d+$/.test(host);

  if (isLocal && !allowLocalHosts) {
    return {
      ok: false,
      error: `Blocked local/private host "${host}". Enable allow-local-hosts only for trusted local pages.`,
    };
  }

  return { ok: true, url: parsed.toString() };
}

function decodeHtmlEntities(input: string): string {
  return input
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/&nbsp;/gi, ' ');
}

function parseTagAttrs(attrText: string): Record<string, string> {
  const attrs: Record<string, string> = {};
  const attrRe = /([a-zA-Z0-9:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let match: RegExpExecArray | null;
  while ((match = attrRe.exec(attrText)) !== null) {
    const key = match[1].toLowerCase();
    const val = match[2] ?? match[3] ?? match[4] ?? '';
    attrs[key] = decodeHtmlEntities(val);
  }
  return attrs;
}

function resolveHref(baseUrl: string, href: string): string {
  if (!baseUrl) return href;
  try {
    return new URL(href, baseUrl).toString();
  } catch {
    return href;
  }
}

function isBoilerplateAttrs(attrs: Record<string, string>): boolean {
  const role = (attrs.role ?? '').toLowerCase();
  if (role === 'navigation' || role === 'banner' || role === 'complementary' || role === 'contentinfo') {
    return true;
  }
  if ((attrs['aria-hidden'] ?? '').toLowerCase() === 'true') {
    return true;
  }
  return BOILERPLATE_HINT_RE.test(`${attrs.id ?? ''} ${attrs.class ?? ''}`);
}

export function optimizeHtmlToMarkdown(
  rawHtml: string,
  options?: {
    baseUrl?: string;
    maxChars?: number;
    stripBoilerplate?: boolean;
  },
): OptimizedPageResult {
  const baseUrl = options?.baseUrl ?? '';
  const maxChars = options?.maxChars ?? 6000;
  const stripBoilerplate = options?.stripBoilerplate ?? true;

  const titleMatch = rawHtml.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
  const title = titleMatch ? decodeHtmlEntities(titleMatch[1].replace(/\s+/g, ' ').trim()) : '';

  const tokenRe = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/?([a-zA-Z][a-zA-Z0-9-]*)([^>]*)>|([^<]+)/gi;
  const parts: string[] = [];
  const skipStack: string[] = [];
  const listStack: Array<'ul' | 'ol'> = [];
  const orderedCounters: number[] = [];
  let inPre = false;
  let inCode = false;
  let strippedBlocks = 0;
  let activeHref: string | null = null;
  let linkBuffer: string[] = [];

  const emit = (chunk: string) => {
    if (skipStack.length > 0) return;
    if (activeHref !== null) {
      linkBuffer.push(chunk);
    } else {
      parts.push(chunk);
    }
  };

  let match: RegExpExecArray | null;
  while ((match = tokenRe.exec(rawHtml)) !== null) {
    const full = match[0];
    if (full.startsWith('<!--') || /^<!doctype/i.test(full)) continue;

    if (match[3] !== undefined) {
      const text = decodeHtmlEntities(match[3]);
      if (inPre) {
        emit(text);
      } else {
        const cleaned = text.replace(/\s+/g, ' ');
        if (cleaned) emit(cleaned);
      }
      continue;
    }

    const isClose = full.startsWith('</');
    const tag = (match[1] ?? '').toLowerCase();
    const attrText = match[2] ?? '';
    const selfClosing = full.endsWith('/>') || VOID_TAGS.has(tag);

    if (isClose) {
      if (skipStack.length > 0) {
        if (skipStack[skipStack.length - 1] === tag) {
          skipStack.pop();
        } else {
          const idx = skipStack.lastIndexOf(tag);
          if (idx !== -1) skipStack.splice(idx);
        }
        continue;
      }

      if (tag === 'pre') {
        inPre = false;
        emit('\n```\n\n');
      } else if (tag === 'code' && inCode) {
        inCode = false;
        emit('`');
      } else if (tag === 'strong' || tag === 'b') {
        emit('**');
      } else if (tag === 'em' || tag === 'i') {
        emit('*');
      } else if (tag === 'ul') {
        if (listStack[listStack.length - 1] === 'ul') listStack.pop();
        emit('\n');
      } else if (tag === 'ol') {
        if (listStack[listStack.length - 1] === 'ol') {
          listStack.pop();
          orderedCounters.pop();
        }
        emit('\n');
      } else if (tag === 'th' || tag === 'td') {
        emit(' | ');
      } else if (/^h[1-6]$/.test(tag) || tag === 'p' || tag === 'blockquote') {
        emit('\n\n');
      } else if (tag === 'a' && activeHref !== null) {
        const label = linkBuffer.join('').replace(/\s+/g, ' ').trim();
        const href = activeHref;
        activeHref = null;
        linkBuffer = [];
        if (label) emit(`[${label}](${href})`);
      }
      continue;
    }

    const attrs = parseTagAttrs(attrText);

    if (skipStack.length > 0) {
      if (!selfClosing) skipStack.push(tag);
      continue;
    }

    if (BLOCKED_TAGS.has(tag)) {
      strippedBlocks += 1;
      if (!selfClosing) skipStack.push(tag);
      continue;
    }

    if (stripBoilerplate && (BOILERPLATE_TAGS.has(tag) || isBoilerplateAttrs(attrs))) {
      strippedBlocks += 1;
      if (!selfClosing) skipStack.push(tag);
      continue;
    }

    if (/^h[1-6]$/.test(tag)) {
      emit(`\n\n${'#'.repeat(Number(tag[1]))} `);
    } else if (tag === 'p' || tag === 'div' || tag === 'section' || tag === 'article' || tag === 'main') {
      emit('\n\n');
    } else if (tag === 'br') {
      emit('\n');
    } else if (tag === 'hr') {
      emit('\n\n---\n\n');
    } else if (tag === 'blockquote') {
      emit('\n\n> ');
    } else if (tag === 'pre') {
      inPre = true;
      emit('\n\n```\n');
    } else if (tag === 'code' && !inPre) {
      inCode = true;
      emit('`');
    } else if (tag === 'strong' || tag === 'b') {
      emit('**');
    } else if (tag === 'em' || tag === 'i') {
      emit('*');
    } else if (tag === 'ul') {
      listStack.push('ul');
      emit('\n');
    } else if (tag === 'ol') {
      listStack.push('ol');
      orderedCounters.push(0);
      emit('\n');
    } else if (tag === 'li') {
      const indent = '  '.repeat(Math.max(0, listStack.length - 1));
      if (listStack[listStack.length - 1] === 'ol') {
        orderedCounters[orderedCounters.length - 1] += 1;
        emit(`\n${indent}${orderedCounters[orderedCounters.length - 1]}. `);
      } else {
        emit(`\n${indent}- `);
      }
    } else if (tag === 'tr') {
      emit('\n| ');
    } else if (tag === 'a') {
      const href = (attrs.href ?? '').trim();
      if (href && !/^(javascript:|mailto:|#)/i.test(href)) {
        activeHref = resolveHref(baseUrl, href);
        linkBuffer = [];
      }
    }
  }

  const lines = parts.join('').split('\n').map((l) => l.replace(/\s+$/, ''));
  const collapsed: string[] = [];
  let blankStreak = 0;
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      blankStreak += 1;
      if (blankStreak <= 1 && collapsed.length > 0) {
        collapsed.push('');
      }
      continue;
    }
    if (trimmed === '|' || trimmed === '-') continue;
    blankStreak = 0;
    collapsed.push(line.startsWith('  ') ? line : trimmed);
  }

  let markdown = collapsed.join('\n').trim();
  let truncated = false;
  if (markdown.length > maxChars) {
    let cutoff = markdown.lastIndexOf('\n\n', maxChars);
    if (cutoff < Math.floor(maxChars / 2)) {
      cutoff = markdown.lastIndexOf(' ', maxChars);
    }
    if (cutoff <= 0) cutoff = maxChars;
    markdown = `${markdown.slice(0, cutoff).trimEnd()}\n\n... [truncated for context budget]`;
    truncated = true;
  }

  const rawChars = rawHtml.length;
  const cleanChars = markdown.length;
  const reductionPct =
    rawChars > 0 ? Math.round(Math.max(0, (1 - cleanChars / rawChars) * 100) * 10) / 10 : 0;

  return {
    title,
    markdown,
    stats: {
      rawChars,
      cleanChars,
      rawTokens: estimateTokens(rawHtml),
      cleanTokens: estimateTokens(markdown),
      reductionPct,
      truncated,
      strippedBlocks,
    },
  };
}

export function buildDomTree(rawHtml: string, maxDepth = 5, maxNodes = 80): DomNode {
  const root: DomNode = {
    uid: 'node-0',
    tag: 'document',
    depth: 0,
    nodeId: '',
    classes: [],
    href: '',
    role: '',
    textPreview: '',
    selector: 'document',
    children: [],
  };

  const stack: DomNode[] = [root];
  const tokenRe = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/?([a-zA-Z][a-zA-Z0-9-]*)([^>]*)>|([^<]+)/gi;
  let count = 0;
  let match: RegExpExecArray | null;

  while ((match = tokenRe.exec(rawHtml)) !== null) {
    const full = match[0];
    if (full.startsWith('<!--') || /^<!doctype/i.test(full)) continue;

    if (match[3] !== undefined) {
      const current = stack[stack.length - 1];
      if (current && current !== root && !current.textPreview) {
        const clean = decodeHtmlEntities(match[3]).replace(/\s+/g, ' ').trim();
        if (clean) current.textPreview = clean.slice(0, 72);
      }
      continue;
    }

    const isClose = full.startsWith('</');
    const tag = (match[1] ?? '').toLowerCase();
    const selfClosing = full.endsWith('/>') || VOID_TAGS.has(tag);

    if (isClose) {
      if (stack.length > 1) stack.pop();
      continue;
    }

    if (tag === 'style' || tag === 'script' || tag === 'meta' || tag === 'link') {
      if (!selfClosing) {
        const parent = stack[stack.length - 1];
        stack.push(parent);
      }
      continue;
    }

    const parent = stack[stack.length - 1];
    if (stack.length - 1 < maxDepth && count < maxNodes) {
      count += 1;
      const attrs = parseTagAttrs(match[2] ?? '');
      const nodeId = attrs.id ?? '';
      const classes = (attrs.class ?? '').split(/\s+/).filter(Boolean).slice(0, 4);
      const selector = nodeId
        ? `${tag}#${nodeId}`
        : classes.length > 0
          ? `${tag}.${classes.join('.')}`
          : tag;
      const node: DomNode = {
        uid: `node-${count}`,
        tag,
        depth: stack.length,
        nodeId,
        classes,
        href: (attrs.href ?? '').slice(0, 120),
        role: attrs.role ?? '',
        textPreview: '',
        selector,
        children: [],
      };
      parent.children.push(node);
      if (!selfClosing) stack.push(node);
    } else if (!selfClosing) {
      stack.push(parent);
    }
  }

  return root;
}

export function flattenDomNodes(
  root: DomNode,
  filter: DomFilterKind,
  query = '',
): DomNode[] {
  const q = query.trim().toLowerCase();
  const out: DomNode[] = [];

  const matchesFilter = (node: DomNode): boolean => {
    if (node.tag === 'document') return false;
    switch (filter) {
      case 'headings':
        return /^h[1-6]$/.test(node.tag);
      case 'links':
        return node.tag === 'a';
      case 'landmarks':
        return ['main', 'nav', 'aside', 'footer', 'header', 'section', 'article'].includes(node.tag);
      case 'code':
        return node.tag === 'pre' || node.tag === 'code';
      case 'all':
        return true;
    }
  };

  const visit = (node: DomNode) => {
    if (matchesFilter(node)) {
      if (
        !q ||
        node.selector.toLowerCase().includes(q) ||
        node.textPreview.toLowerCase().includes(q) ||
        node.href.toLowerCase().includes(q)
      ) {
        out.push(node);
      }
    }
    for (const child of node.children) {
      visit(child);
    }
  };

  visit(root);
  return out;
}

export function findSamplePage(url: string): SampleWebPage | undefined {
  const cleaned = url.trim().replace(/\/+$/, '').toLowerCase();
  return LOCAL_SAMPLE_PAGES.find(
    (p) => p.url.replace(/\/+$/, '').toLowerCase() === cleaned,
  );
}

export function detectEyesOnIntent(utterance: string): EyesOnDecision {
  const cleaned = utterance.trim();
  if (!cleaned) {
    return { shouldNavigate: false, targetUrl: null, reason: 'Empty conversation turn.', confidence: 0 };
  }

  // Match explicit URLs first
  const urlMatch = cleaned.match(/https?:\/\/[^\s<>\"')]+/i);
  if (urlMatch) {
    const check = normalizeBrowserUrl(urlMatch[0].replace(/[.,;!?]+$/, ''));
    if (check.ok) {
      return {
        shouldNavigate: true,
        targetUrl: check.url,
        reason: `Explicit URL detected: ${check.url}`,
        confidence: 0.96,
      };
    }
    return { shouldNavigate: false, targetUrl: null, reason: check.error, confidence: 0 };
  }

  // Match local bundled documentation shortcuts for 100% offline preview
  const lower = cleaned.toLowerCase();
  if (/\b(silero|vad|hysteresis|pre-roll|pre roll)\b/.test(lower)) {
    return {
      shouldNavigate: true,
      targetUrl: LOCAL_SAMPLE_PAGES[0].url,
      reason: 'Conversation references Silero VAD — opening local Silero VAD docs.',
      confidence: 0.9,
    };
  }
  if (/\b(whisper|stt|quantiz|ctranslate|tiny\.en|small\.en)\b/.test(lower)) {
    return {
      shouldNavigate: true,
      targetUrl: LOCAL_SAMPLE_PAGES[1].url,
      reason: 'Conversation references faster-whisper — opening local model guide.',
      confidence: 0.9,
    };
  }
  if (/\b(kokoro|voice|af_heart|bm_george|tts|espeak)\b/.test(lower)) {
    return {
      shouldNavigate: true,
      targetUrl: LOCAL_SAMPLE_PAGES[2].url,
      reason: 'Conversation references Kokoro-82M voices — opening local voice catalog.',
      confidence: 0.9,
    };
  }
  if (/\b(duplex|barge-in|barge in|interrupt|full-duplex)\b/.test(lower)) {
    return {
      shouldNavigate: true,
      targetUrl: LOCAL_SAMPLE_PAGES[3].url,
      reason: 'Conversation references duplex call mode — opening architecture notes.',
      confidence: 0.89,
    };
  }

  // Generic domain navigation request
  const domainMatch = cleaned.match(
    /\b(?:open|visit|go to|navigate to|load|check|browse|show me)\s+(?:the\s+)?((?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|uk|app)(?:\/[^\s,;!?]*)?)/i,
  );
  if (domainMatch) {
    const check = normalizeBrowserUrl(domainMatch[1].replace(/[.,;!?]+$/, ''));
    if (check.ok) {
      return {
        shouldNavigate: true,
        targetUrl: check.url,
        reason: `Navigation command detected for ${domainMatch[1]}.`,
        confidence: 0.86,
      };
    }
    return { shouldNavigate: false, targetUrl: null, reason: check.error, confidence: 0 };
  }

  const searchMatch = cleaned.match(/\b(?:search for|look up|find info on|research)\s+(.+)/i);
  if (searchMatch && searchMatch[1].trim()) {
    const query = searchMatch[1].trim().replace(/[.,;!?]+$/, '');
    return {
      shouldNavigate: true,
      targetUrl: `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`,
      reason: `Search intent detected for "${query}".`,
      confidence: 0.72,
    };
  }

  return {
    shouldNavigate: false,
    targetUrl: null,
    reason: 'No web navigation intent detected in this turn.',
    confidence: 0,
  };
}

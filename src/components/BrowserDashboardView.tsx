import {
  ArrowLeft,
  ArrowRight,
  Camera,
  ChevronDown,
  ChevronRight,
  Download,
  Eye,
  EyeOff,
  Globe,
  Monitor,
  RotateCw,
  Search,
  Smartphone,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  LOCAL_SAMPLE_PAGES,
  buildDomTree,
  detectEyesOnIntent,
  findSamplePage,
  flattenDomNodes,
  normalizeBrowserUrl,
  optimizeHtmlToMarkdown,
  type DomFilterKind,
  type DomNode,
} from '../lib/browserEngine';
import {
  buildBrowserCommand,
  clampBrowserMaxChars,
  type PipelineConfig,
} from '../lib/pipelineConfig';
import { CopyButton } from './CopyButton';

type ViewerTab = 'preview' | 'screenshot' | 'dom' | 'markdown';

interface HistoryEntry {
  url: string;
  at: string;
}

interface EyesOnEvent {
  id: string;
  utterance: string;
  reason: string;
  targetUrl: string | null;
  navigated: boolean;
  at: string;
}

interface BrowserDashboardViewProps {
  config: PipelineConfig;
  onChangeConfig: (next: PipelineConfig) => void;
  onOpenFile: (path: string) => void;
}

const SAMPLE_VOICE_PROMPTS = [
  'Check the Silero VAD hysteresis thresholds',
  'Open the faster-whisper model footprint guide',
  'Show me the Kokoro-82M voice catalog',
  'Explain full-duplex barge-in execution order',
];

function nowTime(): string {
  return new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function buildOfflineFallbackHtml(url: string): string {
  const safeUrl = url.replace(/[<>&"']/g, (ch) => {
    switch (ch) {
      case '<':
        return '&lt;';
      case '>':
        return '&gt;';
      case '&':
        return '&amp;';
      case '"':
        return '&quot;';
      default:
        return '&#39;';
    }
  });
  return `<!doctype html>
<html>
<head>
  <title>Offline Local Mode</title>
  <style>
    body { font-family: system-ui, sans-serif; color: #111827; margin: 0; padding: 32px; background: #f8fafc; line-height: 1.55; }
    main { max-width: 640px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e6ec; border-radius: 10px; padding: 24px; }
    h1 { font-size: 20px; margin: 0 0 8px; }
    p { font-size: 14px; color: #4b5563; margin: 0 0 12px; }
    code { font-family: ui-monospace, monospace; font-size: 12px; background: #f1f5f9; padding: 2px 6px; border-radius: 4px; color: #0f172a; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; font-size: 12px; overflow-x: auto; }
  </style>
</head>
<body>
  <main>
    <h1>Zero-proxy offline preview</h1>
    <p>This studio stays 100% local and never proxies external sites through a cloud server. To render <code>${safeUrl}</code> with Chromium and <strong>playwright-stealth</strong>, run the local Python tool directly:</p>
    <pre><code>python browser_tool.py --url "${safeUrl}" --markdown-out page.md --screenshot shot.png</code></pre>
    <p>Use one of the bundled local docs pages above to test live rendering, DOM inspection, screenshots, and Markdown context optimization right here offline.</p>
  </main>
</body>
</html>`;
}

function stripScriptsForPreview(html: string): string {
  return html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '');
}

function drawScreenshotSnapshot(
  canvas: HTMLCanvasElement,
  title: string,
  url: string,
  markdown: string,
  viewport: 'desktop' | 'mobile',
): string {
  const w = viewport === 'desktop' ? 1040 : 420;
  const h = viewport === 'desktop' ? 580 : 620;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  // Outer canvas background
  ctx.fillStyle = '#F7F8FA';
  ctx.fillRect(0, 0, w, h);

  // Card frame
  ctx.fillStyle = '#FFFFFF';
  ctx.strokeStyle = '#CBD2DC';
  ctx.lineWidth = 1.5;
  ctx.fillRect(16, 16, w - 32, h - 32);
  ctx.strokeRect(16, 16, w - 32, h - 32);

  // Browser chrome bar
  ctx.fillStyle = '#F1F4F8';
  ctx.fillRect(17, 17, w - 34, 42);
  ctx.strokeStyle = '#E2E6EC';
  ctx.beginPath();
  ctx.moveTo(16, 59);
  ctx.lineTo(w - 16, 59);
  ctx.stroke();

  // Traffic dots (subtle muted)
  ['#CBD2DC', '#CBD2DC', '#CBD2DC'].forEach((c, idx) => {
    ctx.fillStyle = c;
    ctx.beginPath();
    ctx.arc(38 + idx * 16, 38, 4.5, 0, Math.PI * 2);
    ctx.fill();
  });

  // URL pill inside capture chrome
  const barX = 96;
  const barW = Math.max(120, w - 130);
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(barX, 26, barW, 24);
  ctx.strokeStyle = '#E2E6EC';
  ctx.strokeRect(barX, 26, barW, 24);
  ctx.fillStyle = '#374151';
  ctx.font = '12px ui-monospace, SFMono-Regular, monospace';
  const maxUrlChars = viewport === 'desktop' ? 88 : 28;
  const displayUrl = url.length > maxUrlChars ? `${url.slice(0, maxUrlChars - 1)}…` : url;
  ctx.fillText(displayUrl, barX + 10, 42);

  // Rendered content lines from cleaned Markdown
  let y = 96;
  const padX = 40;
  const maxTextW = w - padX * 2;

  ctx.fillStyle = '#111827';
  ctx.font = 'bold 20px system-ui, -apple-system, sans-serif';
  ctx.fillText(title.slice(0, viewport === 'desktop' ? 68 : 28), padX, y);
  y += 26;

  ctx.strokeStyle = '#E2E6EC';
  ctx.beginPath();
  ctx.moveTo(padX, y);
  ctx.lineTo(w - padX, y);
  ctx.stroke();
  y += 24;

  const lines = markdown.split('\n');
  for (const rawLine of lines) {
    if (y > h - 54) break;
    const line = rawLine.trim();
    if (!line) {
      y += 10;
      continue;
    }
    if (line.startsWith('##')) {
      y += 6;
      ctx.fillStyle = '#1D4ED8';
      ctx.font = 'bold 14px system-ui, -apple-system, sans-serif';
      ctx.fillText(line.replace(/^#+\s*/, ''), padX, y);
      y += 22;
    } else if (line.startsWith('# ')) {
      ctx.fillStyle = '#111827';
      ctx.font = 'bold 16px system-ui, -apple-system, sans-serif';
      ctx.fillText(line.replace(/^#\s*/, ''), padX, y);
      y += 24;
    } else if (line.startsWith('```')) {
      ctx.fillStyle = '#0F172A';
      ctx.fillRect(padX, y - 10, maxTextW, 6);
      y += 8;
    } else {
      ctx.fillStyle = '#374151';
      ctx.font = line.startsWith('|')
        ? '12px ui-monospace, SFMono-Regular, monospace'
        : '13px system-ui, -apple-system, sans-serif';

      const words = line.replace(/\*\*/g, '').replace(/`/g, '').split(/\s+/);
      let current = '';
      for (const word of words) {
        const candidate = current ? `${current} ${word}` : word;
        if (ctx.measureText(candidate).width > maxTextW && current) {
          ctx.fillText(current, padX, y);
          y += 18;
          current = word;
          if (y > h - 54) break;
        } else {
          current = candidate;
        }
      }
      if (current && y <= h - 54) {
        ctx.fillText(current, padX, y);
        y += 19;
      }
    }
  }

  // Footer stamp
  ctx.fillStyle = '#6B7280';
  ctx.font = '11px ui-monospace, SFMono-Regular, monospace';
  ctx.fillText(
    `Local snapshot · ${viewport === 'desktop' ? '1280×720' : '390×844'} · ${nowTime()}`,
    padX,
    h - 26,
  );

  try {
    return canvas.toDataURL('image/png');
  } catch {
    return '';
  }
}

export function BrowserDashboardView({
  config,
  onChangeConfig,
  onOpenFile,
}: BrowserDashboardViewProps) {
  const [history, setHistory] = useState<HistoryEntry[]>([
    { url: LOCAL_SAMPLE_PAGES[0].url, at: nowTime() },
  ]);
  const [historyIndex, setHistoryIndex] = useState(0);
  const [urlInput, setUrlInput] = useState(LOCAL_SAMPLE_PAGES[0].url);
  const [urlError, setUrlError] = useState<string | null>(null);
  const [viewerTab, setViewerTab] = useState<ViewerTab>('preview');
  const [viewport, setViewport] = useState<'desktop' | 'mobile'>('desktop');
  const [domFilter, setDomFilter] = useState<DomFilterKind>('all');
  const [domQuery, setDomQuery] = useState('');
  const [selectedNodeUid, setSelectedNodeUid] = useState<string>('node-1');
  const [expandedNodes, setExpandedNodes] = useState<Set<string>>(
    () => new Set(['node-1', 'node-2', 'node-3', 'node-4', 'node-5']),
  );
  const [showRawHtml, setShowRawHtml] = useState(false);
  const [voiceInput, setVoiceInput] = useState(SAMPLE_VOICE_PROMPTS[1]);
  const [eyesLog, setEyesLog] = useState<EyesOnEvent[]>([]);
  const [screenshotDataUrl, setScreenshotDataUrl] = useState<string>('');
  const [screenshotAt, setScreenshotAt] = useState<string>('');

  const screenshotCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const activeUrl = history[historyIndex]?.url ?? LOCAL_SAMPLE_PAGES[0].url;
  const matchedSample = findSamplePage(activeUrl);
  const activeHtml = matchedSample
    ? matchedSample.rawHtml
    : buildOfflineFallbackHtml(activeUrl);
  const previewHtml = useMemo(() => stripScriptsForPreview(activeHtml), [activeHtml]);

  const optimized = useMemo(
    () =>
      optimizeHtmlToMarkdown(activeHtml, {
        baseUrl: activeUrl,
        maxChars: config.browserMaxChars,
        stripBoilerplate: config.browserStripBoilerplate,
      }),
    [activeHtml, activeUrl, config.browserMaxChars, config.browserStripBoilerplate],
  );

  const domTree = useMemo(() => buildDomTree(activeHtml, 5, 80), [activeHtml]);
  const filteredDomNodes = useMemo(
    () => flattenDomNodes(domTree, domFilter, domQuery),
    [domTree, domFilter, domQuery],
  );

  const selectedNode = useMemo<DomNode | null>(() => {
    const find = (node: DomNode): DomNode | null => {
      if (node.uid === selectedNodeUid) return node;
      for (const child of node.children) {
        const hit = find(child);
        if (hit) return hit;
      }
      return null;
    };
    return find(domTree) ?? domTree.children[0] ?? null;
  }, [domTree, selectedNodeUid]);

  const navigateTo = useCallback(
    (rawUrl: string) => {
      const check = normalizeBrowserUrl(rawUrl);
      if (!check.ok) {
        setUrlError(check.error);
        return false;
      }
      setUrlError(null);
      setUrlInput(check.url);
      setHistory((prev) => {
        const next = prev.slice(0, historyIndex + 1);
        next.push({ url: check.url, at: nowTime() });
        return next;
      });
      setHistoryIndex((idx) => idx + 1);
      setSelectedNodeUid('node-1');
      return true;
    },
    [historyIndex],
  );

  const captureScreenshot = useCallback(() => {
    const canvas = screenshotCanvasRef.current;
    if (!canvas) return;
    const url = drawScreenshotSnapshot(
      canvas,
      optimized.title || matchedSample?.title || activeUrl,
      activeUrl,
      optimized.markdown,
      viewport,
    );
    setScreenshotDataUrl(url);
    setScreenshotAt(nowTime());
  }, [activeUrl, matchedSample?.title, optimized.markdown, optimized.title, viewport]);

  useEffect(() => {
    captureScreenshot();
  }, [captureScreenshot]);

  const handleGoBack = () => {
    if (historyIndex <= 0) return;
    const nextIdx = historyIndex - 1;
    setHistoryIndex(nextIdx);
    setUrlInput(history[nextIdx].url);
    setUrlError(null);
  };

  const handleGoForward = () => {
    if (historyIndex >= history.length - 1) return;
    const nextIdx = historyIndex + 1;
    setHistoryIndex(nextIdx);
    setUrlInput(history[nextIdx].url);
    setUrlError(null);
  };

  const handleEvaluateVoiceContext = (textOverride?: string) => {
    const phrase = (textOverride ?? voiceInput).trim();
    if (!phrase) return;

    if (!config.eyesOn) {
      setEyesLog((prev) =>
        [
          {
            id: `eye-${Date.now()}`,
            utterance: phrase,
            reason: 'Eyes On mode is off — navigation skipped.',
            targetUrl: null,
            navigated: false,
            at: nowTime(),
          },
          ...prev,
        ].slice(0, 6),
      );
      return;
    }

    const decision = detectEyesOnIntent(phrase);
    let navigated = false;
    if (decision.shouldNavigate && decision.targetUrl) {
      navigated = navigateTo(decision.targetUrl);
    }

    setEyesLog((prev) =>
      [
        {
          id: `eye-${Date.now()}`,
          utterance: phrase,
          reason: decision.reason,
          targetUrl: decision.targetUrl,
          navigated,
          at: nowTime(),
        },
        ...prev,
      ].slice(0, 6),
    );
  };

  const toggleExpand = (uid: string) => {
    setExpandedNodes((prev) => {
      const next = new Set(prev);
      if (next.has(uid)) next.delete(uid);
      else next.add(uid);
      return next;
    });
  };

  const renderTree = (node: DomNode): React.ReactNode => {
    if (node.tag === 'document') {
      return node.children.map((child) => renderTree(child));
    }
    const hasKids = node.children.length > 0;
    const expanded = expandedNodes.has(node.uid);
    const isSelected = selectedNode?.uid === node.uid;

    return (
      <div key={node.uid}>
        <div
          className={`flex items-center gap-1.5 py-1 pr-2 rounded-md text-xs cursor-pointer transition-colors ${
            isSelected ? 'bg-[#EFF6FF] text-[#1D4ED8]' : 'hover:bg-[#F1F4F8] text-[#111827]'
          }`}
          style={{ paddingLeft: `${Math.max(4, (node.depth - 1) * 14 + 6)}px` }}
          onClick={() => setSelectedNodeUid(node.uid)}
        >
          {hasKids ? (
            <button
              type="button"
              aria-label={expanded ? `Collapse ${node.tag}` : `Expand ${node.tag}`}
              onClick={(e) => {
                e.stopPropagation();
                toggleExpand(node.uid);
              }}
              className="p-0.5 text-[#6B7280] hover:text-[#111827] cursor-pointer"
            >
              {expanded ? (
                <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
              )}
            </button>
          ) : (
            <span className="w-4 inline-block shrink-0" aria-hidden="true" />
          )}
          <span className="font-mono font-semibold text-[#1D4ED8]">&lt;{node.tag}&gt;</span>
          {node.nodeId && (
            <span className="font-mono text-[#0F766E]">#{node.nodeId}</span>
          )}
          {node.classes.length > 0 && (
            <span className="font-mono text-[#6B7280] truncate">
              .{node.classes.join('.')}
            </span>
          )}
          {node.textPreview && (
            <span className="text-[#4B5563] truncate ml-1">&ldquo;{node.textPreview}&rdquo;</span>
          )}
        </div>
        {hasKids && expanded && node.children.map((child) => renderTree(child))}
      </div>
    );
  };

  const browserCmd = buildBrowserCommand(config, activeUrl);
  const budgetPct = Math.min(
    100,
    Math.round((optimized.stats.cleanChars / Math.max(1, config.browserMaxChars)) * 100),
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="text-2xl sm:text-3xl font-bold tracking-[-0.02em] text-[#111827]">
            Local Browser &amp; Context Optimizer
          </h1>
          <p className="text-sm text-[#4B5563] max-w-2xl">
            Lightweight playwright-stealth dashboard that converts rendered pages into cleaned Markdown for your local model, with DOM inspection, screenshots, and Eyes-On auto-navigation.
          </p>
        </div>

        <button
          type="button"
          data-testid="eyes-on-toggle"
          aria-pressed={config.eyesOn}
          onClick={() => onChangeConfig({ ...config, eyesOn: !config.eyesOn })}
          className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-lg border transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
            config.eyesOn
              ? 'bg-[#1D4ED8] text-white border-[#1D4ED8] hover:bg-[#1E40AF]'
              : 'bg-white text-[#374151] border-[#CBD2DC] hover:bg-[#F1F4F8]'
          }`}
        >
          {config.eyesOn ? (
            <Eye className="w-4 h-4" aria-hidden="true" />
          ) : (
            <EyeOff className="w-4 h-4" aria-hidden="true" />
          )}
          <span>{config.eyesOn ? 'Eyes On: Auto-navigate' : 'Eyes Off: Manual'}</span>
        </button>
      </div>

      {/* URL Bar + Quick Local Pages */}
      <section className="bg-white border border-[#E2E6EC] rounded-xl p-4 space-y-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            navigateTo(urlInput);
          }}
          className="flex flex-wrap sm:flex-nowrap items-center gap-2"
        >
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              aria-label="Back"
              disabled={historyIndex <= 0}
              onClick={handleGoBack}
              className="h-9 w-9 inline-flex items-center justify-center rounded-lg border border-[#E2E6EC] bg-white text-[#374151] hover:bg-[#F1F4F8] disabled:opacity-40 disabled:cursor-not-allowed shrink-0 cursor-pointer"
            >
              <ArrowLeft className="w-4 h-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              aria-label="Forward"
              disabled={historyIndex >= history.length - 1}
              onClick={handleGoForward}
              className="h-9 w-9 inline-flex items-center justify-center rounded-lg border border-[#E2E6EC] bg-white text-[#374151] hover:bg-[#F1F4F8] disabled:opacity-40 disabled:cursor-not-allowed shrink-0 cursor-pointer"
            >
              <ArrowRight className="w-4 h-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              aria-label="Reload snapshot"
              onClick={captureScreenshot}
              className="h-9 w-9 inline-flex items-center justify-center rounded-lg border border-[#E2E6EC] bg-white text-[#374151] hover:bg-[#F1F4F8] shrink-0 cursor-pointer"
            >
              <RotateCw className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>

          <div className="relative flex-1 basis-[200px] min-w-0">
            <Globe
              className="w-4 h-4 text-[#6B7280] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <label htmlFor="browser-url-input" className="sr-only">
              Target URL
            </label>
            <input
              id="browser-url-input"
              type="text"
              value={urlInput}
              onChange={(e) => {
                setUrlInput(e.target.value);
                if (urlError) setUrlError(null);
              }}
              placeholder="https://docs.python.org/3/"
              className="w-full h-9 pl-9 pr-3 text-xs font-mono bg-[#F7F8FA] border border-[#CBD2DC] rounded-lg text-[#111827] focus:bg-white focus:border-[#1D4ED8]"
            />
          </div>

          <button
            type="submit"
            className="h-9 px-4 text-xs font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Go
          </button>
        </form>

        {urlError && (
          <p role="alert" className="text-xs text-[#B91C1C]">
            {urlError}
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-[#6B7280]">Offline pages:</span>
          {LOCAL_SAMPLE_PAGES.map((page) => {
            const active = page.url === activeUrl;
            return (
              <button
                key={page.url}
                type="button"
                onClick={() => navigateTo(page.url)}
                className={`px-2.5 py-1 rounded-md font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                    : 'text-[#4B5563] hover:text-[#111827] hover:bg-[#F1F4F8]'
                }`}
              >
                {page.shortLabel}
              </button>
            );
          })}
        </div>
      </section>

      {/* Main 2-column workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left: Viewer Tabs */}
        <section className="lg:col-span-8 bg-white border border-[#E2E6EC] rounded-xl flex flex-col overflow-hidden">
          <div className="px-4 py-3 border-b border-[#E2E6EC] flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-1 p-1 bg-[#F1F4F8] rounded-lg overflow-x-auto max-w-full" role="tablist" aria-label="Browser views">
              {(
                [
                  { id: 'preview', label: 'Live Preview' },
                  { id: 'screenshot', label: 'Screenshot' },
                  { id: 'dom', label: 'DOM Inspector' },
                  { id: 'markdown', label: 'Markdown Context' },
                ] as const
              ).map((tab) => {
                const active = viewerTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setViewerTab(tab.id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                      active
                        ? 'bg-white text-[#111827] shadow-xs'
                        : 'text-[#4B5563] hover:text-[#111827]'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            {(viewerTab === 'preview' || viewerTab === 'screenshot') && (
              <div className="flex items-center gap-1 text-xs">
                <button
                  type="button"
                  aria-label="Desktop viewport"
                  aria-pressed={viewport === 'desktop'}
                  onClick={() => setViewport('desktop')}
                  className={`p-1.5 rounded-md cursor-pointer ${
                    viewport === 'desktop'
                      ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                      : 'text-[#6B7280] hover:text-[#111827]'
                  }`}
                >
                  <Monitor className="w-4 h-4" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  aria-label="Mobile viewport"
                  aria-pressed={viewport === 'mobile'}
                  onClick={() => setViewport('mobile')}
                  className={`p-1.5 rounded-md cursor-pointer ${
                    viewport === 'mobile'
                      ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                      : 'text-[#6B7280] hover:text-[#111827]'
                  }`}
                >
                  <Smartphone className="w-4 h-4" aria-hidden="true" />
                </button>
              </div>
            )}
          </div>

          {/* Offscreen canvas used to rasterize local PNG screenshot previews */}
          <canvas ref={screenshotCanvasRef} className="hidden" aria-hidden="true" />

          <div className="flex-1 p-4 sm:p-5 bg-[#F7F8FA]">
            {viewerTab === 'preview' && (
              <div className="flex justify-center">
                <div
                  className={`bg-white border border-[#CBD2DC] rounded-lg overflow-hidden w-full transition-all duration-150 ${
                    viewport === 'mobile' ? 'max-w-[390px]' : 'max-w-full'
                  }`}
                >
                  <div className="px-3 py-2 border-b border-[#E2E6EC] bg-[#F1F4F8] flex items-center justify-between gap-2 text-[11px] font-mono text-[#4B5563]">
                    <span className="truncate">{activeUrl}</span>
                    <span className="shrink-0">{viewport === 'desktop' ? '1280×720' : '390×844'}</span>
                  </div>
                  <iframe
                    title="Sandboxed local page preview"
                    sandbox=""
                    srcDoc={previewHtml}
                    className="w-full h-[500px] bg-white border-0 block"
                  />
                </div>
              </div>
            )}

            {viewerTab === 'screenshot' && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <p className="text-xs text-[#4B5563] tabular-nums">
                    Local preview snapshot · {viewport === 'desktop' ? '1280×720' : '390×844'}
                    {screenshotAt ? ` · Captured ${screenshotAt}` : ''}
                  </p>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={captureScreenshot}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#111827] bg-white border border-[#CBD2DC] hover:bg-[#F1F4F8] rounded-lg cursor-pointer"
                    >
                      <Camera className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Capture Snapshot</span>
                    </button>
                    {screenshotDataUrl && (
                      <a
                        href={screenshotDataUrl}
                        download="local-browser-snapshot.png"
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg"
                      >
                        <Download className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Download PNG</span>
                      </a>
                    )}
                  </div>
                </div>

                <div className="flex justify-center bg-white border border-[#E2E6EC] rounded-lg p-3">
                  {screenshotDataUrl ? (
                    <img
                      src={screenshotDataUrl}
                      alt={`Local screenshot preview of ${activeUrl}`}
                      className={`rounded border border-[#E2E6EC] h-auto ${
                        viewport === 'mobile' ? 'max-w-[360px] w-full' : 'w-full'
                      }`}
                    />
                  ) : (
                    <p className="text-xs text-[#6B7280] py-12">Generating local preview snapshot...</p>
                  )}
                </div>
              </div>
            )}

            {viewerTab === 'dom' && (
              <div className="space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-1">
                    {(
                      [
                        { id: 'all', label: 'All' },
                        { id: 'headings', label: 'Headings' },
                        { id: 'links', label: 'Links' },
                        { id: 'landmarks', label: 'Landmarks' },
                        { id: 'code', label: 'Code' },
                      ] as const
                    ).map((f) => (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => setDomFilter(f.id)}
                        className={`px-2.5 py-1 text-xs font-medium rounded-md cursor-pointer ${
                          domFilter === f.id
                            ? 'bg-[#1D4ED8] text-white'
                            : 'bg-white border border-[#E2E6EC] text-[#4B5563] hover:text-[#111827]'
                        }`}
                      >
                        {f.label}
                      </button>
                    ))}
                  </div>
                  <div className="relative sm:w-52">
                    <Search
                      className="w-3.5 h-3.5 text-[#6B7280] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                      aria-hidden="true"
                    />
                    <input
                      type="text"
                      value={domQuery}
                      onChange={(e) => setDomQuery(e.target.value)}
                      placeholder="Filter selector or text"
                      aria-label="Filter DOM nodes"
                      className="w-full h-8 pl-8 pr-2.5 text-xs bg-white border border-[#CBD2DC] rounded-lg text-[#111827] focus:border-[#1D4ED8]"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-12 gap-4">
                  <div className="md:col-span-7 bg-white border border-[#E2E6EC] rounded-lg p-3 max-h-[380px] overflow-y-auto">
                    {domFilter === 'all' && !domQuery.trim() ? (
                      renderTree(domTree)
                    ) : filteredDomNodes.length === 0 ? (
                      <p className="text-xs text-[#6B7280] p-3">No matching DOM nodes found.</p>
                    ) : (
                      <div className="space-y-1">
                        {filteredDomNodes.map((node) => (
                          <button
                            key={node.uid}
                            type="button"
                            onClick={() => setSelectedNodeUid(node.uid)}
                            className={`w-full text-left px-2.5 py-1.5 rounded-md text-xs flex items-center gap-2 cursor-pointer ${
                              selectedNode?.uid === node.uid
                                ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                                : 'hover:bg-[#F1F4F8] text-[#111827]'
                            }`}
                          >
                            <span className="font-mono font-semibold shrink-0">{node.selector}</span>
                            {node.textPreview && (
                              <span className="text-[#4B5563] truncate">{node.textPreview}</span>
                            )}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="md:col-span-5 bg-white border border-[#E2E6EC] rounded-lg p-4 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-xs font-semibold uppercase tracking-wide text-[#6B7280]">
                        Node Details
                      </h3>
                      {selectedNode && (
                        <CopyButton
                          text={selectedNode.selector}
                          label="Copy selector"
                          ariaLabel="Copy CSS selector"
                        />
                      )}
                    </div>
                    {selectedNode ? (
                      <dl className="space-y-2 text-xs">
                        <div className="flex justify-between gap-2">
                          <dt className="text-[#6B7280]">Tag</dt>
                          <dd className="font-mono font-semibold text-[#111827]">&lt;{selectedNode.tag}&gt;</dd>
                        </div>
                        <div className="flex justify-between gap-2">
                          <dt className="text-[#6B7280]">Selector</dt>
                          <dd className="font-mono text-[#1D4ED8] truncate">{selectedNode.selector}</dd>
                        </div>
                        {selectedNode.role && (
                          <div className="flex justify-between gap-2">
                            <dt className="text-[#6B7280]">Role</dt>
                            <dd className="font-mono text-[#111827]">{selectedNode.role}</dd>
                          </div>
                        )}
                        {selectedNode.href && (
                          <div className="space-y-0.5">
                            <dt className="text-[#6B7280]">Href</dt>
                            <dd className="font-mono text-[11px] text-[#0F766E] break-all">{selectedNode.href}</dd>
                          </div>
                        )}
                        {selectedNode.textPreview && (
                          <div className="space-y-0.5 pt-1 border-t border-[#E2E6EC]">
                            <dt className="text-[#6B7280]">Text Preview</dt>
                            <dd className="text-[#111827] leading-relaxed">{selectedNode.textPreview}</dd>
                          </div>
                        )}
                      </dl>
                    ) : (
                      <p className="text-xs text-[#6B7280]">Select a node to inspect attributes.</p>
                    )}
                  </div>
                </div>
              </div>
            )}

            {viewerTab === 'markdown' && (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => setShowRawHtml(false)}
                      className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                        !showRawHtml
                          ? 'bg-[#1D4ED8] text-white'
                          : 'bg-white border border-[#E2E6EC] text-[#4B5563]'
                      }`}
                    >
                      Cleaned Markdown
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowRawHtml(true)}
                      className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                        showRawHtml
                          ? 'bg-[#1D4ED8] text-white'
                          : 'bg-white border border-[#E2E6EC] text-[#4B5563]'
                      }`}
                    >
                      Raw HTML ({optimized.stats.rawChars} chars)
                    </button>
                  </div>
                  <CopyButton
                    text={showRawHtml ? activeHtml : optimized.markdown}
                    label="Copy"
                    ariaLabel={showRawHtml ? 'Copy raw HTML' : 'Copy cleaned Markdown'}
                  />
                </div>
                <pre
                  data-testid="browser-markdown-output"
                  className="bg-white border border-[#E2E6EC] rounded-lg p-4 font-mono text-xs leading-relaxed text-[#111827] whitespace-pre-wrap break-words max-h-[440px] overflow-y-auto"
                >
                  {showRawHtml ? activeHtml : optimized.markdown}
                </pre>
              </div>
            )}
          </div>
        </section>

        {/* Right sidebar: Optimizer + Eyes-On Voice Context + CLI */}
        <aside className="lg:col-span-4 flex flex-col gap-5">
          {/* Context-Window Optimizer */}
          <div className="bg-white border border-[#E2E6EC] rounded-xl p-5 space-y-4">
            <div className="flex items-baseline justify-between gap-2">
              <h2 className="text-base font-semibold text-[#111827]">Context Optimizer</h2>
              <span
                data-testid="optimizer-reduction-pct"
                className="font-mono text-sm font-semibold text-[#0F766E] tabular-nums"
              >
                -{optimized.stats.reductionPct.toFixed(1)}%
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs border-y border-[#E2E6EC] py-3 tabular-nums">
              <div>
                <p className="text-[#6B7280]">Raw HTML</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-[#111827]">
                  {optimized.stats.rawTokens} tok
                </p>
                <p className="text-[#6B7280]">{optimized.stats.rawChars} chars</p>
              </div>
              <div>
                <p className="text-[#6B7280]">Cleaned Markdown</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-[#0F766E]">
                  {optimized.stats.cleanTokens} tok
                </p>
                <p className="text-[#6B7280]">{optimized.stats.cleanChars} chars</p>
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs text-[#4B5563] tabular-nums">
                <span>Context budget used</span>
                <span className="font-mono">{budgetPct}%</span>
              </div>
              <div className="h-2 rounded-full bg-[#F1F4F8] overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all ${
                    optimized.stats.truncated ? 'bg-[#B91C1C]' : 'bg-[#1D4ED8]'
                  }`}
                  style={{ width: `${budgetPct}%` }}
                />
              </div>
              <p className="text-[11px] text-[#6B7280] tabular-nums">
                Stripped {optimized.stats.strippedBlocks} boilerplate/script blocks
                {optimized.stats.truncated ? ' · Truncated at paragraph boundary' : ''}
              </p>
            </div>

            <div className="space-y-2 pt-1">
              <label
                htmlFor="browser-max-chars"
                className="flex items-center justify-between text-xs font-medium text-[#374151]"
              >
                <span>Max Markdown Chars</span>
                <span className="font-mono tabular-nums text-[#111827]">
                  {config.browserMaxChars}
                </span>
              </label>
              <input
                id="browser-max-chars"
                type="range"
                min="600"
                max="16000"
                step="200"
                value={config.browserMaxChars}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    browserMaxChars: clampBrowserMaxChars(Number(e.target.value)),
                  })
                }
                className="w-full accent-[#1D4ED8] cursor-pointer"
              />
            </div>

            <label className="inline-flex items-center gap-2 text-xs text-[#374151] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={config.browserStripBoilerplate}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    browserStripBoilerplate: e.target.checked,
                  })
                }
                className="w-3.5 h-3.5 rounded accent-[#1D4ED8]"
              />
              <span>Strip nav, footer, ads, and cookie banners</span>
            </label>
          </div>

          {/* Eyes-On Conversation Context */}
          <div className="bg-white border border-[#E2E6EC] rounded-xl p-5 space-y-3">
            <h2 className="text-base font-semibold text-[#111827]">Eyes-On Voice Context</h2>
            <p className="text-xs text-[#4B5563]">
              Send a spoken phrase to test auto-navigation based on conversation context.
            </p>
            <div className="flex gap-2">
              <label htmlFor="eyes-on-input" className="sr-only">
                Simulated voice turn
              </label>
              <input
                id="eyes-on-input"
                type="text"
                value={voiceInput}
                onChange={(e) => setVoiceInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    handleEvaluateVoiceContext();
                  }
                }}
                placeholder="Open faster-whisper docs..."
                className="flex-1 min-w-0 h-9 px-3 text-xs bg-[#F7F8FA] border border-[#CBD2DC] rounded-lg text-[#111827] focus:bg-white focus:border-[#1D4ED8]"
              />
              <button
                type="button"
                onClick={() => handleEvaluateVoiceContext()}
                className="h-9 px-3 text-xs font-medium text-[#1D4ED8] bg-[#EFF6FF] hover:bg-[#DBEAFE] rounded-lg whitespace-nowrap shrink-0 cursor-pointer"
              >
                Send
              </button>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_VOICE_PROMPTS.slice(0, 3).map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => {
                    setVoiceInput(prompt);
                    handleEvaluateVoiceContext(prompt);
                  }}
                  className="text-[11px] text-[#4B5563] hover:text-[#1D4ED8] underline underline-offset-2 cursor-pointer"
                >
                  &ldquo;{prompt.split(' ').slice(0, 3).join(' ')}…&rdquo;
                </button>
              ))}
            </div>

            {eyesLog.length > 0 && (
              <div className="border-t border-[#E2E6EC] pt-3 space-y-2 max-h-[160px] overflow-y-auto">
                {eyesLog.map((item) => (
                  <div key={item.id} className="text-[11px] space-y-0.5">
                    <div className="flex justify-between gap-2">
                      <span className="font-medium text-[#111827] truncate">
                        &ldquo;{item.utterance}&rdquo;
                      </span>
                      <span className="font-mono text-[#6B7280] shrink-0 tabular-nums">
                        {item.at}
                      </span>
                    </div>
                    <p className={item.navigated ? 'text-[#0F766E]' : 'text-[#6B7280]'}>
                      {item.reason}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Local CLI Card */}
          <div className="bg-white border border-[#E2E6EC] rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-[#111827]">Run Locally</h3>
              <CopyButton text={browserCmd} label="Copy" ariaLabel="Copy browser tool CLI command" />
            </div>
            <code
              data-testid="browser-cli-command"
              className="block font-mono text-[11px] leading-relaxed text-[#111827] bg-[#F7F8FA] border border-[#E2E6EC] rounded-lg p-3 whitespace-pre-wrap break-words tabular-nums"
            >
              {browserCmd}
            </code>
            <button
              type="button"
              onClick={() => onOpenFile('browser_tool.py')}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] cursor-pointer"
            >
              <span>Open browser_tool.py</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
}

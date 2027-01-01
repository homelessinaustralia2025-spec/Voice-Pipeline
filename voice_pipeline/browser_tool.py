"""Lightweight local headless browser tool built on playwright-stealth.

Gives a local voice/LLM pipeline access to render web pages, extract
context-window-optimized Markdown instead of raw HTML, inspect DOM structure,
capture screenshots, and optionally auto-navigate ("eyes on" mode) from live
conversation context. Runs 100% locally with zero cloud proxies.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ipaddress
import json
import re
import socket
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus, urljoin, urlparse


class BrowserToolError(RuntimeError):
    """Base error raised by the local stealth browser wrapper."""


class InvalidURLError(BrowserToolError):
    """Raised when a target URL uses a disallowed scheme or private host."""


class BrowserDependencyError(BrowserToolError):
    """Raised when playwright or playwright-stealth is not installed."""


_BLOCKED_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "iframe",
        "object",
        "embed",
        "head",
    }
)

_BOILERPLATE_TAGS = frozenset({"nav", "footer", "aside", "form"})

_BOILERPLATE_HINT_RE = re.compile(
    r"\b(cookie|consent|banner|modal|popup|newsletter|promo|ad-|ads-|advert|"
    r"sidebar|social-share|share-bar|breadcrumbs?|tracking|subscribe)\b",
    re.IGNORECASE,
)

_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
_DOMAIN_RE = re.compile(
    r"\b(?:open|visit|go to|navigate to|load|check|browse|show me)\s+"
    r"(?:the\s+)?((?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|edu|gov|co|uk|app)(?:/[^\s,;!?]*)?)",
    re.IGNORECASE,
)
_SEARCH_RE = re.compile(
    r"\b(?:search for|look up|find info on|google|research)\s+(.+)",
    re.IGNORECASE,
)


@dataclass
class BrowserConfig:
    """Runtime settings for the local headless stealth browser."""

    headless: bool = True
    viewport_width: int = 1280
    viewport_height: int = 720
    timeout_ms: int = 20000
    max_markdown_chars: int = 6000
    strip_boilerplate: bool = True
    block_heavy_assets: bool = True
    allow_local_hosts: bool = False
    eyes_on: bool = False
    user_agent: str = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )

    def validate(self) -> None:
        if self.viewport_width < 320 or self.viewport_width > 3840:
            raise ValueError("viewport_width must be between 320 and 3840.")
        if self.viewport_height < 240 or self.viewport_height > 2160:
            raise ValueError("viewport_height must be between 240 and 2160.")
        if self.timeout_ms < 1000 or self.timeout_ms > 120000:
            raise ValueError("timeout_ms must be between 1000 and 120000.")
        if self.max_markdown_chars < 400 or self.max_markdown_chars > 64000:
            raise ValueError("max_markdown_chars must be between 400 and 64000.")


@dataclass
class OptimizationStats:
    """Measures context-window savings from HTML -> cleaned Markdown."""

    raw_chars: int
    clean_chars: int
    raw_tokens_est: int
    clean_tokens_est: int
    reduction_pct: float
    truncated: bool
    stripped_blocks: int


@dataclass
class DOMNodeSummary:
    """Compact JSON-serializable DOM node for inspection without raw HTML dumps."""

    tag: str
    depth: int
    node_id: str = ""
    classes: list[str] = field(default_factory=list)
    href: str = ""
    role: str = ""
    text_preview: str = ""
    child_count: int = 0
    children: list["DOMNodeSummary"] = field(default_factory=list)


@dataclass
class NavigationDecision:
    """Result of evaluating a spoken utterance in 'eyes on' mode."""

    should_navigate: bool
    target_url: Optional[str]
    reason: str
    confidence: float


@dataclass
class PageSnapshot:
    """Complete local browser capture fed to the UI dashboard and voice LLM."""

    url: str
    title: str
    raw_html: str
    markdown: str
    stats: OptimizationStats
    dom_tree: Optional[DOMNodeSummary]
    screenshot_png_b64: Optional[str] = None
    screenshot_path: Optional[str] = None


def estimate_tokens(text: str) -> int:
    """Fast local heuristic (~4 chars/token) with zero tokenizer dependency."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _is_private_ip(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        pass
    try:
        for info in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return True
    except OSError:
        # DNS resolution failure is handled later during navigation.
        return False
    return False


def validate_url(raw_url: str, *, allow_local_hosts: bool = False) -> str:
    """Normalize and validate an HTTP(S) URL, blocking unsafe schemes and SSRF."""
    candidate = raw_url.strip()
    if not candidate:
        raise InvalidURLError("URL cannot be empty.")

    lower = candidate.lower()
    if lower.startswith(("javascript:", "data:", "vbscript:", "file:", "mailto:", "ftp:")):
        raise InvalidURLError(
            f"Unsupported URL scheme in '{candidate}'. Only http and https are allowed."
        )
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("http", "https"):
        raise InvalidURLError(
            f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed."
        )
    if not parsed.hostname:
        raise InvalidURLError(f"Invalid URL host: '{raw_url}'.")

    host_lower = parsed.hostname.lower()
    if not allow_local_hosts:
        if host_lower in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host_lower.endswith(
            ".local"
        ):
            raise InvalidURLError(
                f"Blocked local/loopback host '{parsed.hostname}'. "
                "Pass allow_local_hosts=True only for trusted local targets."
            )
        if _is_private_ip(host_lower):
            raise InvalidURLError(
                f"Blocked private network IP for host '{parsed.hostname}'."
            )

    return parsed.geturl()


class _MarkdownHTMLParser(HTMLParser):
    """Stdlib HTML-to-Markdown converter tuned for LLM context-window efficiency."""

    def __init__(self, base_url: str = "", strip_boilerplate: bool = True) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.strip_boilerplate = strip_boilerplate
        self.parts: list[str] = []
        self.title: str = ""
        self._in_title = False
        self._skip_stack: list[str] = []
        self._stripped_blocks = 0
        self._in_pre = False
        self._in_code = False
        self._list_stack: list[str] = []
        self._ordered_counters: list[int] = []
        self._active_href: Optional[str] = None
        self._link_text: list[str] = []

    def _emit(self, text: str) -> None:
        if not self._skip_stack:
            if self._active_href is not None:
                self._link_text.append(text)
            else:
                self.parts.append(text)

    def _is_boilerplate_attrs(self, attrs_dict: dict[str, str]) -> bool:
        if not self.strip_boilerplate:
            return False
        role = attrs_dict.get("role", "").lower()
        if role in ("navigation", "banner", "complementary", "contentinfo"):
            return True
        aria_hidden = attrs_dict.get("aria-hidden", "").lower()
        if aria_hidden == "true":
            return True
        hint_blob = f"{attrs_dict.get('id', '')} {attrs_dict.get('class', '')}"
        return bool(_BOILERPLATE_HINT_RE.search(hint_blob))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attrs_dict = {k.lower(): (v or "") for k, v in attrs}

        if t == "title":
            self._in_title = True

        if self._skip_stack:
            if t not in _VOID_TAGS:
                self._skip_stack.append(t)
            return

        if t in _BLOCKED_TAGS:
            self._stripped_blocks += 1
            if t not in _VOID_TAGS:
                self._skip_stack.append(t)
            return

        if self.strip_boilerplate and (
            t in _BOILERPLATE_TAGS or self._is_boilerplate_attrs(attrs_dict)
        ):
            self._stripped_blocks += 1
            if t not in _VOID_TAGS:
                self._skip_stack.append(t)
            return

        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(t[1])
            self._emit(f"\n\n{'#' * level} ")
        elif t in ("p", "div", "section", "article", "main"):
            self._emit("\n\n")
        elif t == "br":
            self._emit("\n")
        elif t == "hr":
            self._emit("\n\n---\n\n")
        elif t == "blockquote":
            self._emit("\n\n> ")
        elif t == "pre":
            self._in_pre = True
            self._emit("\n\n```\n")
        elif t == "code":
            if not self._in_pre:
                self._in_code = True
                self._emit("`")
        elif t in ("strong", "b"):
            self._emit("**")
        elif t in ("em", "i"):
            self._emit("*")
        elif t == "ul":
            self._list_stack.append("ul")
            self._emit("\n")
        elif t == "ol":
            self._list_stack.append("ol")
            self._ordered_counters.append(0)
            self._emit("\n")
        elif t == "li":
            indent = "  " * max(0, len(self._list_stack) - 1)
            if self._list_stack and self._list_stack[-1] == "ol":
                self._ordered_counters[-1] += 1
                self._emit(f"\n{indent}{self._ordered_counters[-1]}. ")
            else:
                self._emit(f"\n{indent}- ")
        elif t in ("tr",):
            self._emit("\n| ")
        elif t in ("th", "td"):
            pass
        elif t == "a":
            href = attrs_dict.get("href", "").strip()
            if href and not href.lower().startswith(("javascript:", "mailto:", "#")):
                resolved = urljoin(self.base_url, href) if self.base_url else href
                self._active_href = resolved
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False

        if self._skip_stack:
            if self._skip_stack[-1] == t:
                self._skip_stack.pop()
            elif t in self._skip_stack:
                while self._skip_stack and self._skip_stack.pop() != t:
                    pass
            return

        if t == "pre":
            self._in_pre = False
            self._emit("\n```\n\n")
        elif t == "code":
            if self._in_code:
                self._in_code = False
                self._emit("`")
        elif t in ("strong", "b"):
            self._emit("**")
        elif t in ("em", "i"):
            self._emit("*")
        elif t == "ul":
            if self._list_stack and self._list_stack[-1] == "ul":
                self._list_stack.pop()
            self._emit("\n")
        elif t == "ol":
            if self._list_stack and self._list_stack[-1] == "ol":
                self._list_stack.pop()
                if self._ordered_counters:
                    self._ordered_counters.pop()
            self._emit("\n")
        elif t in ("th", "td"):
            self._emit(" | ")
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote"):
            self._emit("\n\n")
        elif t == "a" and self._active_href is not None:
            label = " ".join("".join(self._link_text).split())
            href = self._active_href
            self._active_href = None
            self._link_text = []
            if label:
                self._emit(f"[{label}]({href})")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._skip_stack:
            return
        if self._in_pre:
            self._emit(data)
            return
        cleaned = re.sub(r"[ \t\r\n]+", " ", data)
        if cleaned:
            self._emit(cleaned)

    def finalize(self) -> tuple[str, str, int]:
        raw_md = "".join(self.parts)
        lines = [line.rstrip() for line in raw_md.splitlines()]
        collapsed: list[str] = []
        blank_streak = 0
        for line in lines:
            stripped = line.strip()
            if not stripped:
                blank_streak += 1
                if blank_streak <= 1 and collapsed:
                    collapsed.append("")
                continue
            # Remove empty table-cell pipes or dangling list bullets
            if stripped in ("|", "-"):
                continue
            blank_streak = 0
            collapsed.append(line.strip() if not line.startswith("  ") else line)
        markdown = "\n".join(collapsed).strip()
        title = " ".join(self.title.split())
        return title, markdown, self._stripped_blocks


class _DOMTreeBuilder(HTMLParser):
    """Builds a depth- and node-capped DOM summary tree for inspection."""

    def __init__(self, max_depth: int = 5, max_nodes: int = 80) -> None:
        super().__init__(convert_charrefs=True)
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.node_count = 0
        self.root = DOMNodeSummary(tag="document", depth=0)
        self._stack: list[DOMNodeSummary] = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attrs_dict = {k.lower(): (v or "") for k, v in attrs}
        parent = self._stack[-1]
        parent.child_count += 1

        if t in ("script", "style", "meta", "link"):
            return

        if len(self._stack) - 1 < self.max_depth and self.node_count < self.max_nodes:
            classes = [c for c in attrs_dict.get("class", "").split() if c][:4]
            node = DOMNodeSummary(
                tag=t,
                depth=len(self._stack),
                node_id=attrs_dict.get("id", ""),
                classes=classes,
                href=attrs_dict.get("href", "")[:120],
                role=attrs_dict.get("role", ""),
            )
            parent.children.append(node)
            self.node_count += 1
            if t not in _VOID_TAGS:
                self._stack.append(node)
        elif t not in _VOID_TAGS:
            # Keep stack aligned with a sentinel so closing tags pop cleanly.
            self._stack.append(parent)

    def handle_endtag(self, tag: str) -> None:
        if len(self._stack) > 1:
            self._stack.pop()

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if not text:
            return
        current = self._stack[-1]
        if current is not self.root and not current.text_preview:
            current.text_preview = text[:80]


def html_to_markdown(
    raw_html: str,
    *,
    base_url: str = "",
    max_chars: int = 6000,
    strip_boilerplate: bool = True,
) -> tuple[str, str, OptimizationStats]:
    """Optimize raw HTML into compact, clean Markdown for local LLM context windows."""
    parser = _MarkdownHTMLParser(base_url=base_url, strip_boilerplate=strip_boilerplate)
    parser.feed(raw_html)
    parser.close()
    title, markdown, stripped_blocks = parser.finalize()

    truncated = False
    if len(markdown) > max_chars:
        cutoff = markdown.rfind("\n\n", 0, max_chars)
        if cutoff < max_chars // 2:
            cutoff = markdown.rfind(" ", 0, max_chars)
        if cutoff <= 0:
            cutoff = max_chars
        markdown = markdown[:cutoff].rstrip() + "\n\n... [truncated for context budget]"
        truncated = True

    raw_chars = len(raw_html)
    clean_chars = len(markdown)
    reduction_pct = (
        round(max(0.0, (1.0 - (clean_chars / raw_chars)) * 100.0), 1)
        if raw_chars > 0
        else 0.0
    )
    stats = OptimizationStats(
        raw_chars=raw_chars,
        clean_chars=clean_chars,
        raw_tokens_est=estimate_tokens(raw_html),
        clean_tokens_est=estimate_tokens(markdown),
        reduction_pct=reduction_pct,
        truncated=truncated,
        stripped_blocks=stripped_blocks,
    )
    return title, markdown, stats


def extract_dom_tree(raw_html: str, max_depth: int = 5, max_nodes: int = 80) -> DOMNodeSummary:
    """Parse raw HTML into a compact structured DOM summary."""
    builder = _DOMTreeBuilder(max_depth=max_depth, max_nodes=max_nodes)
    builder.feed(raw_html)
    builder.close()
    return builder.root


def detect_navigation_intent(
    utterance: str,
    *,
    allow_local_hosts: bool = False,
) -> NavigationDecision:
    """Decide whether a conversation turn should trigger 'eyes on' navigation."""
    cleaned = utterance.strip()
    if not cleaned:
        return NavigationDecision(False, None, "Empty utterance.", 0.0)

    url_match = _URL_RE.search(cleaned)
    if url_match:
        raw_url = url_match.group(0).rstrip(".,;!?")
        try:
            valid = validate_url(raw_url, allow_local_hosts=allow_local_hosts)
            return NavigationDecision(True, valid, f"Detected explicit URL: {valid}", 0.96)
        except InvalidURLError as exc:
            return NavigationDecision(False, None, str(exc), 0.0)

    domain_match = _DOMAIN_RE.search(cleaned)
    if domain_match:
        candidate = domain_match.group(1).rstrip(".,;!?")
        try:
            valid = validate_url(candidate, allow_local_hosts=allow_local_hosts)
            return NavigationDecision(
                True, valid, f"Detected navigation request to {candidate}", 0.88
            )
        except InvalidURLError as exc:
            return NavigationDecision(False, None, str(exc), 0.0)

    search_match = _SEARCH_RE.search(cleaned)
    if search_match:
        query = search_match.group(1).strip().rstrip(".,;!?")
        if query:
            target = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
            return NavigationDecision(
                True, target, f"Search intent detected for '{query}'", 0.72
            )

    return NavigationDecision(False, None, "No navigation intent detected.", 0.0)


async def _apply_stealth(page: Any) -> None:
    """Support both playwright-stealth 2.x (Stealth class) and 1.x (stealth_async)."""
    try:
        from playwright_stealth import Stealth  # type: ignore

        await Stealth().apply_stealth_async(page)
        return
    except ImportError:
        pass

    try:
        from playwright_stealth import stealth_async  # type: ignore

        await stealth_async(page)
    except ImportError as exc:
        raise BrowserDependencyError(
            "playwright-stealth is not installed. Run: pip install playwright playwright-stealth && playwright install chromium"
        ) from exc


class StealthBrowserTool:
    """Local headless Chromium wrapper with stealth evasion and Markdown optimization."""

    def __init__(self, config: Optional[BrowserConfig] = None) -> None:
        self.config = config or BrowserConfig()
        self.config.validate()
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self.last_snapshot: Optional[PageSnapshot] = None

    async def start(self) -> None:
        try:
            from playwright.async_api import async_playwright  # type: ignore
        except ImportError as exc:
            raise BrowserDependencyError(
                "playwright is not installed. Run: pip install playwright playwright-stealth && playwright install chromium"
            ) from exc

        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=self.config.headless,
            args=["--disable-blink-features=AutomationControlled", "--no-sandbox"],
        )
        self._context = await self._browser.new_context(
            viewport={
                "width": self.config.viewport_width,
                "height": self.config.viewport_height,
            },
            user_agent=self.config.user_agent,
        )
        self._page = await self._context.new_page()
        await _apply_stealth(self._page)

        if self.config.block_heavy_assets:
            async def _route_handler(route: Any) -> None:
                if route.request.resource_type in ("media", "font"):
                    await route.abort()
                else:
                    await route.continue_()

            await self._page.route("**/*", _route_handler)

    async def close(self) -> None:
        if self._context is not None:
            await self._context.close()
            self._context = None
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None
        self._page = None

    async def __aenter__(self) -> "StealthBrowserTool":
        await self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def navigate(
        self,
        url: str,
        *,
        screenshot_path: Optional[str | Path] = None,
        full_page: bool = False,
    ) -> PageSnapshot:
        """Render a URL locally, optimize HTML to Markdown, and optionally capture PNG."""
        safe_url = validate_url(url, allow_local_hosts=self.config.allow_local_hosts)
        if self._page is None:
            await self.start()

        await self._page.goto(safe_url, wait_until="domcontentloaded", timeout=self.config.timeout_ms)
        await self._page.wait_for_load_state("networkidle", timeout=self.config.timeout_ms)

        raw_html: str = await self._page.content()
        final_url: str = self._page.url or safe_url
        title, markdown, stats = html_to_markdown(
            raw_html,
            base_url=final_url,
            max_chars=self.config.max_markdown_chars,
            strip_boilerplate=self.config.strip_boilerplate,
        )
        page_title = title or await self._page.title()
        dom_tree = extract_dom_tree(raw_html)

        png_bytes: bytes = await self._page.screenshot(full_page=full_page)
        saved_path: Optional[str] = None
        if screenshot_path is not None:
            out = Path(screenshot_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(png_bytes)
            saved_path = str(out)

        snapshot = PageSnapshot(
            url=final_url,
            title=page_title,
            raw_html=raw_html,
            markdown=markdown,
            stats=stats,
            dom_tree=dom_tree,
            screenshot_png_b64=base64.b64encode(png_bytes).decode("ascii"),
            screenshot_path=saved_path,
        )
        self.last_snapshot = snapshot
        return snapshot

    async def handle_voice_turn(self, utterance: str) -> Optional[PageSnapshot]:
        """In 'eyes on' mode, auto-navigate when the utterance expresses a web intent."""
        if not self.config.eyes_on:
            return None
        decision = detect_navigation_intent(
            utterance, allow_local_hosts=self.config.allow_local_hosts
        )
        if not decision.should_navigate or not decision.target_url:
            return None
        return await self.navigate(decision.target_url)

    def format_for_llm(self, snapshot: Optional[PageSnapshot] = None) -> str:
        """Return compact Markdown context payload suitable for a local LLM prompt."""
        snap = snapshot or self.last_snapshot
        if snap is None:
            return "No web page loaded."
        return (
            f"Source: {snap.url}\n"
            f"Title: {snap.title}\n"
            f"Context: {snap.stats.clean_tokens_est} est tokens "
            f"({snap.stats.reduction_pct:.1f}% smaller than raw HTML)\n\n"
            f"{snap.markdown}"
        )


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local headless playwright-stealth browser tool with Markdown context optimizer."
    )
    parser.add_argument("--url", help="Target HTTP(S) URL to render locally.")
    parser.add_argument(
        "--utterance",
        help="Optional spoken phrase evaluated when --eyes-on is enabled.",
    )
    parser.add_argument(
        "--eyes-on",
        action="store_true",
        help="Auto-navigate based on conversation context.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=6000,
        help="Maximum Markdown characters fed to the local LLM.",
    )
    parser.add_argument(
        "--keep-boilerplate",
        action="store_true",
        help="Keep nav/footer/aside blocks instead of stripping them.",
    )
    parser.add_argument(
        "--screenshot",
        help="Optional PNG output path for the rendered page screenshot.",
    )
    parser.add_argument(
        "--markdown-out",
        help="Optional file path to save the cleaned Markdown output.",
    )
    parser.add_argument(
        "--dom-json",
        help="Optional file path to export the structured DOM tree JSON.",
    )
    parser.add_argument(
        "--allow-local-hosts",
        action="store_true",
        help="Allow localhost/private IPs (disabled by default for SSRF protection).",
    )
    parser.add_argument(
        "--full-page",
        action="store_true",
        help="Capture full scrollable page screenshot.",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Show Chromium window instead of running headless.",
    )
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    cfg = BrowserConfig(
        headless=not args.headed,
        max_markdown_chars=args.max_chars,
        strip_boilerplate=not args.keep_boilerplate,
        allow_local_hosts=args.allow_local_hosts,
        eyes_on=args.eyes_on,
    )
    target_url = args.url
    if not target_url and args.utterance and args.eyes_on:
        decision = detect_navigation_intent(
            args.utterance, allow_local_hosts=args.allow_local_hosts
        )
        print(f"[eyes-on] {decision.reason}")
        if not decision.should_navigate or not decision.target_url:
            return 0
        target_url = decision.target_url

    if not target_url:
        print("Provide --url URL or combine --eyes-on with --utterance.", file=sys.stderr)
        return 2

    async with StealthBrowserTool(cfg) as tool:
        snap = await tool.navigate(
            target_url,
            screenshot_path=args.screenshot,
            full_page=args.full_page,
        )
        if args.markdown_out:
            Path(args.markdown_out).write_text(snap.markdown, encoding="utf-8")
        if args.dom_json and snap.dom_tree is not None:
            Path(args.dom_json).write_text(
                json.dumps(snap.dom_tree, default=lambda o: o.__dict__, indent=2),
                encoding="utf-8",
            )
        print(tool.format_for_llm(snap))
    return 0


def main() -> None:
    args = build_cli().parse_args()
    try:
        raise SystemExit(asyncio.run(_run_cli(args)))
    except BrowserToolError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

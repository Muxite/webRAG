"""Page-reader fallback backed by a research shim (sharp-search) ahead of, or instead of, headless Chrome.

``AgentIO.visit`` falls back from plain aiohttp to ``connector_browser.fetch_page`` on bot blocks
(401/403/429/503) and transport failures. Headless Chrome is slow (~2-12 s a page), heavy
(Playwright + Chromium in the image) and still loses to Cloudflare-style checks. A research shim that
speaks ``GET /read?url=..`` (the automax research shim: site adapters for StackExchange/GitHub/arXiv/
HN/YouTube, then sharp-search, which passes bot checks, then a plain fetch) recovered 27/36 pages vs
14/36 for SearXNG + urllib in a fetch benchmark (2026-12-16), at ~210 MB.

``PAGE_READER`` picks the fallback, read once by :func:`create_page_fallback`:

* ``browser`` (default, unset): ``ConnectorBrowser`` exactly as before.
* ``research``: the shim only (no Chromium launched at all).
* ``research+browser``: the shim first, Chromium when the shim fails.

``RESEARCH_SHIM_URL`` is the shim base URL (default ``http://host.docker.internal:8899``).
"""
from __future__ import annotations

import html
import os
import time
from typing import Any, List, Optional
from urllib.parse import quote

import aiohttp

from shared.connector_config import ConnectorConfig
from shared.request_result import RequestResult

from agent.app.connector_base import ConnectorBase

DEFAULT_RESEARCH_SHIM_URL = "http://host.docker.internal:8899"
PAGE_READERS = ("browser", "research", "research+browser")


def research_shim_url(base_url: Optional[str] = None) -> str:
    """Resolve the shim base URL: explicit arg, then ``$RESEARCH_SHIM_URL``, then the default."""
    return (base_url or os.environ.get("RESEARCH_SHIM_URL") or DEFAULT_RESEARCH_SHIM_URL).strip().rstrip("/")


def text_to_html(text: str, title: str = "") -> str:
    """Wrap reader text (markdown-ish) as minimal HTML so ``observation.clean_operation`` keeps it.

    The reader already removed page chrome; this only has to survive the cleaner untouched. One
    ``<p>`` per paragraph keeps the cleaner's paragraph breaks intact.
    """
    paras = [p.strip() for p in (text or "").split("\n\n") if p.strip()]
    body = "".join(f"<p>{html.escape(p)}</p>" for p in paras)
    head = f"<title>{html.escape(title)}</title>" if title else ""
    return f"<html><head>{head}</head><body><main>{body}</main></body></html>"


class ConnectorReader(ConnectorBase):
    """``fetch_page``-compatible client for a research shim's ``GET /read?url=..``.

    :param connector_config: Shared connector configuration.
    :param base_url: Shim base URL; see :func:`research_shim_url`.
    :param timeout: Seconds per read (the shim may run a bot-check-passing fetch, so it is generous).
    """

    def __init__(self, connector_config: ConnectorConfig, base_url: Optional[str] = None,
                 timeout: float = 45.0):
        super().__init__(connector_config, name="ConnectorReader")
        self.base_url = research_shim_url(base_url)
        self.timeout = timeout

    async def _get_json(self, url: str, timeout: float) -> Any:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.get(url) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"reader status={resp.status}")
                return await resp.json(content_type=None)

    async def fetch_page(self, url: str, timeout: Optional[float] = None) -> RequestResult:
        """Read ``url`` through the shim. Never raises: failures come back as ``error=True``."""
        started_at = time.perf_counter()
        endpoint = f"{self.base_url}/read?url={quote(url, safe='')}"
        try:
            rec = await self._get_json(endpoint, timeout or self.timeout)
            if not isinstance(rec, dict):
                raise RuntimeError(f"reader returned {type(rec).__name__}")
            text = rec.get("text") or ""
            if not rec.get("ok") or not text.strip():
                raise RuntimeError(rec.get("unsupported") or rec.get("error") or "empty read")
        except Exception as exc:
            self._record_timing(name="reader_fetch", started_at=started_at, success=False,
                                payload={"url": url}, error=str(exc)[:300])
            return RequestResult(status=None, data=str(exc), error=True)
        self._record_timing(name="reader_fetch", started_at=started_at, success=True,
                            payload={"url": url, "adapter": rec.get("adapter"),
                                     "cached": bool(rec.get("cached")), "chars": len(text)})
        return RequestResult(status=200, data=text_to_html(text, rec.get("title") or ""))

    async def close(self) -> None:
        """Nothing pooled: each read opens its own session."""
        return None


class FallbackChain(ConnectorBase):
    """Try several ``fetch_page`` fetchers in order; the first success wins.

    Mirrors the ``ConnectorBrowser`` surface ``AgentIO`` and the runners touch: ``fetch_page``,
    ``set_telemetry``/``clear_telemetry`` and ``close``.
    """

    def __init__(self, connector_config: ConnectorConfig, fetchers: List[Any]):
        super().__init__(connector_config, name="FallbackChain")
        self.fetchers = [f for f in fetchers if f is not None]

    def set_telemetry(self, telemetry: Optional[Any]) -> None:
        super().set_telemetry(telemetry)
        for f in self.fetchers:
            f.set_telemetry(telemetry)

    def clear_telemetry(self) -> None:
        super().clear_telemetry()
        for f in self.fetchers:
            f.clear_telemetry()

    async def fetch_page(self, url: str, timeout: Optional[float] = None) -> RequestResult:
        last = RequestResult(status=None, data="no fetchers configured", error=True)
        for f in self.fetchers:
            last = await f.fetch_page(url, timeout)
            if not last.error:
                return last
        return last

    async def close(self) -> None:
        for f in self.fetchers:
            await f.close()


def create_page_fallback(config: ConnectorConfig) -> Any:
    """Build the visit fallback named by ``$PAGE_READER`` (see module doc). Fails closed on typos."""
    mode = (os.environ.get("PAGE_READER") or "browser").strip().lower()
    if mode not in PAGE_READERS:
        raise ValueError(f"Unknown PAGE_READER={mode!r}; valid: {', '.join(PAGE_READERS)}")
    if mode == "research":
        return ConnectorReader(config)
    from agent.app.connector_browser import ConnectorBrowser

    if mode == "browser":
        return ConnectorBrowser(config)
    return FallbackChain(config, [ConnectorReader(config), ConnectorBrowser(config)])

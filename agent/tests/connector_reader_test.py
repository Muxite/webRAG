"""Offline tests for the research-shim reader fallback and the ``research`` search provider.

Covers: ``PAGE_READER`` dispatch (default unchanged, typo fails closed), the reader mapping a shim
``/read`` record into HTML that survives ``clean_operation``, the chain falling through to the next
fetcher, and ``SEARCH_PROVIDER=research`` resolving to the shim with a cache-busting probe.
"""
import types

import pytest

from agent.app import connector_reader as cr
from agent.app.connector_search import create_search_backend
from agent.app.connector_search_searxng import ConnectorSearchResearch, ConnectorSearchXNG
from agent.app.observation import clean_operation
from shared.connector_config import ConnectorConfig
from shared.request_result import RequestResult


def test_default_page_reader_is_the_browser(monkeypatch):
    monkeypatch.delenv("PAGE_READER", raising=False)
    from agent.app.connector_browser import ConnectorBrowser

    assert isinstance(cr.create_page_fallback(ConnectorConfig()), ConnectorBrowser)


def test_page_reader_modes(monkeypatch):
    monkeypatch.setenv("PAGE_READER", "research")
    assert isinstance(cr.create_page_fallback(ConnectorConfig()), cr.ConnectorReader)
    monkeypatch.setenv("PAGE_READER", "Research+Browser")
    chain = cr.create_page_fallback(ConnectorConfig())
    assert isinstance(chain, cr.FallbackChain) and len(chain.fetchers) == 2


def test_unknown_page_reader_fails_closed(monkeypatch):
    monkeypatch.setenv("PAGE_READER", "reserch")
    with pytest.raises(ValueError):
        cr.create_page_fallback(ConnectorConfig())


def test_shim_url_precedence(monkeypatch):
    monkeypatch.delenv("RESEARCH_SHIM_URL", raising=False)
    assert cr.research_shim_url() == cr.DEFAULT_RESEARCH_SHIM_URL
    monkeypatch.setenv("RESEARCH_SHIM_URL", "http://jifan:8899/")
    assert cr.research_shim_url() == "http://jifan:8899"
    assert cr.research_shim_url("http://x:1") == "http://x:1"


def test_reader_text_survives_the_cleaner():
    text = "# Title\n\nFirst paragraph with 3.14 & <tags>.\n\nSecond paragraph."
    cleaned = clean_operation(cr.text_to_html(text, "T"))
    assert "First paragraph with 3.14 & <tags>." in cleaned
    assert "Second paragraph." in cleaned


@pytest.mark.asyncio
async def test_reader_fetch_ok_and_failure(monkeypatch):
    reader = cr.ConnectorReader(ConnectorConfig(), base_url="http://shim:8899")
    seen = {}

    async def ok(url, timeout):
        seen["url"] = url
        return {"ok": True, "text": "Body text here.", "title": "Page", "adapter": "sharp"}

    monkeypatch.setattr(reader, "_get_json", ok)
    res = await reader.fetch_page("https://ex.test/a?b=1")
    assert not res.error and res.status == 200 and "Body text here." in res.data
    assert seen["url"] == "http://shim:8899/read?url=https%3A%2F%2Fex.test%2Fa%3Fb%3D1"

    async def bad(url, timeout):
        return {"ok": False, "text": "", "error": "blocked"}

    monkeypatch.setattr(reader, "_get_json", bad)
    res = await reader.fetch_page("https://ex.test/a")
    assert res.error and res.status is None and "blocked" in res.data

    async def boom(url, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(reader, "_get_json", boom)
    assert (await reader.fetch_page("https://ex.test/a")).error


@pytest.mark.asyncio
async def test_chain_falls_through_in_order():
    calls = []

    def fetcher(name, ok):
        async def fetch_page(url, timeout=None):
            calls.append(name)
            return RequestResult(200 if ok else None, name, error=not ok)

        return types.SimpleNamespace(fetch_page=fetch_page, set_telemetry=lambda t: None,
                                     clear_telemetry=lambda: None)

    chain = cr.FallbackChain(ConnectorConfig(), [fetcher("a", False), fetcher("b", True), fetcher("c", True)])
    res = await chain.fetch_page("https://ex.test")
    assert res.data == "b" and calls == ["a", "b"]


def test_research_search_provider(monkeypatch):
    monkeypatch.setenv("SEARCH_PROVIDER", "research")
    monkeypatch.setenv("RESEARCH_SHIM_URL", "http://shim:8899")
    backend = create_search_backend(ConnectorConfig())
    assert isinstance(backend, ConnectorSearchResearch) and isinstance(backend, ConnectorSearchXNG)
    assert backend.url == "http://shim:8899/search"


@pytest.mark.asyncio
async def test_research_probe_skips_the_shim_cache(monkeypatch):
    cs = ConnectorSearchResearch(ConnectorConfig(), base_url="http://shim:8899")
    captured = {}

    async def fake_request(method, url, retries=2, params=None, **kwargs):
        captured.update(params)
        return types.SimpleNamespace(error=False, status=200, data={"results": []})

    monkeypatch.setattr(cs, "request", fake_request)
    assert await cs.init_search_api() is True
    assert captured["nocache"] == "1" and captured["format"] == "json"

import socket

import httpx
import pytest

from app.services import fetcher
from app.services.url_security import SSRFBlockedError


def _mock_public_dns(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda _host, _port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )


def test_fetch_webpage_uses_httpx_for_rich_static_html(monkeypatch):
    _mock_public_dns(monkeypatch)
    rich_body = "<p>" + ("WebSage AI analyzes public webpages cleanly. " * 20) + "</p>"
    html = f"<html><head><title>Sample Static Page</title></head><body><main>{rich_body}</main></body></html>"

    monkeypatch.setattr(
        fetcher,
        "_fetch_with_httpx",
        lambda **_kwargs: (html, "https://example.com/article", 200, "text/html; charset=utf-8"),
    )
    playwright_called = False

    def fail_if_called(**_kwargs):
        nonlocal playwright_called
        playwright_called = True
        return "", "", 200, "text/html"

    monkeypatch.setattr(fetcher, "_fetch_with_playwright", fail_if_called)

    result = fetcher.fetch_webpage("https://example.com/article")

    assert playwright_called is False
    assert result.fetch_method == "httpx"
    assert result.title == "Sample Static Page"
    assert result.final_url == "https://example.com/article"
    assert len(result.chunks) >= 1


def test_fetch_webpage_falls_back_to_playwright_for_spa_shell(monkeypatch):
    _mock_public_dns(monkeypatch)
    spa_shell = '<html><head><title>SPA App</title></head><body><div id="root"></div></body></html>'
    rendered_html = (
        "<html><head><title>Rendered SPA App</title></head><body><main>"
        + ("<h1>Dynamic Content</h1><p>" + ("Rendered by JavaScript. " * 25) + "</p>")
        + "</main></body></html>"
    )

    monkeypatch.setattr(
        fetcher,
        "_fetch_with_httpx",
        lambda **_kwargs: (spa_shell, "https://example.com/app", 200, "text/html"),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_with_playwright",
        lambda **_kwargs: (rendered_html, "https://example.com/app", 200, "text/html"),
    )

    result = fetcher.fetch_webpage("https://example.com/app")

    assert result.fetch_method == "playwright"
    assert result.title == "Rendered SPA App"
    assert any("Rendered by JavaScript." in c for c in result.chunks)


def test_fetch_webpage_falls_back_to_playwright_on_403(monkeypatch):
    _mock_public_dns(monkeypatch)
    rendered_html = (
        "<html><head><title>Protected Page</title></head><body><main>"
        + ("<p>" + ("Loaded via Playwright browser. " * 25) + "</p>")
        + "</main></body></html>"
    )

    def raise_403(**_kwargs):
        req = httpx.Request("GET", "https://example.com/protected")
        resp = httpx.Response(403, request=req)
        raise httpx.HTTPStatusError("403 Forbidden", request=req, response=resp)

    monkeypatch.setattr(fetcher, "_fetch_with_httpx", raise_403)
    monkeypatch.setattr(
        fetcher,
        "_fetch_with_playwright",
        lambda **_kwargs: (rendered_html, "https://example.com/protected", 200, "text/html"),
    )

    result = fetcher.fetch_webpage("https://example.com/protected")

    assert result.fetch_method == "playwright"
    assert result.title == "Protected Page"


def test_fetch_webpage_blocks_redirect_to_localhost(monkeypatch):
    def fake_getaddrinfo(host, _port, type=0):
        ip = "127.0.0.1" if host == "internal.example" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 80))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    class FakeStreamResp:
        is_redirect = True
        status_code = 302
        headers = {"location": "http://127.0.0.1/secret"}
        url = "https://public.example/start"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class FakeClient:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def stream(self, _method, _url):
            return FakeStreamResp()

    monkeypatch.setattr(fetcher.httpx, "Client", FakeClient)

    with pytest.raises(SSRFBlockedError):
        fetcher._fetch_with_httpx(
            url="https://public.example/start",
            timeout_seconds=5.0,
            max_bytes=1024 * 1024,
            max_redirects=3,
            user_agent="test",
        )


def test_fetch_webpage_detects_empty_spa_root_even_with_long_boilerplate(monkeypatch):
    _mock_public_dns(monkeypatch)
    boilerplate = "Cookie banner and navigation menu copy. " * 12
    hybrid_shell = (
        f"<html><head><title>Hybrid App</title></head><body>"
        f"<div>{boilerplate}</div><div id=\"root\"></div>"
        f"</body></html>"
    )
    rendered_html = (
        "<html><head><title>Hydrated App</title></head><body><main>"
        + ("<p>" + ("Hydrated application content. " * 40) + "</p>")
        + "</main></body></html>"
    )

    monkeypatch.setattr(
        fetcher,
        "_fetch_with_httpx",
        lambda **_kwargs: (hybrid_shell, "https://example.com/hybrid", 200, "text/html"),
    )
    monkeypatch.setattr(
        fetcher,
        "_fetch_with_playwright",
        lambda **_kwargs: (rendered_html, "https://example.com/hybrid", 200, "text/html"),
    )

    result = fetcher.fetch_webpage("https://example.com/hybrid")

    assert result.fetch_method == "playwright"
    assert any("Hydrated application content." in c for c in result.chunks)


def test_fetch_webpage_force_playwright_skips_httpx(monkeypatch):
    _mock_public_dns(monkeypatch)
    httpx_called = False

    def fail_if_httpx(**_kwargs):
        nonlocal httpx_called
        httpx_called = True
        return "", "", 200, "text/html"

    rendered_html = (
        "<html><head><title>Forced Browser Page</title></head><body><main>"
        + ("<p>" + ("Rendered directly in Chromium. " * 25) + "</p>")
        + "</main></body></html>"
    )

    monkeypatch.setattr(fetcher, "_fetch_with_httpx", fail_if_httpx)
    monkeypatch.setattr(
        fetcher,
        "_fetch_with_playwright",
        lambda **_kwargs: (rendered_html, "https://example.com/forced", 200, "text/html"),
    )

    result = fetcher.fetch_webpage("https://example.com/forced", force_playwright=True)

    assert httpx_called is False
    assert result.fetch_method == "playwright"
    assert result.title == "Forced Browser Page"


def test_wait_for_settled_dom_waits_for_text_growth_then_settles():
    lengths = iter([0, 120, 480, 480, 480, 480])

    class FakePage:
        def __init__(self):
            self.eval_calls = 0

        def wait_for_load_state(self, _state, timeout=0):
            raise TimeoutError("Simulated long-polling networkidle timeout")

        def evaluate(self, script):
            self.eval_calls += 1
            if "scrollTo" in script:
                return None
            try:
                return next(lengths)
            except StopIteration:
                return 480

    fake_page = FakePage()
    fetcher._wait_for_settled_dom(
        fake_page,
        networkidle_ms=100,
        settle_ms=3000,
        stable_window_ms=400,
        auto_scroll=True,
    )

    # 1 auto_scroll evaluate + multiple growth/stability polls before settling
    assert fake_page.eval_calls >= 5

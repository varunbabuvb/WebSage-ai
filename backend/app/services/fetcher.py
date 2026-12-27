import asyncio
from dataclasses import dataclass
import re
import time
from typing import Literal
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
import httpx

from app.agent.text_processing import process_webpage
from app.core.config import get_settings
from app.services.url_security import SSRFBlockedError, URLValidationError, validate_public_url

_ALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
)

_SPA_SHELL_PATTERN = re.compile(
    r'(?:id=["\'](?:root|app|__next|__nuxt)["\']|<app-root\b|data-reactroot|__NEXT_DATA__|enable javascript|you need to enable javascript|loading\.\.\.)',
    re.IGNORECASE,
)

_EMPTY_SPA_ROOT_PATTERN = re.compile(
    r'<div[^>]+id=["\'](?:root|app|__next|__nuxt)["\'][^>]*>\s*</div>',
    re.IGNORECASE,
)


class WebpageFetchError(RuntimeError):
    """Base error for webpage fetching and extraction failures."""


class UnsupportedContentTypeError(WebpageFetchError):
    """Raised when a URL responds with a non-HTML/non-text content type."""


class ResponseTooLargeError(WebpageFetchError):
    """Raised when a webpage response exceeds the configured byte budget."""


class EmptyContentError(WebpageFetchError):
    """Raised when no readable text could be extracted from the webpage."""


@dataclass
class FetchResult:
    requested_url: str
    final_url: str
    title: str
    html: str
    markdown_text: str
    chunks: list[str]
    fetch_method: Literal["httpx", "playwright"]
    status_code: int
    content_type: str


def _extract_title(html: str, fallback_url: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()
        if title:
            return title
    h1 = soup.find("h1")
    if h1:
        title = re.sub(r"\s+", " ", h1.get_text(" ", strip=True)).strip()
        if title:
            return title
    return urlparse(fallback_url).netloc or fallback_url


def _is_allowed_content_type(content_type: str) -> bool:
    if not content_type:
        return True
    mime = content_type.split(";", 1)[0].strip().lower()
    return mime in _ALLOWED_CONTENT_TYPES


def _looks_like_js_shell(html: str, markdown_text: str, min_text_chars: int) -> bool:
    stripped_len = len(markdown_text.strip())
    if stripped_len < min_text_chars:
        return True
    if html and _EMPTY_SPA_ROOT_PATTERN.search(html):
        return True
    if html and stripped_len < 900 and _SPA_SHELL_PATTERN.search(html):
        return True
    return False


def _fetch_with_httpx(
    url: str,
    timeout_seconds: float,
    max_bytes: int,
    max_redirects: int,
    user_agent: str,
) -> tuple[str, str, int, str]:
    """
    Fetch HTML using httpx with manual redirect validation (SSRF-safe on every hop),
    content-type enforcement, and streaming response-size limit.
    """
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    current_url = validate_public_url(url)

    with httpx.Client(follow_redirects=False, timeout=timeout_seconds, headers=headers) as client:
        for _ in range(max_redirects + 1):
            with client.stream("GET", current_url) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise WebpageFetchError(
                            f"Redirect response ({response.status_code}) missing Location header."
                        )
                    next_url = urljoin(current_url, location)
                    current_url = validate_public_url(next_url)
                    continue

                if response.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"HTTP {response.status_code} for {current_url}",
                        request=response.request,
                        response=response,
                    )

                content_type = response.headers.get("content-type", "")
                if not _is_allowed_content_type(content_type):
                    raise UnsupportedContentTypeError(
                        f"Unsupported content type '{content_type}' at {current_url}."
                    )

                content_length = response.headers.get("content-length")
                if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                    raise ResponseTooLargeError(
                        f"Response size ({int(content_length)} bytes) exceeds limit of {max_bytes} bytes."
                    )

                chunks_bytes: list[bytes] = []
                total_bytes = 0
                for chunk in response.iter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ResponseTooLargeError(
                            f"Response stream exceeded maximum allowed size of {max_bytes} bytes."
                        )
                    chunks_bytes.append(chunk)

                encoding = response.encoding or "utf-8"
                body_text = b"".join(chunks_bytes).decode(encoding, errors="replace")
                return body_text, str(response.url), response.status_code, content_type

        raise WebpageFetchError(f"Exceeded maximum redirects ({max_redirects}) while fetching {url}.")


def _launch_chromium(playwright_instance):
    """Launch Playwright Chromium, falling back to system Chrome or Edge if needed."""
    try:
        return playwright_instance.chromium.launch(headless=True)
    except Exception:
        for channel in ("chrome", "msedge"):
            try:
                return playwright_instance.chromium.launch(headless=True, channel=channel)
            except Exception:
                continue
        raise


def _wait_for_settled_dom(
    page,
    networkidle_ms: int,
    settle_ms: int,
    stable_window_ms: int,
    auto_scroll: bool,
) -> None:
    """
    Wait for dynamic JS hydration and lazy-loaded sections to stabilize before
    snapshotting DOM HTML, avoiding premature captures on slow SPAs.
    """
    try:
        page.wait_for_load_state("networkidle", timeout=networkidle_ms)
    except Exception:
        # Some pages keep long-polling connections open; proceed to DOM stability polling.
        pass

    if auto_scroll:
        try:
            page.evaluate(
                """() => {
                    const h = Math.max(document.body?.scrollHeight || 0, document.documentElement?.scrollHeight || 0);
                    if (h > window.innerHeight) {
                        window.scrollTo(0, Math.floor(h * 0.5));
                        window.scrollTo(0, h);
                        window.scrollTo(0, 0);
                    }
                }"""
            )
        except Exception:
            pass

    poll_interval_s = 0.35
    max_settle_s = max(0.5, settle_ms / 1000.0)
    stable_target_s = max(0.3, stable_window_ms / 1000.0)
    deadline = time.monotonic() + max_settle_s

    last_len = -1
    stable_since = time.monotonic()

    while time.monotonic() < deadline:
        try:
            current_len = int(
                page.evaluate("() => (document.body ? document.body.innerText.trim().length : 0)")
            )
        except Exception:
            break

        now = time.monotonic()
        if current_len != last_len:
            last_len = current_len
            stable_since = now
        elif current_len > 0 and (now - stable_since) >= stable_target_s:
            break

        remaining = deadline - now
        if remaining <= 0:
            break
        time.sleep(min(poll_interval_s, remaining))


def _fetch_with_playwright(
    url: str,
    timeout_ms: int,
    max_bytes: int,
    user_agent: str,
    networkidle_ms: int = 6000,
    settle_ms: int = 8000,
    stable_window_ms: int = 1200,
    auto_scroll: bool = True,
) -> tuple[str, str, int, str]:
    """Render a webpage in headless Chromium via Playwright with SSRF route guards."""
    validated_url = validate_public_url(url)

    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise WebpageFetchError(
            "Playwright is not installed. Run `pip install playwright` and `playwright install chromium`."
        ) from exc

    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            context = browser.new_context(user_agent=user_agent)
            page = context.new_page()

            def _route_guard(route, request) -> None:
                req_url = request.url
                parsed = urlparse(req_url)
                scheme = parsed.scheme.lower()
                if scheme in ("http", "https"):
                    try:
                        validate_public_url(req_url)
                    except URLValidationError:
                        route.abort()
                        return
                elif scheme not in ("data", "blob", "about"):
                    route.abort()
                    return
                route.continue_()

            page.route("**/*", _route_guard)
            response = page.goto(validated_url, wait_until="domcontentloaded", timeout=timeout_ms)
            _wait_for_settled_dom(
                page,
                networkidle_ms=min(timeout_ms, networkidle_ms),
                settle_ms=settle_ms,
                stable_window_ms=stable_window_ms,
                auto_scroll=auto_scroll,
            )

            final_url = validate_public_url(page.url)
            html = page.content()
            if len(html.encode("utf-8", errors="ignore")) > max_bytes:
                raise ResponseTooLargeError(
                    f"Rendered page exceeds maximum allowed size of {max_bytes} bytes."
                )
            status_code = response.status if response is not None else 200
            content_type = response.headers.get("content-type", "text/html") if response is not None else "text/html"
            return html, final_url, status_code, content_type
        finally:
            browser.close()


def fetch_webpage(
    url: str,
    use_playwright_fallback: bool | None = None,
    force_playwright: bool = False,
) -> FetchResult:
    """
    Fetch and extract readable content from a public HTTP/HTTPS webpage.
    Uses httpx first and falls back to Playwright for JS-rendered SPAs or
    client-side blocks when enabled (or skips directly to Playwright when forced).
    """
    settings = get_settings()
    validated_url = validate_public_url(url)
    allow_playwright = (
        True
        if force_playwright
        else (
            settings.enable_playwright_fallback
            if use_playwright_fallback is None
            else use_playwright_fallback
        )
    )

    httpx_error: Exception | None = None
    best_html = ""
    best_url = validated_url
    best_status = 200
    best_content_type = "text/html"
    best_chunks: list[str] = []
    best_markdown = ""
    fetch_method: Literal["httpx", "playwright"] = "httpx"

    if not force_playwright:
        try:
            html, final_url, status_code, content_type = _fetch_with_httpx(
                url=validated_url,
                timeout_seconds=settings.fetch_timeout_seconds,
                max_bytes=settings.max_response_bytes,
                max_redirects=settings.max_redirects,
                user_agent=settings.user_agent,
            )
            chunks, markdown_text = process_webpage(
                html,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            best_html, best_url, best_status, best_content_type = html, final_url, status_code, content_type
            best_chunks, best_markdown = chunks, markdown_text
        except (SSRFBlockedError, URLValidationError, UnsupportedContentTypeError, ResponseTooLargeError):
            raise
        except httpx.HTTPStatusError as exc:
            httpx_error = exc
            if not allow_playwright or exc.response.status_code not in (403, 406, 429, 503):
                raise WebpageFetchError(f"Failed to fetch {validated_url}: HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            httpx_error = exc
            if not allow_playwright:
                raise WebpageFetchError(f"Network error while fetching {validated_url}: {exc}") from exc

    should_try_playwright = force_playwright or (
        allow_playwright
        and (
            httpx_error is not None
            or _looks_like_js_shell(best_html, best_markdown, settings.playwright_min_text_chars)
        )
    )

    if should_try_playwright:
        try:
            pw_html, pw_url, pw_status, pw_content_type = _fetch_with_playwright(
                url=best_url,
                timeout_ms=settings.playwright_timeout_ms,
                max_bytes=settings.max_response_bytes,
                user_agent=settings.user_agent,
                networkidle_ms=settings.playwright_networkidle_ms,
                settle_ms=settings.playwright_settle_ms,
                stable_window_ms=settings.playwright_stable_window_ms,
                auto_scroll=settings.playwright_auto_scroll,
            )
            pw_chunks, pw_markdown = process_webpage(
                pw_html,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            if force_playwright or len(pw_markdown.strip()) > len(best_markdown.strip()):
                best_html = pw_html
                best_url = pw_url
                best_status = pw_status
                best_content_type = pw_content_type
                best_chunks = pw_chunks
                best_markdown = pw_markdown
                fetch_method = "playwright"
        except (SSRFBlockedError, URLValidationError, ResponseTooLargeError):
            raise
        except Exception as pw_exc:
            if force_playwright or (httpx_error is not None and not best_markdown.strip()):
                raise WebpageFetchError(
                    f"Failed to fetch {validated_url} via Playwright ({pw_exc})."
                    if force_playwright
                    else f"Failed to fetch {validated_url} via httpx ({httpx_error}) and Playwright ({pw_exc})."
                ) from pw_exc

    if not best_markdown.strip() or not best_chunks:
        raise EmptyContentError(
            f"No readable text content could be extracted from {best_url}."
        )

    title = _extract_title(best_html, best_url)
    return FetchResult(
        requested_url=validated_url,
        final_url=best_url,
        title=title,
        html=best_html,
        markdown_text=best_markdown,
        chunks=best_chunks,
        fetch_method=fetch_method,
        status_code=best_status,
        content_type=best_content_type,
    )


async def fetch_webpage_async(
    url: str,
    use_playwright_fallback: bool | None = None,
    force_playwright: bool = False,
) -> FetchResult:
    """Async wrapper running webpage fetch/render safely off the event loop."""
    return await asyncio.to_thread(fetch_webpage, url, use_playwright_fallback, force_playwright)

"""Use a caller-owned Playwright page. Never persist authentication state."""

from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from . import LIMIT, solve


def authorize(url, origins):
    parts = urlsplit(url)
    if (
        parts.scheme not in ("https", "http")
        or not parts.hostname
        or parts.username is not None
        or not parts.netloc.isascii()
        or "\\" in url
        or any(ord(c) <= 32 for c in url)
        or f"{parts.scheme}://{parts.netloc}" not in origins
    ):
        raise PermissionError("Origin outside QA allowlist")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(url, origins):
    authorize(url, origins)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(Request(url), timeout=5) as response:
        return response.read(LIMIT + 1)


def capture(locator, inline):
    """Read a loaded inline PNG when explicitly enabled for trusted fixtures."""
    if inline:
        # One browser round trip. Missing or ambiguous matches retain
        # the screenshot path's normal waiting and strictness checks.
        source = locator.evaluate_all(
            """images => {
            if (images.length !== 1) return null;
            const img = images[0];
            if (!(img instanceof HTMLImageElement) || !img.complete ||
                !img.naturalWidth || !img.getClientRects().length) return null;
            const src = img.currentSrc;
            return src.startsWith('data:image/png;base64,') && src.length <= 2800000
                ? src : null;
        }"""
        )
        if source:
            return source
    return locator.screenshot(timeout=3000)


def validate(
    page, origins, image, field, submit, success, attempts=2, *, inline=False, **options
):
    if not 1 <= attempts <= 3:
        raise ValueError("Expected 1 to 3 attempts")
    for attempt in range(attempts):
        authorize(page.url, origins)
        data = capture(page.locator(image), inline and attempt == 0)
        try:
            result = solve(data, **options)
            break
        except ValueError:
            if attempt + 1 == attempts:
                raise
    authorize(page.url, origins)
    if page.locator(success).is_visible():
        raise ValueError("Success indicator already visible")
    page.locator(field).fill(str(result.answer), timeout=3000)
    authorize(page.url, origins)
    page.locator(submit).click(timeout=3000)
    authorize(page.url, origins)
    page.locator(success).wait_for(state="visible", timeout=3000)
    authorize(page.url, origins)
    return result

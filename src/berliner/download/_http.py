"""Minimal HTTP helpers shared by the web downloaders."""

from __future__ import annotations

import ssl
from collections.abc import Mapping, Sequence
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

__all__ = [
    "WebDownloadError",
    "extract_links",
    "fetch_url",
]


class WebDownloadError(RuntimeError):
    """Raised when a remote form submission or download fails."""


class _LinkParser(HTMLParser):
    """Collect ``href`` attributes from anchor tags."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attr_dict = dict(attrs)
        href = attr_dict.get("href")
        if href:
            self.links.append(href)


def extract_links(html: str) -> list[str]:
    """Return all anchor ``href`` values in an HTML document."""
    parser = _LinkParser()
    parser.feed(html)
    return parser.links


def _build_ssl_context(ssl_verify: bool) -> ssl.SSLContext:
    if ssl_verify:
        return ssl.create_default_context()
    return ssl._create_unverified_context()


def _encode_payload(
    data: bytes | Mapping[str, str] | Sequence[tuple[str, str]] | None,
) -> bytes | None:
    if data is None:
        return None
    if isinstance(data, bytes):
        return data
    if isinstance(data, Mapping):
        items = list(data.items())
    else:
        items = list(data)
    return urlencode(items).encode("utf-8")


def fetch_url(
    url: str,
    *,
    data: bytes | Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    timeout: float = 300.0,
    ssl_verify: bool = True,
    headers: Mapping[str, str] | None = None,
) -> bytes:
    """Fetch bytes from a URL, optionally posting form data.

    Parameters
    ----------
    url : str
        Target URL.
    data : bytes, Mapping, Sequence of (str, str), or None, optional
        POST payload. ``None`` performs a GET request.
    timeout : float, optional
        Socket timeout in seconds.
    ssl_verify : bool, optional
        Whether to verify TLS certificates. Set to ``False`` only when a
        remote service serves an incomplete certificate chain.
    headers : Mapping[str, str], optional
        Extra HTTP headers.

    Returns
    -------
    bytes
        Raw response body.

    Raises
    ------
    WebDownloadError
        If the request fails.
    """
    payload = _encode_payload(data)
    request_headers = {
        "User-Agent": "Mozilla/5.0 (compatible; berliner-download)",
        "Accept": "*/*",
    }
    if payload is not None:
        request_headers["Content-Type"] = "application/x-www-form-urlencoded"
    if headers:
        request_headers.update(headers)

    request = Request(url, data=payload, headers=request_headers)
    context = _build_ssl_context(ssl_verify)
    try:
        with urlopen(request, timeout=timeout, context=context) as response:
            return response.read()
    except (HTTPError, URLError, TimeoutError, OSError, ssl.SSLError) as exc:
        message = f"request failed for {url}: {exc}"
        if "CERTIFICATE_VERIFY_FAILED" in str(exc) or isinstance(
            exc, ssl.SSLCertVerificationError
        ):
            message += (
                "; the remote certificate chain could not be verified, "
                "retry with ssl_verify=False if appropriate"
            )
        raise WebDownloadError(message) from exc

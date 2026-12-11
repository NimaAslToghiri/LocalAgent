"""Read a bounded amount of public HTML and select passages for the model."""

import ipaddress
import logging
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from email.message import Message
from threading import BoundedSemaphore
from typing import Iterator
from urllib.parse import urljoin, urlsplit

import urllib3
from lxml import etree, html


logger = logging.getLogger(__name__)
MAX_BODY_BYTES = 1_000_000
PAGE_TIMEOUT = 8.0
REDIRECTS = {301, 302, 303, 307, 308}
BLOCK_TAGS = set("address article aside blockquote dd div dl dt h1 h2 h3 h4 h5 h6 hr li main p pre section table tr".split())


class PageReadError(RuntimeError):
    """The page could not be safely opened or did not contain readable text."""


@dataclass(frozen=True)
class Page:
    """Extracted passages and the final URL that actually supplied them."""

    url: str
    title: str
    passages: list[str]


def web_url(value: str) -> str | None:
    """Accept only ordinary HTTP(S) links without credentials or unusual ports."""
    if len(value) > 2048 or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        return None
    try:
        url = urlsplit(value)
        ports = {"http": 80, "https": 443}
        if url.scheme in ports and url.hostname and url.username is None and url.port in (None, ports[url.scheme]):
            return url._replace(fragment="").geturl()
    except ValueError:
        pass
    return None


def linked_pages(text: str) -> list[str]:
    """Find explicitly supplied URLs without asking the model to copy or invent them."""
    links = []
    for match in re.finditer(r'https?://[^\s<>"\x60]+', text, flags=re.IGNORECASE):
        value = match[0].rstrip(".,;!?\x27")
        for left, right in (("(", ")"), ("[", "]"), ("{", "}")):
            while value.endswith(right) and value.count(right) > value.count(left):
                value = value[:-1]
        if value not in links:
            links.append(value)
    return links


def _connection(url: str, deadline: float) -> tuple[urllib3.HTTPConnectionPool, str]:
    """Resolve public addresses and pin the socket while keeping the original TLS hostname."""
    parts = urlsplit(url)
    host = parts.hostname.encode("idna").decode("ascii")
    port = 443 if parts.scheme == "https" else 80
    resolved = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(info[4][0]) for info in resolved]
    if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved or (
        isinstance(ip, ipaddress.IPv6Address) and (ip.ipv4_mapped or ip.sixtofour or ip.teredo or ip.scope_id)
    ) for ip in addresses):
        raise PageReadError("non_public_address")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise PageReadError("timeout")
    ip = min(addresses, key=lambda address: address.version)
    timeout = urllib3.Timeout(connect=min(3, remaining), read=min(3, remaining), total=remaining)
    headers = {
        "Host": f"[{host}]" if ":" in host else host,
        "User-Agent": "SignalAgent/1.0", "Accept": "text/html, text/plain", "Accept-Encoding": "gzip, identity",
    }
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    if parts.scheme == "https":
        return urllib3.HTTPSConnectionPool(str(ip), port, timeout=timeout, headers=headers,
                                           server_hostname=host, assert_hostname=host), target
    return urllib3.HTTPConnectionPool(str(ip), port, timeout=timeout, headers=headers), target


def _html_blocks(node: html.HtmlElement) -> Iterator[str]:
    """Keep paragraph, heading, and table-row boundaries while joining inline text."""
    block = isinstance(node.tag, str) and node.tag in BLOCK_TAGS
    if block or node.tag == "br":
        yield "\n"
    if node.text:
        yield node.text
    for child in node:
        yield from _html_blocks(child)
        if child.tail:
            yield child.tail
    if block:
        yield "\n"
    elif node.tag in ("td", "th"):
        yield " "


def _passages(text: str, question: str) -> list[str]:
    """Select two short passages by question overlap without changing their wording."""
    chunks = []
    for block in text.splitlines():
        words = block.split()
        piece = ""
        for word in words:
            if len(piece) + len(word) + 1 > 600:
                if piece:
                    chunks.append(piece)
                piece = word[:600]
            else:
                piece = f"{piece} {word}".strip()
        if piece:
            chunks.append(piece)
    terms = set(re.findall(r"[^\W_]{3,}", question.casefold()))
    # Group short adjacent blocks so values in separate table cells retain their labels.
    batches = []
    for chunk in chunks:
        if batches and len(batches[-1]) + len(chunk) < 600:
            batches[-1] += f" {chunk}"
        else:
            batches.append(chunk)
    ranked = sorted(range(len(batches)), key=lambda i: (
        -len(terms.intersection(re.findall(r"[^\W_]{3,}", batches[i].casefold()))), i,
    ))
    return [batches[i] for i in sorted(ranked[:2])]


def _section_headings(region: html.HtmlElement) -> str:
    """Preserve a compact outline when important facts are spread across sections."""
    headings = []
    remaining = 600
    for node in region.iter("h2", "h3"):
        heading = " ".join("".join(_html_blocks(node)).split())
        if heading and heading not in headings and len(heading) + 1 <= remaining:
            headings.append(heading)
            remaining -= len(heading) + 1
    return "\n".join(headings)


def _extract(url: str, body: bytes, content_type: Message, question: str) -> Page:
    """Extract visible text from HTML or plain text and keep a small evidence window."""
    charset = content_type.get_content_charset()
    title = urlsplit(url).hostname
    outline = ""
    if content_type.get_content_type() == "text/plain":
        text = body.decode(charset or "utf-8", errors="replace")
    else:
        parser = html.HTMLParser(encoding=charset, no_network=True, remove_comments=True)
        document = html.document_fromstring(body, parser=parser)
        title = document.findtext(".//title") or title
        for element in document.xpath(
            "//script | //style | //noscript | //nav | //footer | //aside | //svg | //template | //iframe"
            " | //*[@hidden or @aria-hidden='true']"
        ):
            element.drop_tree()
        regions = document.xpath("//main | //*[@role='main']")
        body_element = document.find("body")
        region = regions[0] if regions else body_element if body_element is not None else document
        text = "".join(_html_blocks(region))
        outline = _section_headings(region)
    passages = _passages(text, question)
    if outline and outline not in passages:
        passages.append(outline)
    if not passages:
        raise PageReadError("no_readable_text")
    return Page(url, " ".join(title.split())[:120], passages)


class PageReader:
    """Fetch public pages concurrently with bounded work and no browser state."""

    def __init__(self):
        """Reserve two workers so timeouts cannot queue unlimited network work."""
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="signal-read")
        self._slots = BoundedSemaphore(2)

    def read(self, links: list[str], question: str) -> list[Page]:
        """Open up to two pages together and return successes in input order."""
        deadline = time.monotonic() + PAGE_TIMEOUT
        jobs = []
        for url in links[:2]:
            if not self._slots.acquire(blocking=False):
                logger.info("Page read skipped: capacity")
                continue
            try:
                job = self._workers.submit(self._read_one, url, question, deadline)
            except RuntimeError:
                self._slots.release()
                break
            job.add_done_callback(lambda _: self._slots.release())
            jobs.append(job)
        done, pending = wait(jobs, timeout=max(0, deadline - time.monotonic()))
        if pending:
            logger.info("Page read timed out: %d unfinished", len(pending))
        pages = []
        for job in jobs:
            if job in done and (page := job.result()) is not None:
                pages.append(page)
        return pages

    @staticmethod
    def _read_one(url: str, question: str, deadline: float) -> Page | None:
        """Follow a few verified redirects, then extract a small, time-bounded body."""
        try:
            for _ in range(4):
                if not (address := web_url(url)):
                    raise PageReadError("invalid_url")
                pool, target = _connection(address, deadline)
                with pool, pool.urlopen("GET", target, redirect=False, retries=False, preload_content=False) as response:
                    if response.status in REDIRECTS and response.headers.get("Location"):
                        url = urljoin(url, response.headers["Location"])
                        continue
                    if response.status != 200:
                        raise PageReadError(f"http_{response.status}")
                    mime = Message()
                    mime["Content-Type"] = response.headers.get("Content-Type", "application/octet-stream")
                    if mime.get_content_type() not in ("text/html", "application/xhtml+xml", "text/plain"):
                        raise PageReadError("unsupported_content_type")
                    if response.headers.get("Content-Encoding", "identity").lower() not in ("gzip", "identity"):
                        raise PageReadError("unsupported_content_encoding")

                    body = bytearray()
                    while len(body) < MAX_BODY_BYTES:
                        if time.monotonic() >= deadline:
                            raise PageReadError("timeout")
                        data = response.read1(min(16_384, MAX_BODY_BYTES - len(body)), decode_content=True)
                        if not data:
                            break
                        body.extend(data)
                    page = _extract(address, bytes(body), mime, question)
                    logger.info("Page read: %d passages", len(page.passages))
                    return page
            raise PageReadError("redirect_limit")
        except PageReadError as error:
            logger.info("Page read failed: %s", error)
        except (urllib3.exceptions.TimeoutError, TimeoutError):
            logger.info("Page read failed: timeout")
        except socket.gaierror:
            logger.info("Page read failed: dns_error")
        except (OSError, urllib3.exceptions.HTTPError, ValueError, LookupError, etree.LxmlError) as error:
            logger.info("Page read failed: %s", type(error).__name__)
        return None

    def close(self) -> None:
        """Release the reader's workers when Signal shuts down."""
        self._workers.shutdown(wait=False, cancel_futures=True)

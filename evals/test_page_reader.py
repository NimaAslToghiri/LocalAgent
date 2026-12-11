"""Check that the public page reader preserves usable evidence and fetch boundaries."""

import socket
import unittest
from email.message import Message
from time import monotonic
from unittest.mock import MagicMock, patch

from assistant_agent.tools import page_reader


class PageReaderTests(unittest.TestCase):
    """Exercise page extraction and redirects without contacting the internet."""

    def test_extract_keeps_table_labels_and_ignores_page_chrome(self):
        """Keep a timestamped value readable while excluding scripts and navigation."""
        mime = Message()
        mime["Content-Type"] = "text/html; charset=utf-8"
        body = b"""<title>Measurements</title><nav>Navigation menu</nav>
        <main><h1>Field station</h1><table><tr><th>Temperature</th><td>12 C</td>
        <td>2026-12-07 09:00 UTC</td></tr></table><script>bogus value</script></main>"""

        page = page_reader._extract("https://example.org/", body, mime, "What is the temperature?")

        self.assertEqual(page.title, "Measurements")
        self.assertIn("Temperature 12 C 2026-12-07 09:00 UTC", page.passages[0])
        self.assertNotIn("bogus", page.passages[0])
        self.assertNotIn("Navigation", page.passages[0])

    def test_redirect_to_local_address_is_never_opened(self):
        """Validate the redirect destination as well as the initial public URL."""
        pool = MagicMock()
        pool.__enter__.return_value = pool
        response = pool.urlopen.return_value.__enter__.return_value
        response.status = 302
        response.headers = {"Location": "http://127.0.0.1/private"}
        public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.215.14", 80))]
        local = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]

        with patch.object(socket, "getaddrinfo", side_effect=[public, local]), patch.object(
            page_reader.urllib3, "HTTPConnectionPool", return_value=pool,
        ) as connection:
            page = page_reader.PageReader._read_one("http://example.org/", "Test question", monotonic() + 5)

        self.assertIsNone(page)
        connection.assert_called_once()
        self.assertEqual(connection.call_args.args[0], "93.184.215.14")
        pool.urlopen.assert_called_once()

    def test_extract_retains_headings_missed_by_keyword_passages(self):
        """Keep the visible section names even when introductory prose matches better."""
        mime = Message()
        mime["Content-Type"] = "text/html; charset=utf-8"
        intro = ("Election results, official winning candidates and regional totals. " * 12).encode()
        body = (b"<main><p>" + intro + b"</p><p>" + intro + b"</p>"
                b"<h2>North: Ada</h2><h2>South: Grace</h2><h2>East: Katherine</h2>"
                b"<h2>West: Dorothy</h2><h2>Central: Mary</h2></main>")

        page = page_reader._extract("https://example.org/", body, mime, "official election results")

        self.assertIn("North: Ada\nSouth: Grace\nEast: Katherine\nWest: Dorothy\nCentral: Mary",
                      page.passages)


if __name__ == "__main__":
    unittest.main()

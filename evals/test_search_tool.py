"""Test the provider response boundary without calling either live service."""

import io
import json
import unittest
from urllib.error import HTTPError
from unittest.mock import patch

from assistant_agent.tools.internet_search_tool import SearchRateLimited, SearchTool, SearchUnavailable


class SearchToolTests(unittest.TestCase):
    """Check keyless request formatting and failure handling."""

    def setUp(self):
        """Use the default provider and shut down its workers after each test."""
        self.tool = SearchTool()
        self.addCleanup(self.tool.close)

    @patch("assistant_agent.tools.internet_search_tool.urlopen")
    def test_tavily_keyless_returns_only_ranked_links(self, open_url):
        """Send the documented keyless header and expose no provider text as evidence."""
        open_url.return_value = io.BytesIO(json.dumps({"results": [
            {"url": "https://example.org/one", "content": "Provider snippet."},
            {"not_url": "ignored"},
            {"url": "https://example.org/two"},
        ]}).encode())
        self.assertEqual(self.tool.search("public test question", timeout=2), [
            {"href": "https://example.org/one"}, {"href": "https://example.org/two"},
        ])
        request = open_url.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("X-tavily-access-mode"), "keyless")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(json.loads(request.data)["query"], "public test question")

    @patch("assistant_agent.tools.internet_search_tool.urlopen")
    def test_tavily_usage_limit_is_not_a_no_results_reply(self, open_url):
        """Preserve the rate limit outcome so the graph does not retry it."""
        open_url.side_effect = HTTPError("https://api.tavily.com/search", 429, "Rate Limited", {}, None)
        with self.assertRaises(SearchRateLimited):
            self.tool.search("public test question", timeout=2)

    @patch("assistant_agent.tools.internet_search_tool.urlopen")
    def test_invalid_response_is_not_empty_results(self, open_url):
        """Surface a malformed response as a provider failure."""
        open_url.return_value = io.BytesIO(b'{"detail": "invalid response"}')
        with self.assertRaisesRegex(SearchUnavailable, "invalid results list"):
            self.tool.search("public test question", timeout=2)


if __name__ == "__main__":
    unittest.main()

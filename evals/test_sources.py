"""Check how the graph uses the system clock and search evidence without a GPU."""

import json
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

from assistant_agent.agent.graph_router import LangGraphAgent, REVIEW_SCHEMA
from assistant_agent.agent.memory import ConversationMemory
from assistant_agent.llm.qwen import QwenAssistant
from assistant_agent.tools.internet_search_tool import SearchRateLimited, SearchTool, SearchUnavailable
from assistant_agent.tools.page_reader import Page, PageReader


class SourceTests(unittest.TestCase):
    """Exercise the real graph with scripted model decisions and provider results."""

    def setUp(self):
        """Build an agent with isolated memory, inference, and search dependencies."""
        self.llm = Mock(spec=QwenAssistant)
        self.search = Mock(spec=SearchTool)
        self.search.fallback_provider = None
        self.memory = Mock(spec=ConversationMemory)
        self.memory.recent.return_value = []
        self.pages = Mock(spec=PageReader)
        self.pages.read.return_value = []
        self.agent = LangGraphAgent(self.llm, self.search, self.memory, self.pages)

    def test_chat_receives_trusted_runtime_context(self):
        """Give ordinary chat the machine clock alongside the conversation."""
        now = datetime(2026, 11, 27, 22, 0, tzinfo=timezone.utc)
        self.memory.recall.return_value = ([], [])
        self.llm.generate.side_effect = ['{"deliverable":"conversational_reply","query":""}', "Drafted note."]
        with patch("assistant_agent.agent.graph_router.datetime") as clock:
            clock.now.return_value = now
            self.agent.ask("Draft a note with the date and time I started.", "test")

        system = self.llm.generate.call_args.args[0]
        self.assertIn(f"Local datetime: {now.astimezone().isoformat()}", system)
        self.assertIn(f"UTC datetime: {now.isoformat()}", system)
        self.search.search.assert_not_called()
        self.pages.read.assert_not_called()

    def test_research_keeps_the_resolved_subject_during_retry(self):
        """Resolve a source-only follow-up and judge both lookups against the same question."""
        previous = [{"user": "How did Rosetta end its mission?", "reply": {"content": "It landed.", "sources": []}}]
        self.memory.recent.return_value = previous
        question = "How did ESA's Rosetta mission end?"
        retry_query = "ESA Rosetta controlled descent end of mission"
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"online sources"}',
            json.dumps({"question": question}),
            json.dumps({"claims": [], "retry_query": retry_query}),
            json.dumps({"claims": [{
                "claim": "Rosetta made a controlled descent onto the comet.",
                "source_id": 2,
                "quote": "Rosetta made a controlled descent onto the comet",
            }], "retry_query": ""}),
        ]
        self.search.search.side_effect = [
            [{"href": "https://example.org/astronomy", "body": "Astronomy studies objects in space."}],
            [{"href": "https://example.org/rosetta", "body": "Rosetta made a controlled descent onto the comet."}],
        ]
        self.pages.read.side_effect = [
            [Page("https://example.org/astronomy", "Astronomy", ["Astronomy studies objects in space."])],
            [Page("https://example.org/rosetta", "Rosetta", ["Rosetta made a controlled descent onto the comet."])],
        ]

        reply = self.agent.ask("Can you verify that online?", "test")

        self.assertEqual(self.llm.generate.call_args_list[1].kwargs["recent"], previous)
        self.assertEqual([call.args[0] for call in self.search.search.call_args_list], [question, retry_query])
        for call in self.llm.generate.call_args_list[2:]:
            self.assertEqual(json.loads(call.args[1])["question"], question)
        self.assertIn("controlled descent", reply["content"])
        self.assertEqual(reply["sources"][0]["url"], "https://example.org/rosetta")

    def test_search_without_a_subject_asks_for_one(self):
        """Avoid browsing when neither the request nor the chat supplies a topic."""
        self.llm.generate.side_effect = ['{"deliverable":"public_web_research","query":""}', '{"question":null}']

        reply = self.agent.ask("Use an online source.", "test")

        self.assertIn("What would you like me to look up", reply["content"])
        self.search.search.assert_not_called()

    def test_temporarily_unavailable_search_retries_the_resolved_question(self):
        """Keep the original subject through a transient provider failure."""
        question = "What is the current local date and time?"
        self.memory.recent.return_value = [
            {"user": question, "reply": {"content": "System clock reading.", "sources": []}},
        ]
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":""}', json.dumps({"question": question}),
        ]
        self.search.search.side_effect = SearchUnavailable("test timeout")

        reply = self.agent.ask("Check that on the web.", "test")

        self.assertEqual([call.args[0] for call in self.search.search.call_args_list], [question, question])
        self.assertIn("unavailable", reply["content"])

    def test_rate_limit_does_not_retry_search(self):
        """Surface Tavily's limit without retrying it when no fallback is available."""
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"public release date"}',
            '{"question":"When was the release published?"}',
        ]
        self.search.search.side_effect = SearchRateLimited("keyless limit")

        reply = self.agent.ask("Find the public release date online.", "test")

        self.search.search.assert_called_once()
        self.pages.read.assert_not_called()
        self.assertIn("search limit", reply["content"])

    def test_rate_limit_falls_back_within_the_original_budget(self):
        """Use the second lookup on DDGS and validate its links through the normal reader."""
        self.search.fallback_provider = "ddgs"
        url = "https://example.org/events"
        quote = "Registration closes at noon."
        self.search.search.side_effect = [SearchRateLimited("limit"), [{"href": url}]]
        self.pages.read.return_value = [Page(url, "Events", [quote])]
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"event registration deadline"}',
            '{"question":"When does registration close?"}',
            json.dumps({"claims": [{"claim": quote, "quote": quote, "source_id": 1}],
                        "retry_query": ""}),
        ]

        reply = self.agent.ask("Find the registration deadline online.", "test")

        self.assertEqual([call.kwargs["fallback"] for call in self.search.search.call_args_list], [False, True])
        self.assertEqual(reply["sources"][0]["url"], url)

    def test_irrelevant_results_do_not_fall_back_to_the_follow_up_text(self):
        """Stop when evidence is irrelevant and the reviewer has no better query."""
        question = "What is the current local date and time?"
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":""}',
            json.dumps({"question": question}),
            '{"claims":[],"retry_query":""}',
        ]
        self.search.search.return_value = [
            {"href": "https://example.org/networks", "body": "The internet connects computers worldwide."},
        ]
        self.pages.read.return_value = [
            Page("https://example.org/networks", "Networks", ["The internet connects computers worldwide."]),
        ]

        reply = self.agent.ask("Tell me based on internet information", "test")

        self.search.search.assert_called_once()
        self.assertEqual(reply["sources"], [])
        self.assertIn("enough reliable evidence", reply["content"])

    def test_reads_explicit_url_without_discovery(self):
        """Open the supplied link and ground the answer in the page's actual words."""
        url = "https://example.org/events"
        prompt = f"When does registration close? ({url})"
        text = "Registration closes on March 12 at noon."
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"registration date"}',
            json.dumps({"claims": [{"claim": text, "source_id": 1, "quote": text}], "retry_query": ""}),
        ]
        self.pages.read.return_value = [Page(url, "Events", [text])]

        reply = self.agent.ask(prompt, "test")

        self.search.search.assert_not_called()
        self.pages.read.assert_called_once_with([url], prompt)
        self.assertEqual(reply["sources"][0]["excerpts"], [text])

    def test_blocked_explicit_source_does_not_substitute_a_search_result(self):
        """Report that the named source was unreadable rather than using another site."""
        self.llm.generate.return_value = '{"deliverable":"public_web_research","query":""}'

        reply = self.agent.ask("Read https://example.org/blocked.", "test")

        self.search.search.assert_not_called()
        self.assertEqual(reply["sources"], [])
        self.assertIn("couldn’t read the requested page", reply["content"])

    def test_discovery_snippet_cannot_support_a_claim(self):
        """Try other ranked pages when the first pages do not support the claim."""
        first = "https://example.org/first"
        second = "https://example.org/second"
        third = "https://example.org/third"
        snippet = "The winner was announced as Ada Lovelace."
        text = "The winner was announced as Grace Hopper."
        self.search.search.return_value = [{"href": url, "body": snippet} for url in (first, second, third)]
        self.pages.read.side_effect = [[Page(first, "First", ["Awards ceremony on Tuesday."])],
                                       [Page(third, "Third", [text])]]
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"ceremony winner"}',
            '{"question":"Who won the award?"}',
            json.dumps({"claims": [{"claim": snippet, "source_id": 1, "quote": snippet}], "retry_query": ""}),
            json.dumps({"claims": [{"claim": text, "source_id": 2, "quote": text}], "retry_query": ""}),
        ]

        reply = self.agent.ask("Search for the winner of the award.", "test")

        self.search.search.assert_called_once()
        self.assertEqual([call.args[0] for call in self.pages.read.call_args_list], [[first, second], [third]])
        self.assertEqual([source["url"] for source in reply["sources"]], [third])

    def test_failed_refinement_keeps_unopened_results(self):
        """Use remaining original links when the refined search times out."""
        urls = [f"https://example.org/article-{i}" for i in range(3)]
        self.search.search.side_effect = [[{"href": url} for url in urls], SearchUnavailable("timeout")]
        quote = "Entries close on Monday, May 4."
        self.pages.read.side_effect = [
            [Page(urls[0], "Entries", ["Entries are open."])],
            [Page(urls[2], "Closing date", [quote])],
        ]
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"entries closing date"}',
            '{"question":"When do entries close?"}',
            '{"claims":[],"retry_query":"entries closing date May"}',
            json.dumps({"claims": [{"claim": quote, "source_id": 2, "quote": quote}], "retry_query": ""}),
        ]

        reply = self.agent.ask("Look up when entries close.", "test")

        self.assertEqual(self.search.search.call_count, 2)
        self.assertEqual(self.pages.read.call_args.args[0], [urls[2]])
        self.assertEqual(reply["sources"][0]["url"], urls[2])

    def test_failed_reads_leave_budget_for_other_candidates(self):
        """Two unreadable refinement links should not waste a review or hide older candidates."""
        urls = [f"https://example.org/article-{i}" for i in range(6)]
        self.search.search.side_effect = [[{"href": url} for url in urls[:4]],
                                          [{"href": url} for url in urls[4:]]]
        titles = [f"Shortlisted project {i}" for i in range(1, 6)]
        self.pages.read.side_effect = [
            [Page(urls[0], "News", ["The shortlist will be published soon."])],
            [],
            [Page(urls[2], "Official shortlist", titles)],
        ]
        claims = [{"claim": title, "quote": title, "source_id": 2} for title in titles]
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"project shortlist"}',
            '{"question":"Which five projects were shortlisted?"}',
            '{"claims":[],"retry_query":"official announcement project shortlist"}',
            json.dumps({"claims": claims, "retry_query": ""}),
        ]

        reply = self.agent.ask("Find the five projects shortlisted this year.", "test")

        reviews = [c for c in self.llm.generate.call_args_list if c.kwargs["schema"] == REVIEW_SCHEMA]
        self.assertEqual([len(json.loads(c.args[1])["pages"]) for c in reviews], [1, 2])
        self.assertEqual([call.args[0] for call in self.pages.read.call_args_list],
                         [urls[:2], urls[4:], urls[2:4]])
        self.assertEqual(reply["sources"][0]["excerpts"], titles)

    def test_empty_retry_does_not_review_the_same_pages_again(self):
        """A failed follow-up with no remaining candidates should finish without another model call."""
        first = "https://example.org/first"
        self.search.search.side_effect = [[{"href": first}], [{"href": "https://example.org/second"}]]
        self.pages.read.side_effect = [[Page(first, "News", ["The shortlist is still pending."])], []]
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"project shortlist"}',
            '{"question":"Which projects were shortlisted?"}',
            '{"claims":[],"retry_query":"official project shortlist announcement"}',
            '{"claims":[],"retry_query":""}',
        ]

        reply = self.agent.ask("Find the shortlist online.", "test")

        self.assertEqual(self.llm.generate.call_count, 3)
        self.assertIn("enough reliable evidence", reply["content"])

    def test_incomplete_answer_can_use_more_pages_and_survives_a_failed_review(self):
        """Try to fill a known evidence gap without losing a verified partial answer."""
        urls = [f"https://example.org/article-{i}" for i in range(3)]
        self.search.search.return_value = [{"href": url} for url in urls]
        quote = "The committee shortlisted the Elm proposal."
        self.pages.read.side_effect = [
            [Page(urls[0], "Announcement", [quote])],
            [Page(urls[2], "Updates", ["Additional details will follow."])],
        ]
        limitation = "I could verify only one of the requested proposals."
        self.llm.generate.side_effect = [
            '{"deliverable":"public_web_research","query":"project shortlist"}',
            '{"question":"Which three proposals were shortlisted?"}',
            json.dumps({"claims": [{"claim": quote, "quote": quote, "source_id": 1}],
                        "retry_query": "", "limitation": limitation}),
            '{"claims":[],"retry_query":""}',
        ]

        reply = self.agent.ask("Find three shortlisted proposals.", "test")

        self.assertEqual(self.pages.read.call_count, 2)
        self.assertIn(limitation, reply["content"])
        self.assertEqual(reply["sources"][0]["excerpts"], [quote])

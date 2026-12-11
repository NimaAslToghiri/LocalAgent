"""Compare final answers from both discovery providers on the same local model."""

import argparse
import logging
import re
from statistics import median
from time import monotonic
from typing import NamedTuple
from urllib.parse import urlsplit

from assistant_agent.agent.graph_router import ROUTE_SCHEMA, SEARCH_QUESTION_SCHEMA, LangGraphAgent
from assistant_agent.config import LLAMA_SERVER_URL, MAX_MODEL_LEN, TAVILY_API_KEY
from assistant_agent.llm.llama_cpp import LlamaCppEngine
from assistant_agent.llm.qwen import QwenAssistant
from assistant_agent.tools.internet_search_tool import SearchTool, SearchUnavailable


class Case(NamedTuple):
    """A public lookup with a known answer and an acceptable official source."""

    name: str
    prompt: str
    answer: str
    domains: tuple[str, ...]


CASES = (
    Case("voyager", "Search the web for the date Voyager 1 entered interstellar space. Cite NASA.",
         r"aug(?:ust|\.)?\s+25,?\s+2012|25\s+aug(?:ust|\.)?\s+2012|2012-08-25", ("nasa.gov",)),
    Case("paris", "Search the web for the date the Paris Agreement was adopted. Cite the United Nations.",
         r"dec(?:ember|\.)?\s+12,?\s+2015|12\s+dec(?:ember|\.)?\s+2015|2015-12-12", ("un.org", "unfccc.int")),
    Case("python", "Search the web for the original release date of Python 3.14.0 and cite official Python sources.",
         r"oct(?:ober|\.)?\s+7,?\s+2025|7\s+oct(?:ober|\.)?\s+2025|2025-10-07", ("python.org",)),
    Case("http", "Search the web for which RFC defines HTTP semantics. Cite the RFC Editor or IETF.",
         r"\b9110\b", ("rfc-editor.org", "ietf.org")),
)


class SharedPlanModel(QwenAssistant):
    """Hold search planning fixed across providers while reviewing each provider's own pages."""

    def __init__(self):
        """Use the configured model, with a cache only for identical planning calls."""
        super().__init__(LlamaCppEngine(LLAMA_SERVER_URL, MAX_MODEL_LEN))
        self.plans: dict[tuple[str, str], str] = {}

    def generate(self, system: str, question: str, **kwargs) -> str:
        """Reuse fresh-chat planning so different outputs reflect the evidence path."""
        if kwargs.get("schema") in (ROUTE_SCHEMA, SEARCH_QUESTION_SCHEMA) and not kwargs.get("recent"):
            key = (system, question)
            if key not in self.plans:
                self.plans[key] = super().generate(system, question, **kwargs)
            return self.plans[key]
        return super().generate(system, question, **kwargs)


class MeasuredSearch(SearchTool):
    """Record provider timing and outcomes separately from inference and fetching."""

    def __init__(self, provider: str):
        """Start with no recorded lookups."""
        super().__init__(provider, tavily_api_key=TAVILY_API_KEY, fallback_enabled=False)
        self.events: list[tuple[str, float]] = []

    def search(self, query: str, timeout: float, *, fallback: bool = False) -> list[dict]:
        """Record a lookup's outcome without storing the query."""
        started = monotonic()
        outcome = "error"
        try:
            links = super().search(query, timeout, fallback=fallback)
            outcome = f"{len(links)} links"
            return links
        except SearchUnavailable as error:
            outcome = str(error)
            raise
        finally:
            self.events.append((outcome, monotonic() - started))


def supported(case: Case, reply: dict) -> bool:
    """Require the expected fact and a citation to an acceptable official domain."""
    if not re.search(case.answer, reply["content"], flags=re.IGNORECASE):
        return False
    for source in reply["sources"]:
        host = urlsplit(source["url"]).hostname or ""
        if (any(host == domain or host.endswith("." + domain) for domain in case.domains)
                and any(re.search(case.answer, excerpt, re.IGNORECASE) for excerpt in source["excerpts"])):
            return True
    return False


def main() -> None:
    """Run a paired benchmark without touching any saved conversations."""
    from unittest.mock import Mock

    from assistant_agent.agent.memory import ConversationMemory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help="Case names: voyager, paris, python, http (default: all)")
    selected = parser.parse_args().cases
    cases = [case for case in CASES if not selected or case.name in selected]
    if selected and set(selected) - {case.name for case in cases}:
        parser.error("Unknown benchmark case")
    if not LLAMA_SERVER_URL:
        raise SystemExit("Start the local llama.cpp server and set LLAMA_SERVER_URL first.")
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")
    logging.getLogger("assistant_agent").setLevel(logging.INFO)
    llm = SharedPlanModel()
    providers = ("tavily", "ddgs")
    searches = {name: MeasuredSearch(name) for name in providers}
    memory = Mock(spec=ConversationMemory)
    memory.recent.return_value = []
    memory.recall.return_value = ([], [])
    agents = {name: LangGraphAgent(llm, searches[name], memory) for name in providers}
    scores = dict.fromkeys(providers, 0)
    try:
        for index, case in enumerate(cases):
            for name in (providers if index % 2 == 0 else providers[::-1]):
                print(f"CASE {case.name} {name}", flush=True)
                search = searches[name]
                before = len(search.events)
                started = monotonic()
                try:
                    reply = agents[name].ask(case.prompt, f"{case.name}:{name}")
                    passed = supported(case, reply)
                    scores[name] += passed
                    print(f"RESULT {case.name} {name} {'PASS' if passed else 'FAIL'} {monotonic()-started:.1f}s "
                          f"{reply['content']} | {[(s['url'], s['excerpts']) for s in reply['sources']]}", flush=True)
                except (RuntimeError, ValueError) as error:
                    print(f"RESULT {case.name} {name} ERROR {type(error).__name__}: {error}", flush=True)
                print(f"LOOKUPS {name} {[(status, round(t, 1)) for status, t in search.events[before:]]}", flush=True)
        for name, search in searches.items():
            total = len(search.events)
            usable = sum(status.endswith(" links") and status != "0 links" for status, _ in search.events)
            elapsed = median(t for _, t in search.events) if total else 0
            print(f"TOTAL {name}: {scores[name]}/{len(cases)} supported answers, "
                  f"{usable}/{total} lookups with links, median lookup {elapsed:.1f}s", flush=True)
    finally:
        for agent in agents.values():
            agent.close()


if __name__ == "__main__":
    main()

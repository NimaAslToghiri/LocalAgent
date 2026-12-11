"""Data shared by the graph, conversation store, and user interfaces."""

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired


class Source(TypedDict):
    """A source link that may be cited in a reply."""

    id: int
    title: str
    url: str


class Evidence(Source):
    """A fetched page and the passages available to the graph."""

    passages: list[str]


class Citation(Source):
    """A cited source and the exact text matched in its passages."""

    excerpts: list[str]


class Reply(TypedDict):
    """The answer and its validated source links, if any."""

    content: str
    sources: list[Citation]
    plain_text: NotRequired[bool]


class Turn(TypedDict):
    """A complete user/assistant exchange stored as one record."""

    user: str
    reply: Reply


class HistoryRequest(BaseModel):
    """Select exact records from the current conversation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    author: Literal["user", "assistant", "both"]
    order: Literal["oldest", "newest"]
    limit: int | None = Field(ge=1)


class AgentState(TypedDict, total=False):
    """The inputs and partial updates produced during one graph run."""

    user_input: str
    conversation_id: str
    recent: list[Turn]
    route: str
    history_action: Literal["count", "read"]
    research_question: str
    query: str
    attempts: int
    requested_urls: list[str]
    unreadable_requested_pages: bool
    candidates: list[str]
    opened_urls: list[str]
    evidence: list[Evidence]
    reviewed_page_count: int
    review_failed: bool
    partial_answer: tuple[int, Reply]
    search_status: str
    next_web_step: Literal["lookup", "read_pages", "finish"]
    reply: Reply

"""Shared settings for the browser, terminal, and model downloader."""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def configure_cuda() -> None:
    """Expose the selected CUDA toolkit before PyTorch or vLLM is imported."""
    toolkit = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH")
    if not toolkit:
        return

    os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = toolkit
    toolkit_bin = str(Path(toolkit) / "bin")
    paths = os.environ.get("PATH", os.defpath).split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join([toolkit_bin, *(path for path in paths if path != toolkit_bin)])


configure_cuda()


def project_path(value: str) -> Path:
    """Resolve relative settings from the repository, regardless of launch directory."""
    return (ROOT / Path(value).expanduser()).resolve()


def token_count(name: str, default: int, *, minimum: int = 1) -> int:
    """Read a token budget and identify invalid settings at startup."""
    try:
        count = int(os.getenv(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer of at least {minimum}.") from error
    if count < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return count


MODEL_REPO = "Qwen/Qwen3-4B-AWQ"
MODEL_PATH = project_path(os.getenv("MODEL_PATH", "models/Qwen3-4b-AWQ"))
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "").strip()
DATA_DIR = project_path(os.getenv("SIGNAL_DATA_DIR", ".signal"))
MAX_MODEL_LEN = token_count("MAX_MODEL_LEN", 8192)
CHAT_MAX_TOKENS = token_count("SIGNAL_CHAT_MAX_TOKENS", 512)
SEARCH_REVIEW_MAX_TOKENS = token_count("SIGNAL_SEARCH_REVIEW_MAX_TOKENS", 768)
ROUTE_MAX_TOKENS = token_count("SIGNAL_ROUTE_MAX_TOKENS", 160)
SEARCH_QUERY_MAX_TOKENS = token_count("SIGNAL_SEARCH_QUERY_MAX_TOKENS", 128)
HISTORY_MAX_TOKENS = token_count("SIGNAL_HISTORY_MAX_TOKENS", 96)
CHAT_REASONING_TOKENS = token_count("SIGNAL_CHAT_REASONING_TOKENS", 256, minimum=0)
STRUCTURED_REASONING_TOKENS = token_count("SIGNAL_STRUCTURED_REASONING_TOKENS", 96, minimum=0)
GPU_MEMORY_UTILIZATION = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.90"))
MAX_INPUT_CHARS = 12_000
HOST = os.getenv("SIGNAL_HOST", "127.0.0.1")
PORT = int(os.getenv("SIGNAL_PORT", "8000"))
SEARCH_PROVIDER = os.getenv("SIGNAL_SEARCH_PROVIDER", "tavily").strip().lower()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
EMBEDDING_DEVICE = os.getenv("SIGNAL_EMBEDDING_DEVICE", "cpu").strip().lower()
if EMBEDDING_DEVICE not in ("cpu", "cuda"):
    raise ValueError("SIGNAL_EMBEDDING_DEVICE must be cpu or cuda.")


def configure_logging() -> None:
    """Keep a small rotating log without recording prompts or search content."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("assistant_agent")
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in (logging.StreamHandler(), RotatingFileHandler(
        DATA_DIR / "signal.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"
    )):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

# Signal Agent

Signal is a local LangGraph learning project that can use Qwen4 GGUF through llama.cpp or Qwen3 AWQ through vLLM. It answers directly, asks for clarification, or researches a question by reading public web pages.

## Run locally

### Qwen4 GGUF

Use a [Qwen4-capable llama.cpp build](https://github.com/ggml-org/llama.cpp/releases/tag/b13024). The Ubuntu x64 Vulkan archive contains `llama-server` and its libraries. Extract it into `.signal` and use `.signal/llama-b13024/llama-server --list-devices` to find the device labeled NVIDIA. The command below uses `Vulkan1`, which can differ across systems. Keep both GGUF shards in the same directory and pass the first shard to `--model`.

```bash
GGUF_MODEL="$HOME/Downloads/Qwen4-35B-A3B-IQ2_XX2/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
.signal/llama-b13024/llama-server --model "$GGUF_MODEL" \
  --host 127.0.0.1 --port 8080 --device Vulkan1 \
  --gpu-layers all --cpu-moe --fit off --ctx-size 4096 --parallel 1 \
  --batch-size 256 --ubatch-size 128 --cache-ram 0 \
  --load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU \
  --reasoning on --reasoning-effort high --no-webui
```

This starts with a 4,096-token context, keeps expert weights on the CPU, and [reads the Engram table from disk as needed](https://unsloth.ai/docs/models/qwen4). Close any other model server to free memory. Allow the model to finish loading before starting Signal.

Set `LLAMA_SERVER_URL=http://127.0.0.1:8080` in `.env`. In a second terminal, activate the existing Python environment and run `python -m assistant_agent.server` (or `python -m assistant_agent.app` for the CLI). Signal uses the model server's tokenizer and caps `MAX_MODEL_LEN` to the server's context size. For a fresh Python environment, use the installation steps below but skip `download_model.py`.

Signal uses [the model card's thinking-mode settings](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF#best-practices) for replies: high reasoning effort, temperature 1.0, top-p 0.95, top-k 20, min-p 0.0, presence penalty 0.0, and repetition penalty 1.0. Structured graph decisions also use reasoning, with temperature 0 for consistent record and tool selection. Only final answers are shown and saved in conversation history.

To change output length, edit `SIGNAL_CHAT_MAX_TOKENS` (default 512) or `SIGNAL_SEARCH_REVIEW_MAX_TOKENS` (default 768) in `.env`. [`.env.example`](.env.example) also lists the separate limits for routing, query rewriting, and transcript selection. For llama.cpp, Signal adds `SIGNAL_CHAT_REASONING_TOKENS` (256) to chat output, or `SIGNAL_STRUCTURED_REASONING_TOKENS` (96) to structured output. Each sum is a single generation cap, so unused thinking tokens can go toward the answer. Leave space for the prompt within the server's context. Restart Signal to apply changes; llama.cpp can stay running.

### Qwen3 AWQ

Leave `LLAMA_SERVER_URL` unset or empty to use the original vLLM backend.

Use Linux, Python 3.10, `uv`, and a working NVIDIA driver. Run `nvidia-smi` first. Install the versions in `requirements.txt` with a [vLLM wheel and PyTorch CUDA build compatible with your driver](https://docs.vllm.ai/en/v0.21.0/getting_started/installation/gpu/).

From the repository root:

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install --torch-backend=auto -r requirements.txt
python download_model.py          # Skip if the 4B AWQ files are already present.
python -m assistant_agent.server
```

Open `http://127.0.0.1:8000`. The browser server binds only to the local machine. For the terminal interface, use `python -m assistant_agent.app` instead (running both loads two models). Type `/clear` to forget the terminal conversation.

Both entry points use the same optional root `.env` settings; see `.env.example`. An optional `HUGGINGFACE_TOKEN` stays in `.env`. The embedding model (`all-MiniLM-L6-v2`) loads on first use and downloads if absent from the Hugging Face cache. It defaults to CPU. Set `SIGNAL_EMBEDDING_DEVICE=cuda` in `.env` and restart Signal to use an NVIDIA GPU with CUDA-enabled PyTorch. Signal logs the device and falls back to CPU if CUDA is unavailable or runs out of memory. Existing chats and embeddings can be reused. If vLLM cannot reserve enough GPU memory, close other GPU apps or try `MAX_MODEL_LEN=4096`. The browser falls back to plain text if its Markdown or sanitization library cannot load.

If Signal needs a specific CUDA toolkit, add `CUDA_HOME=/usr/local/cuda-12.6` to the root `.env` (adjust the path for your installation). Both launch commands load it before PyTorch or vLLM, and Signal sets `CUDA_PATH` and puts the toolkit's `bin` directory on `PATH` for that process. Restart Signal after changing the setting. If PyTorch or vLLM is already loaded in a notebook or IDE session, restart that Python process too.

## Run with Docker

The existing Compose setup runs the Qwen3 AWQ backend. Use the local instructions above for Qwen4 GGUF.

1. **Expose the GPU to Docker.** On Ubuntu or Pop!_OS, follow NVIDIA's Apt instructions to add the repository and install `nvidia-container-toolkit`. Then configure Docker and verify that a test container reports your GPU. Restarting Docker also restarts or stops any containers already running. [NVIDIA installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#installing-with-apt)

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi
   ```

2. **Prepare the mounts.** From the repository root, run `mkdir -p .signal` and check that `models/Qwen3-4b-AWQ/config.json` exists. If the model is missing, run `python download_model.py` in the host Python environment. Compose mounts the weights read-only and uses `.signal` for existing chats, logs, and caches. Set `MODEL_PATH` or `SIGNAL_DATA_DIR` in `.env` for custom host paths. If your Linux user ID or group ID differs from 1000, set `SIGNAL_UID` and `SIGNAL_GID` to the values reported by `id -u` and `id -g`.

3. **Build the image.** `Dockerfile` starts from vLLM 0.21.0 with its CUDA stack and installs the project's pinned packages. `.dockerignore` lets the build receive just the application and requirements. The model, chats, and Hugging Face token stay on the host.

   ```bash
   docker compose config --quiet
   docker compose build
   ```

4. **Start and verify.** Stop the native Signal process first so that Docker can use the GPU and port. Compose makes the GPU and mounts available and publishes the browser port on localhost. Open `http://127.0.0.1:8000` once startup completes. The first message may download the public embedding model into the mounted cache.

   ```bash
   docker compose up -d
   docker compose logs -f signal
   ```

5. **Stop or rebuild.** Press Ctrl+C to exit the log view. Run `docker compose down` to stop the container. The bind-mounted chats and weights persist. After changing the code or dependencies, use `docker compose up -d --build`.

## How a turn runs

```text
Route ─┬─ Chat or clarify → Done
       ├─ Read or count local chat history → Done
       ├─ Read supplied links ────────────────────────┐
       └─ Resolve question → Find links → Read pages ──┴─ Review → Cited answer or explanation
```

The router classifies the output requested by the current turn. The chat assistant receives recent dialogue, relevant older exchanges, and trusted runtime context. The system clock supplies local and UTC timestamps for any task that uses the current date or time. Exact quotes and message counts use the saved transcript.

Before searching, Signal uses recent dialogue to resolve the question. A follow-up lookup starts from the resolved question, and every evidence review uses it even when the search phrasing changes on retry. This follows research on rewriting follow-up questions for conversational search. [QReCC paper](https://aclanthology.org/2021.naacl-main.44/)

Signal opens up to two user-supplied links directly. Without a link, Tavily finds candidate pages. Set `TAVILY_API_KEY` in `.env` and restart Signal to use authenticated search, or leave it empty for [limited keyless access](https://docs.tavily.com/documentation/keyless). Signal can make two discovery calls (10 seconds each). If the first Tavily lookup is rate limited or unavailable, Signal uses the second lookup for DDGS. Set `SIGNAL_SEARCH_PROVIDER=ddgs` to use DDGS directly.

Signal tries at most six pages, two at a time (8 seconds per batch), and reviews only when it has new passages. It keeps a useful partial answer while it looks for missing evidence within that budget. Model inference adds time. Search results supply links; answers cite exact excerpts from the pages Signal read. Alongside relevant passages, the reader retains a short outline of visible headings so that key details spread across sections can reach the model, a small application of [structure-aware retrieval](https://aclanthology.org/2024.emnlp-industry.13/).

The reader handles public HTML and plain text. It does not execute JavaScript or read PDFs. For live data, the reviewer needs a value, unit, and source timestamp. If the page requires a browser or leaves those details out, Signal explains that it could not read the page or could not find sufficient evidence. Logs distinguish search timeouts, page-read failures, and evidence review failures.

Conversation memory lives in `.signal/memory` by default. The browser remembers its conversation in the current tab and restores its last four exchanges on reconnect or refresh. Older, relevant exchanges in the same conversation may be recalled as labeled background. Clear chat removes that conversation from active memory. Logs in `.signal/signal.log` record routing and lookup outcomes without saving message text.

The chronological transcript is separate from the context supplied to the model. [Google ADK](https://adk.dev/sessions/) distinguishes session events from searchable memory, [OpenAI's Conversations API](https://developers.openai.com/api/docs/guides/conversation-state) stores messages and other items under a durable conversation ID, and [LangGraph](https://docs.langchain.com/oss/python/langgraph/persistence) separates thread state from longer-term stores. Signal applies these ideas using its existing local storage. After the router selects history, a separate model call selects the author, order, and limit for that operation. The history node reads the current conversation's stored records directly, before saving the new exchange. It never sends them to web search or relies on semantic recall to count or quote them. A transcript that exceeds the response size limit is labeled as partial.

The old `assistant_agent/conversation_db` and `assistant_agent/retrived_messages.txt` are not used or migrated. Older records lack conversation IDs, so importing them would mix histories. Those files were already tracked; `.gitignore` prevents new files from being added, but existing tracked files need to be removed from the index separately if you want them out of future commits.

## Quick checks

Run `python -m unittest -v evals.test_sources evals.test_page_reader evals.test_search_tool` to check the clock, search, and page reader without starting the model.

With llama.cpp running, use `python -m evals.compare_search` to compare Tavily and DDGS on the same public questions. It scores answers that give the expected fact with an excerpt from an official source, and reports lookup times separately. The benchmark does not use saved chats.

With Signal already running, run `python -m unittest -v evals.test_conversation` from the repository root in its Python environment. These live checks use the local model through the browser’s WebSocket endpoint. Each scenario gets a separate chat that is cleared afterward. They check switching between exact transcript requests, ordinary conversation and tasks that use earlier content. Testing both when a tool is needed and when it should stay idle follows [Anthropic’s guidance on agent evaluations](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents).

Try a greeting, a question about a particular URL, and a research request that needs discovery. Check that cited excerpts appear on the opened pages, and try a source without the evidence needed to answer. Open a fresh tab to verify conversation isolation, reload the original tab to restore its recent messages, then clear it and reload again.

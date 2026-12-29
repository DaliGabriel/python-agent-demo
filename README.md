# FastAPI LLM Tool-Calling Agent Service

A lightweight, production-grade FastAPI service demonstrating a **bounded, resilient, async LLM tool-calling agent** built directly on the official OpenAI-compatible Python SDK (works out of the box with **Groq**, **OpenAI**, OpenRouter, or local OpenAI-compatible servers).

Designed as a clean reference architecture without databases, Docker bloat, or heavy agent frameworks.

---

## Architecture Overview

```text
Client ─► POST /process (main.py)
            │  Validates ProcessRequest (schemas.py), propagates X-Request-ID
            ▼
          LLMAgent.run() (agent.py)
            │  AsyncOpenAI + explicit timeout + tenacity exponential backoff
            │  Bounded while loop (max_iterations = 5)
            ├──► Model returns final answer ──► ProcessResponse (answer, tools_used, iterations, latency_ms)
            └──► Model emits tool_calls ──────► execute_tool() (tools.py)
                                                  ├─ Pydantic validates LLM tool arguments
                                                  ├─ Executes tool (get_product_price / calculate_discount)
                                                  └─ Feeds result (or structured error) back to model
```

| File | Responsibility |
| --- | --- |
| `main.py` | FastAPI app, `lifespan`-managed `AsyncOpenAI` client lifecycle, `POST /process`, `GET /health`, `X-Request-ID` header handling. |
| `agent.py` | Async bounded agent loop (`LLMAgent`), `tenacity` retry policy, explicit request timeouts, and structured JSON logging. |
| `tools.py` | Tool registry (`get_product_price`, `calculate_discount`), OpenAI JSON schema generation from Pydantic models, and safe execution wrapper. |
| `schemas.py` | Strict Pydantic v2 models for HTTP payloads (`ProcessRequest`, `ProcessResponse`) and tool inputs. |
| `tests/test_agent.py` | Fast, deterministic `pytest` + `pytest-asyncio` suite mocking `AsyncOpenAI`. |

---

## Production Guardrails

- **Async Non-Blocking I/O:** Uses `AsyncOpenAI` managed via FastAPI `lifespan` so the event loop stays responsive and HTTP connections are pooled and closed cleanly on shutdown.
- **Explicit Timeouts & Controlled Retries:** Every LLM call carries an explicit timeout (`LLM_TIMEOUT_SECONDS=30.0`). SDK-level retries are disabled (`max_retries=0`) so `tenacity` solely owns exponential backoff retries for transient failures (`APITimeoutError`, `RateLimitError`, `APIConnectionError`).
- **Strict Pydantic Validation (HTTP & Tool Inputs):** `POST /process` rejects empty/whitespace-only inputs, wrong types, and unknown fields with HTTP `422`. LLM tool arguments are validated against Pydantic input schemas generated from the same single source of truth sent to the model.
- **Bounded Execution Loop:** The agent `while` loop is strictly capped (`LLM_MAX_ITERATIONS=5`) to prevent infinite loops and runaway token spend, returning a clean graceful fallback `ProcessResponse` if the cap is reached.
- **Graceful Tool Error Recovery:** Unknown/hallucinated tool names, malformed JSON, Pydantic validation errors, and runtime tool exceptions are caught and returned as structured JSON `tool` messages—allowing the LLM to self-correct on the next turn instead of crashing with HTTP `500`.
- **Structured Observability:** Standard-library JSON logging captures `request_id`, `iteration`, `tool`, `status`, retry attempts, and total `latency_ms` per request.

---

## Why Raw OpenAI SDK Instead of Heavy Agent Frameworks?

- **Full Control:** Prompt structure, message history, retry budgets, timeout policies, and iteration caps live in ~200 lines of plain, auditable Python—no hidden prompts or opaque callback chains.
- **Debuggability & Testability:** Every turn is a standard list of dicts and a mocked `AsyncOpenAI` call, making failure modes reproducible and unit tests fast and deterministic.
- **Predictable Latency & Minimal Footprint:** Zero wrapper overhead and a tiny dependency tree that swaps seamlessly between Groq, OpenAI, or self-hosted endpoints via environment variables.

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/DaliGabriel/python-agent-demo.git
cd python-agent-demo

python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and fill in your provider credentials:

```bash
# macOS/Linux:
cp .env.example .env
# Windows (PowerShell):
Copy-Item .env.example .env
```

Example `.env` for **Groq** (OpenAI-compatible):

```dotenv
OPENAI_API_KEY=gsk_your_groq_api_key
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-20b
```

Example `.env` for **OpenAI**:

```dotenv
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_MODEL=gpt-4o-mini
```

### 3. Run the server

```bash
uvicorn main:app --reload
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`, and liveness checks at `GET /health`.

### 4. Call `POST /process`

**Multi-step tool calling (`get_product_price` -> `calculate_discount`):**

```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d '{"task": "How much do 2 widgets cost with a 20% discount?"}'
```

Example response:

```json
{
  "answer": "A single widget costs $19.99 USD. For 2 widgets ($39.98 subtotal) with a 20% discount (-$8.00), the final total is $31.98 USD.",
  "tools_used": ["get_product_price", "calculate_discount"],
  "iterations": 3,
  "latency_ms": 482.15
}
```

**Single product lookup:**

```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d '{"task": "How much does a gadget cost?"}'
```

### 5. Run automated tests

All tests are fully offline and mock `AsyncOpenAI`:

```bash
pytest
```

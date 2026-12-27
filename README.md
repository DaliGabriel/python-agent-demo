# Minimal FastAPI LLM Tool-Calling Agent

A minimal, production-style FastAPI demo showing how an LLM agent decides when to call a Python tool using an OpenAI-compatible API.

## What It Does

- Exposes a single `POST /process` endpoint accepting `{"task": "..."}`.
- Sends the task to an OpenAI-compatible LLM with access to one tool: `get_product_price`, which looks up prices from a hardcoded catalog (`widget`, `gadget`, `doohickey`, `thingamajig`).
- **If the task mentions a product**, the model calls `get_product_price`, reads the result, and includes the price in its final JSON response.
- **If no product is mentioned**, the model answers directly without calling any tools.

## Project Structure

- `main.py` — FastAPI app, tool schema/execution, and bounded agent loop.
- `requirements.txt` — Minimal dependencies (`fastapi`, `uvicorn`, `openai`).
- `README.md` — Setup and usage instructions.

## Requirements

- Python 3.9+
- An API key for OpenAI or any OpenAI-compatible provider (e.g., **Groq**, OpenRouter, Together, or a local server like Ollama).

## Setup & Run

1. Clone the repository and install dependencies:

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

2. Configure your LLM provider via environment variables:

   **Option A: Groq (OpenAI-compatible)**

   ```bash
   # macOS/Linux:
   export OPENAI_API_KEY="gsk_your_groq_api_key"
   export OPENAI_BASE_URL="https://api.groq.com/openai/v1"
   export OPENAI_MODEL="openai/gpt-oss-20b"
   ```

   ```powershell
   # Windows (PowerShell):
   $env:OPENAI_API_KEY="gsk_your_groq_api_key"
   $env:OPENAI_BASE_URL="https://api.groq.com/openai/v1"
   $env:OPENAI_MODEL="openai/gpt-oss-20b"
   ```

   **Option B: OpenAI**

   ```bash
   # macOS/Linux:
   export OPENAI_API_KEY="sk-your-openai-api-key"
   # Optional (defaults to gpt-4o-mini):
   # export OPENAI_MODEL="gpt-4o-mini"
   ```

   ```powershell
   # Windows (PowerShell):
   $env:OPENAI_API_KEY="sk-your-openai-api-key"
   ```

3. Start the server:

   ```bash
   uvicorn main:app --reload
   ```

   Interactive API docs are available at `http://127.0.0.1:8000/docs`.

## Usage Examples

**Product mentioned (triggers `get_product_price`):**

```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d '{"task": "How much does a widget cost?"}'
```

```json
{
  "answer": "A widget costs $19.99 USD.",
  "tools_used": ["get_product_price"]
}
```

**No product mentioned (direct LLM response):**

```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d '{"task": "Give me a one-sentence fun fact about space."}'
```

```json
{
  "answer": "One day on Venus is longer than a full year on Venus.",
  "tools_used": []
}
```

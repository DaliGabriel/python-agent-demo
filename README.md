# Minimal FastAPI LLM Agent Demo

A minimal, production-style FastAPI service demonstrating OpenAI-compatible LLM tool calling.

## What It Does

- Exposes a single `POST /process` endpoint that accepts `{"task": "..."}`.
- Sends the task to an OpenAI-compatible LLM with access to one tool: `get_product_price`, which looks up prices from a hardcoded dictionary (`widget`, `gadget`, `doohickey`, `thingamajig`).
- If the task mentions a product, the model invokes `get_product_price`, receives the lookup result, and includes the price in its final JSON response.
- If no product is mentioned, the model answers directly without calling any tools.

## Files

- `main.py` — FastAPI app, tool definition/execution, and the agent loop.
- `requirements.txt` — Python dependencies (`fastapi`, `uvicorn`, `openai`).
- `README.md` — Setup and usage instructions.

## Setup & Run

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   # macOS/Linux:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1

   pip install -r requirements.txt
   ```

2. Set your API key (and optionally a custom model or OpenAI-compatible base URL):

   ```bash
   # macOS/Linux:
   export OPENAI_API_KEY="your-api-key"
   # Optional:
   # export OPENAI_MODEL="gpt-4o-mini"
   # export OPENAI_BASE_URL="https://api.openai.com/v1"
   ```

   ```powershell
   # Windows (PowerShell):
   $env:OPENAI_API_KEY="your-api-key"
   # Optional:
   # $env:OPENAI_MODEL="gpt-4o-mini"
   # $env:OPENAI_BASE_URL="https://api.openai.com/v1"
   ```

3. Start the server:

   ```bash
   uvicorn main:app --reload
   ```

## Usage Examples

**With a product (triggers tool call):**

```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d '{"task": "How much does a widget cost?"}'
```

Example response:

```json
{
  "answer": "A widget costs $19.99 USD.",
  "tools_used": ["get_product_price"]
}
```

**Without a product (direct LLM response):**

```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d '{"task": "Give me a one-sentence fun fact about space."}'
```

Example response:

```json
{
  "answer": "One day on Venus is longer than a full year on Venus.",
  "tools_used": []
}
```

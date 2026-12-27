import json
import logging
import os
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o-mini"
MAX_TOOL_ITERATIONS = 5

PRODUCT_PRICES: dict[str, float] = {
    "widget": 19.99,
    "gadget": 49.99,
    "doohickey": 9.99,
    "thingamajig": 29.99,
}

SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Whenever the user mentions or asks about a product, you MUST call the "
    "`get_product_price` tool to look up its price and include the price in your response. "
    "If the task does not mention any product, answer directly without calling any tools."
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product from the catalog by name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "The name of the product to look up (e.g., 'widget', 'gadget').",
                    }
                },
                "required": ["product_name"],
            },
        },
    }
]


def get_product_price(product_name: str) -> dict[str, Any]:
    """Look up a fake product price from the hardcoded catalog."""
    if not isinstance(product_name, str) or not product_name.strip():
        return {"found": False, "error": "product_name must be a non-empty string."}

    key = product_name.strip().lower()
    if key not in PRODUCT_PRICES and key.endswith("s") and key[:-1] in PRODUCT_PRICES:
        key = key[:-1]

    price = PRODUCT_PRICES.get(key)
    if price is None:
        return {
            "product": product_name,
            "found": False,
            "error": f"Product '{product_name}' not found.",
            "available_products": list(PRODUCT_PRICES.keys()),
        }

    return {
        "product": key,
        "found": True,
        "price": price,
        "currency": "USD",
    }


TOOL_REGISTRY = {
    "get_product_price": get_product_price,
}

app = FastAPI(title="Minimal LLM Tool-Calling Agent")

_client: Optional[AsyncOpenAI] = None


def get_openai_client() -> AsyncOpenAI:
    """Return a lazily initialized OpenAI-compatible async client."""
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="OPENAI_API_KEY environment variable is not set.",
            )
        _client = AsyncOpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            timeout=30.0,
        )
    return _client


class TaskRequest(BaseModel):
    task: str = Field(..., min_length=1, description="The task for the agent to process.")


class TaskResponse(BaseModel):
    answer: str
    tools_used: list[str] = Field(default_factory=list)


def execute_tool(name: str, raw_arguments: str) -> str:
    """Execute a registered tool by name and return a JSON-encoded result."""
    tool_fn = TOOL_REGISTRY.get(name)
    if tool_fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})

    try:
        arguments = json.loads(raw_arguments or "{}")
        if not isinstance(arguments, dict):
            return json.dumps({"error": "Tool arguments must be a JSON object."})
        result = tool_fn(**arguments)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Invalid arguments for tool '%s': %s", name, exc)
        return json.dumps({"error": f"Invalid arguments for '{name}': {exc}"})

    return json.dumps(result)


async def run_agent(task: str) -> TaskResponse:
    """Run the LLM tool-calling loop until a final answer is produced."""
    client = get_openai_client()
    model = os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    tools_used: list[str] = []

    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except OpenAIError as exc:
            logger.exception("LLM request failed")
            raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc

        if not response.choices:
            raise HTTPException(status_code=502, detail="LLM returned an empty response.")

        message = response.choices[0].message

        if not message.tool_calls:
            return TaskResponse(
                answer=(message.content or "").strip(),
                tools_used=tools_used,
            )

        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            }
        )

        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            logger.info("Calling tool '%s' with args: %s", tool_name, tool_call.function.arguments)
            tool_output = execute_tool(tool_name, tool_call.function.arguments)
            if tool_name not in tools_used:
                tools_used.append(tool_name)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_output,
                }
            )

    raise HTTPException(
        status_code=500,
        detail="Agent exceeded the maximum number of tool-calling steps.",
    )


@app.post("/process", response_model=TaskResponse)
async def process_task(payload: TaskRequest) -> TaskResponse:
    """Process a user task using an LLM agent with optional tool calling."""
    task = payload.task.strip()
    if not task:
        raise HTTPException(status_code=422, detail="Task must not be empty.")
    return await run_agent(task)

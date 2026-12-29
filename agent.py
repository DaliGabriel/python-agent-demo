from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
import time
from typing import Any, Callable, Optional
from uuid import uuid4

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    RateLimitError,
)
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from schemas import ProcessResponse
from tools import execute_tool, get_openai_tool_schemas

logger = logging.getLogger("agent_service")

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_ITERATIONS = 5
DEFAULT_MAX_RETRIES = 3

TRANSIENT_ERRORS = (APITimeoutError, RateLimitError, APIConnectionError)

MAX_ITERATIONS_FALLBACK_MESSAGE = (
    "I could not complete your request within the maximum allowed reasoning steps. "
    "Please try rephrasing or simplifying your request."
)

SYSTEM_PROMPT = (
    "You are a helpful commerce assistant with access to verified tools.\n"
    "- Whenever the user mentions or asks about a product, call `get_product_price` to look up "
    "its price and include the price in your response.\n"
    "- Whenever the user asks about a discount, percentage off, or multi-unit discounted total, "
    "first look up the unit price if needed, then call `calculate_discount`.\n"
    "- If a tool returns a structured error, inspect the error details and retry with corrected "
    "tool name or arguments.\n"
    "- If the task does not require any tool, answer directly."
)


class AgentLLMError(RuntimeError):
    """Raised when the upstream LLM provider fails after retries."""


class _JsonLogFormatter(logging.Formatter):
    """Lightweight JSON log formatter using only the Python standard library."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        structured = getattr(record, "structured_fields", None)
        if isinstance(structured, dict):
            payload.update(structured)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured JSON logging once on the service logger."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False


def _log_event(level: int, event: str, **fields: Any) -> None:
    logger.log(level, event, extra={"structured_fields": fields})


@dataclass(frozen=True)
class AgentConfig:
    """Runtime configuration loaded from environment variables."""

    api_key: Optional[str]
    base_url: Optional[str] = None
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    max_retries: int = DEFAULT_MAX_RETRIES

    @classmethod
    def from_env(cls) -> "AgentConfig":
        return cls(
            api_key=os.getenv("OPENAI_API_KEY") or None,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            model=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL,
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))),
            max_iterations=int(os.getenv("LLM_MAX_ITERATIONS", str(DEFAULT_MAX_ITERATIONS))),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
        )


def create_openai_client(config: AgentConfig) -> AsyncOpenAI:
    """Create a shared AsyncOpenAI client with explicit timeout and SDK retries disabled.

    Disabling SDK-level retries (`max_retries=0`) keeps retry control exclusively in
    `tenacity` so backoff timing and structured retry logs remain predictable.
    """
    if not config.api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    return AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_seconds,
        max_retries=0,
    )


class LLMAgent:
    """Async, bounded LLM tool-calling agent with retries and error recovery."""

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_min_wait: float = 0.5,
        retry_max_wait: float = 8.0,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")

        self.client = client
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_iterations = max_iterations
        self.max_retries = max_retries
        self.retry_min_wait = retry_min_wait
        self.retry_max_wait = retry_max_wait
        self._tool_schemas = get_openai_tool_schemas()

    def _make_before_sleep(
        self, request_id: str, iteration: int
    ) -> Callable[[RetryCallState], None]:
        def _before_sleep(retry_state: RetryCallState) -> None:
            exc = retry_state.outcome.exception() if retry_state.outcome else None
            _log_event(
                logging.WARNING,
                "llm_retry",
                request_id=request_id,
                iteration=iteration,
                attempt=retry_state.attempt_number,
                error_type=type(exc).__name__ if exc else None,
            )

        return _before_sleep

    async def _create_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        request_id: str,
        iteration: int,
    ) -> Any:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(
                multiplier=self.retry_min_wait,
                min=self.retry_min_wait,
                max=self.retry_max_wait,
            ),
            retry=retry_if_exception_type(TRANSIENT_ERRORS),
            before_sleep=self._make_before_sleep(request_id, iteration),
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                return await self.client.chat.completions.create(
                    model=self.model,
                    messages=list(messages),
                    tools=self._tool_schemas,
                    tool_choice="auto",
                    timeout=self.timeout_seconds,
                )

    async def run(self, task: str, *, request_id: Optional[str] = None) -> ProcessResponse:
        """Execute the bounded tool-calling loop and return a structured response."""
        req_id = request_id or uuid4().hex[:12]
        started_at = time.perf_counter()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        tools_used: list[str] = []
        iteration = 0

        _log_event(
            logging.INFO,
            "agent_request_started",
            request_id=req_id,
            model=self.model,
            max_iterations=self.max_iterations,
        )

        while iteration < self.max_iterations:
            iteration += 1
            try:
                response = await self._create_completion(
                    messages,
                    request_id=req_id,
                    iteration=iteration,
                )
            except OpenAIError as exc:
                latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
                _log_event(
                    logging.ERROR,
                    "llm_request_failed",
                    request_id=req_id,
                    iteration=iteration,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    latency_ms=latency_ms,
                )
                raise AgentLLMError(f"LLM request failed: {exc}") from exc

            if not response.choices:
                latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
                _log_event(
                    logging.ERROR,
                    "llm_empty_response",
                    request_id=req_id,
                    iteration=iteration,
                    latency_ms=latency_ms,
                )
                raise AgentLLMError("LLM returned an empty response.")

            message = response.choices[0].message

            if not message.tool_calls:
                latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
                _log_event(
                    logging.INFO,
                    "agent_request_completed",
                    request_id=req_id,
                    iterations=iteration,
                    tools_used=tools_used,
                    status="completed",
                    latency_ms=latency_ms,
                )
                return ProcessResponse(
                    answer=(message.content or "").strip(),
                    tools_used=tools_used,
                    iterations=iteration,
                    latency_ms=latency_ms,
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
                result = execute_tool(tool_call.function.name, tool_call.function.arguments)
                if result.ok and result.tool_name not in tools_used:
                    tools_used.append(result.tool_name)

                _log_event(
                    logging.INFO if result.ok else logging.WARNING,
                    "tool_executed",
                    request_id=req_id,
                    iteration=iteration,
                    tool=result.tool_name,
                    status="success" if result.ok else "error",
                    error_type=result.error_type,
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result.output,
                    }
                )

        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        _log_event(
            logging.WARNING,
            "agent_max_iterations_reached",
            request_id=req_id,
            iterations=iteration,
            tools_used=tools_used,
            status="fallback",
            latency_ms=latency_ms,
        )
        return ProcessResponse(
            answer=MAX_ITERATIONS_FALLBACK_MESSAGE,
            tools_used=tools_used,
            iterations=iteration,
            latency_ms=latency_ms,
        )

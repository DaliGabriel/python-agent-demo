import json
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from openai import APIConnectionError, APITimeoutError
import pytest

from agent import LLMAgent, MAX_ITERATIONS_FALLBACK_MESSAGE
from main import app, get_agent


def _make_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _make_completion(
    *,
    content: Optional[str] = None,
    tool_calls: Optional[list[SimpleNamespace]] = None,
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _make_mock_client(side_effect: list[Any]) -> tuple[MagicMock, AsyncMock]:
    mock_create = AsyncMock(side_effect=side_effect)
    mock_client = MagicMock()
    mock_client.chat.completions.create = mock_create
    return mock_client, mock_create


@pytest.mark.asyncio
async def test_happy_path_single_tool_execution() -> None:
    """Agent executes get_product_price and returns a grounded final answer."""
    mock_client, mock_create = _make_mock_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_1",
                        "get_product_price",
                        json.dumps({"product_name": "widget"}),
                    )
                ]
            ),
            _make_completion(content="A widget costs $19.99 USD."),
        ]
    )

    agent = LLMAgent(mock_client, model="test-model")
    result = await agent.run("How much does a widget cost?", request_id="req-happy-1")

    assert result.answer == "A widget costs $19.99 USD."
    assert result.tools_used == ["get_product_price"]
    assert result.iterations == 2
    assert result.latency_ms >= 0.0
    assert mock_create.await_count == 2

    second_call_messages = mock_create.await_args_list[1].kwargs["messages"]
    tool_message = second_call_messages[-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_1"
    tool_payload = json.loads(tool_message["content"])
    assert tool_payload["found"] is True
    assert tool_payload["price"] == 19.99


@pytest.mark.asyncio
async def test_happy_path_multi_step_tool_chaining() -> None:
    """Agent chains get_product_price -> calculate_discount across iterations."""
    mock_client, mock_create = _make_mock_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_1",
                        "get_product_price",
                        json.dumps({"product_name": "widgets"}),
                    )
                ]
            ),
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_2",
                        "calculate_discount",
                        json.dumps(
                            {
                                "unit_price": 19.99,
                                "discount_percent": 20,
                                "quantity": 2,
                            }
                        ),
                    )
                ]
            ),
            _make_completion(content="Two widgets with 20% off cost $31.98 USD."),
        ]
    )

    agent = LLMAgent(mock_client, model="test-model")
    result = await agent.run("What is the total for 2 widgets with 20% off?")

    assert result.answer == "Two widgets with 20% off cost $31.98 USD."
    assert result.tools_used == ["get_product_price", "calculate_discount"]
    assert result.iterations == 3
    assert mock_create.await_count == 3

    third_call_messages = mock_create.await_args_list[2].kwargs["messages"]
    discount_payload = json.loads(third_call_messages[-1]["content"])
    assert discount_payload["subtotal"] == 39.98
    assert discount_payload["discount_amount"] == 8.0
    assert discount_payload["final_total"] == 31.98


@pytest.mark.asyncio
async def test_error_recovery_invalid_tool_arguments() -> None:
    """Invalid Pydantic tool args return structured error so the LLM can self-correct."""
    mock_client, mock_create = _make_mock_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_bad_args",
                        "calculate_discount",
                        json.dumps({"unit_price": -10, "discount_percent": 150}),
                    )
                ]
            ),
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_fixed_args",
                        "calculate_discount",
                        json.dumps(
                            {
                                "unit_price": 19.99,
                                "discount_percent": 10,
                                "quantity": 1,
                            }
                        ),
                    )
                ]
            ),
            _make_completion(content="With a 10% discount, the final total is $17.99 USD."),
        ]
    )

    agent = LLMAgent(mock_client, model="test-model")
    result = await agent.run("Apply a 10% discount to $19.99")

    assert result.answer == "With a 10% discount, the final total is $17.99 USD."
    assert result.tools_used == ["calculate_discount"]
    assert result.iterations == 3

    recovery_messages = mock_create.await_args_list[1].kwargs["messages"]
    error_payload = json.loads(recovery_messages[-1]["content"])
    assert "Validation failed" in error_payload["error"]
    assert len(error_payload["details"]) == 2


@pytest.mark.asyncio
async def test_error_recovery_malformed_json_and_unknown_tool() -> None:
    """Hallucinated tool names and invalid JSON feed structured errors back to the LLM."""
    mock_client, mock_create = _make_mock_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call("call_unknown", "nonexistent_tool", "{}"),
                    _make_tool_call("call_bad_json", "get_product_price", "{not-json"),
                ]
            ),
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_valid",
                        "get_product_price",
                        json.dumps({"product_name": "gadget"}),
                    )
                ]
            ),
            _make_completion(content="A gadget costs $49.99 USD."),
        ]
    )

    agent = LLMAgent(mock_client, model="test-model")
    result = await agent.run("How much is a gadget?")

    assert result.answer == "A gadget costs $49.99 USD."
    assert result.tools_used == ["get_product_price"]
    assert result.iterations == 3

    second_turn_messages = mock_create.await_args_list[1].kwargs["messages"]
    unknown_tool_payload = json.loads(second_turn_messages[-2]["content"])
    bad_json_payload = json.loads(second_turn_messages[-1]["content"])
    assert "Unknown tool 'nonexistent_tool'" in unknown_tool_payload["error"]
    assert "get_product_price" in unknown_tool_payload["available_tools"]
    assert "Invalid JSON arguments" in bad_json_payload["error"]


@pytest.mark.asyncio
async def test_max_iterations_cap_returns_graceful_fallback() -> None:
    """Agent stops cleanly at max_iterations and returns a fallback instead of crashing."""
    looping_response = _make_completion(
        tool_calls=[
            _make_tool_call(
                "call_loop",
                "get_product_price",
                json.dumps({"product_name": "widget"}),
            )
        ]
    )
    mock_client, mock_create = _make_mock_client([looping_response] * 10)

    agent = LLMAgent(mock_client, model="test-model", max_iterations=3)
    result = await agent.run("Keep looking up widgets forever")

    assert mock_create.await_count == 3
    assert result.iterations == 3
    assert result.answer == MAX_ITERATIONS_FALLBACK_MESSAGE
    assert result.tools_used == ["get_product_price"]


@pytest.mark.asyncio
async def test_retries_transient_openai_errors_with_backoff() -> None:
    """Agent retries transient APITimeoutError/APIConnectionError via tenacity."""
    fake_request = MagicMock()
    mock_client, mock_create = _make_mock_client(
        [
            APITimeoutError(request=fake_request),
            APIConnectionError(request=fake_request),
            _make_completion(content="Recovered cleanly after transient failures."),
        ]
    )

    agent = LLMAgent(
        mock_client,
        model="test-model",
        max_retries=3,
        retry_min_wait=0.0,
        retry_max_wait=0.0,
    )
    result = await agent.run("Say hello")

    assert mock_create.await_count == 3
    assert result.answer == "Recovered cleanly after transient failures."
    assert result.iterations == 1
    assert result.tools_used == []


@pytest.mark.parametrize(
    "payload",
    [
        {"task": ""},
        {"task": "    "},
        {},
        {"task": 123},
        {"task": "How much is a widget?", "unexpected_field": True},
    ],
)
def test_fastapi_process_endpoint_rejects_invalid_payloads(payload: dict[str, Any]) -> None:
    """POST /process enforces strict Pydantic validation and returns HTTP 422."""
    with TestClient(app) as client:
        response = client.post("/process", json=payload)
    assert response.status_code == 422


def test_fastapi_process_endpoint_end_to_end_and_health() -> None:
    """POST /process returns structured ProcessResponse and X-Request-ID header."""
    mock_client, _ = _make_mock_client(
        [
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_1",
                        "get_product_price",
                        json.dumps({"product_name": "widget"}),
                    )
                ]
            ),
            _make_completion(content="A widget costs $19.99 USD."),
        ]
    )
    mock_agent = LLMAgent(mock_client, model="test-model")
    app.dependency_overrides[get_agent] = lambda: mock_agent

    try:
        with TestClient(app) as client:
            health_resp = client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json() == {"status": "ok"}

            resp = client.post(
                "/process",
                json={"task": "  How much is a widget?  "},
                headers={"X-Request-ID": "trace-abc-123"},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "trace-abc-123"
    body = resp.json()
    assert body["answer"] == "A widget costs $19.99 USD."
    assert body["tools_used"] == ["get_product_price"]
    assert body["iterations"] == 2
    assert isinstance(body["latency_ms"], float)
    assert body["latency_ms"] >= 0.0

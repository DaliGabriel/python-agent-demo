from dataclasses import dataclass
import json
from typing import Any, Callable, Optional

from pydantic import BaseModel, ValidationError

from schemas import CalculateDiscountInput, GetProductPriceInput

PRODUCT_PRICES: dict[str, float] = {
    "widget": 19.99,
    "gadget": 49.99,
    "doohickey": 9.99,
    "thingamajig": 29.99,
}


@dataclass(frozen=True)
class ToolSpec:
    """Metadata, input validator, and handler for a callable agent tool."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], dict[str, Any]]


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured outcome of a single tool invocation."""

    tool_name: str
    ok: bool
    output: str
    error_type: Optional[str] = None


def get_product_price(args: GetProductPriceInput) -> dict[str, Any]:
    """Look up a product's unit price from the hardcoded demo catalog."""
    key = args.product_name.lower()
    if key not in PRODUCT_PRICES and key.endswith("s") and key[:-1] in PRODUCT_PRICES:
        key = key[:-1]

    price = PRODUCT_PRICES.get(key)
    if price is None:
        return {
            "found": False,
            "product": args.product_name,
            "error": f"Product '{args.product_name}' was not found.",
            "available_products": sorted(PRODUCT_PRICES.keys()),
        }

    return {
        "found": True,
        "product": key,
        "price": price,
        "currency": "USD",
    }


def calculate_discount(args: CalculateDiscountInput) -> dict[str, Any]:
    """Calculate subtotal, discount amount, and final total for a purchase."""
    subtotal = round(args.unit_price * args.quantity, 2)
    discount_amount = round(subtotal * (args.discount_percent / 100.0), 2)
    final_total = round(subtotal - discount_amount, 2)

    return {
        "unit_price": round(args.unit_price, 2),
        "quantity": args.quantity,
        "subtotal": subtotal,
        "discount_percent": args.discount_percent,
        "discount_amount": discount_amount,
        "final_total": final_total,
        "currency": "USD",
    }


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "get_product_price": ToolSpec(
        name="get_product_price",
        description="Look up the unit price of a product from the catalog by name.",
        args_model=GetProductPriceInput,
        handler=get_product_price,
    ),
    "calculate_discount": ToolSpec(
        name="calculate_discount",
        description=(
            "Calculate subtotal, discount savings, and final total given a unit price, "
            "discount percentage, and optional quantity."
        ),
        args_model=CalculateDiscountInput,
        handler=calculate_discount,
    ),
}


def _build_parameters_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Build a clean OpenAI-compatible JSON Schema directly from a Pydantic model."""
    raw = model.model_json_schema()
    properties: dict[str, Any] = {}
    for prop_name, prop_schema in raw.get("properties", {}).items():
        cleaned = {k: v for k, v in prop_schema.items() if k != "title"}
        properties[prop_name] = cleaned

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if "required" in raw:
        schema["required"] = raw["required"]
    return schema


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI Chat Completions tool definitions generated from TOOL_REGISTRY."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": _build_parameters_schema(spec.args_model),
            },
        }
        for spec in TOOL_REGISTRY.values()
    ]


def execute_tool(name: str, raw_arguments: Optional[str]) -> ToolExecutionResult:
    """Safely parse, Pydantic-validate, and execute a registered tool.

    Never raises for bad LLM output or runtime tool errors; instead returns a
    structured JSON error payload so the LLM can inspect and self-correct.
    """
    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        payload = {
            "error": f"Unknown tool '{name}'.",
            "available_tools": sorted(TOOL_REGISTRY.keys()),
        }
        return ToolExecutionResult(
            tool_name=name,
            ok=False,
            output=json.dumps(payload),
            error_type="unknown_tool",
        )

    try:
        parsed_args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        payload = {
            "error": f"Invalid JSON arguments for tool '{name}': {exc.msg}.",
            "hint": "Provide a valid JSON object matching the tool parameter schema.",
        }
        return ToolExecutionResult(
            tool_name=name,
            ok=False,
            output=json.dumps(payload),
            error_type="invalid_json",
        )

    if not isinstance(parsed_args, dict):
        payload = {
            "error": f"Arguments for tool '{name}' must be a JSON object.",
        }
        return ToolExecutionResult(
            tool_name=name,
            ok=False,
            output=json.dumps(payload),
            error_type="invalid_arguments_type",
        )

    try:
        validated_args = spec.args_model.model_validate(parsed_args)
    except ValidationError as exc:
        details = [
            {
                "field": ".".join(str(part) for part in err["loc"]) or "root",
                "message": err["msg"],
            }
            for err in exc.errors()
        ]
        payload = {
            "error": f"Validation failed for tool '{name}'.",
            "details": details,
        }
        return ToolExecutionResult(
            tool_name=name,
            ok=False,
            output=json.dumps(payload),
            error_type="validation_error",
        )

    try:
        result = spec.handler(validated_args)
    except Exception as exc:  # pragma: no cover - defensive runtime guardrail
        payload = {
            "error": f"Tool '{name}' failed during execution: {exc}",
        }
        return ToolExecutionResult(
            tool_name=name,
            ok=False,
            output=json.dumps(payload),
            error_type="execution_error",
        )

    return ToolExecutionResult(
        tool_name=name,
        ok=True,
        output=json.dumps(result),
    )

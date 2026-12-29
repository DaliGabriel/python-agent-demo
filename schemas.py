from pydantic import BaseModel, ConfigDict, Field, StrictStr


class ProcessRequest(BaseModel):
    """Strict input payload for POST /process."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    task: StrictStr = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Non-empty user task or question for the agent.",
    )


class ProcessResponse(BaseModel):
    """Structured output returned by POST /process."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., description="Final natural-language response from the agent.")
    tools_used: list[str] = Field(
        default_factory=list,
        description="Ordered list of unique tools successfully executed during the run.",
    )
    iterations: int = Field(
        ...,
        ge=0,
        description="Total number of LLM reasoning iterations executed.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Total end-to-end execution latency in milliseconds.",
    )


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: str = "ok"


class GetProductPriceInput(BaseModel):
    """Validated arguments for the get_product_price tool."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    product_name: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="The name of the product to look up (e.g., 'widget', 'gadget').",
    )


class CalculateDiscountInput(BaseModel):
    """Validated arguments for the calculate_discount tool."""

    model_config = ConfigDict(extra="forbid")

    unit_price: float = Field(
        ...,
        gt=0,
        description="Price of a single unit in USD (must be greater than 0).",
    )
    discount_percent: float = Field(
        ...,
        ge=0,
        le=100,
        description="Discount percentage between 0 and 100.",
    )
    quantity: int = Field(
        default=1,
        ge=1,
        le=10_000,
        description="Number of units to calculate total price for (defaults to 1).",
    )

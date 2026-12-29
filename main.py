from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response

from agent import (
    AgentConfig,
    AgentLLMError,
    LLMAgent,
    configure_logging,
    create_openai_client,
)
from schemas import HealthResponse, ProcessRequest, ProcessResponse

logger = logging.getLogger("agent_service")


def _build_agent(config: AgentConfig) -> tuple[LLMAgent, object]:
    client = create_openai_client(config)
    agent = LLMAgent(
        client=client,
        model=config.model,
        timeout_seconds=config.timeout_seconds,
        max_iterations=config.max_iterations,
        max_retries=config.max_retries,
    )
    return agent, client


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load environment config and manage the shared AsyncOpenAI client lifecycle."""
    configure_logging()
    load_dotenv()

    config = AgentConfig.from_env()
    app.state.agent = None
    app.state.openai_client = None

    if config.api_key:
        agent, client = _build_agent(config)
        app.state.agent = agent
        app.state.openai_client = client
    else:
        logger.warning(
            "startup_missing_api_key",
            extra={
                "structured_fields": {
                    "detail": "OPENAI_API_KEY not set at startup; client will initialize lazily."
                }
            },
        )

    try:
        yield
    finally:
        client = getattr(app.state, "openai_client", None)
        if client is not None:
            await client.close()


app = FastAPI(
    title="LLM Tool-Calling Agent Service",
    description="Async, resilient FastAPI service demonstrating bounded LLM tool calling.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_agent(request: Request) -> Optional[LLMAgent]:
    """Resolve the shared LLMAgent instance, initializing lazily if configured."""
    agent: Optional[LLMAgent] = getattr(request.app.state, "agent", None)
    if agent is not None:
        return agent

    load_dotenv()
    config = AgentConfig.from_env()
    if not config.api_key:
        return None

    agent, client = _build_agent(config)
    request.app.state.agent = agent
    request.app.state.openai_client = client
    return agent


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Lightweight liveness check endpoint."""
    return HealthResponse(status="ok")


@app.post("/process", response_model=ProcessResponse)
async def process_task(
    payload: ProcessRequest,
    response: Response,
    agent: Optional[LLMAgent] = Depends(get_agent),
    x_request_id: Optional[str] = Header(default=None),
) -> ProcessResponse:
    """Process a user task through the bounded async LLM tool-calling agent."""
    if agent is None:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY environment variable is not set.",
        )

    request_id = (x_request_id or "").strip() or uuid4().hex[:12]
    response.headers["X-Request-ID"] = request_id

    try:
        return await agent.run(payload.task, request_id=request_id)
    except AgentLLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

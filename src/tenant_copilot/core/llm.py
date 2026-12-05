"""The LLM stack: Gemini as primary, Mistral and OpenRouter as ordered fallbacks.

No model name or key lives here. Providers are built from `Settings`, and a fallback only exists
when its API key is configured. Switching providers on failure is done by LangChain's
`ModelFallbackMiddleware`, which keeps tool calling working inside agents.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelFallbackMiddleware
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from tenant_copilot.core.config import Settings

# OpenRouter exposes an OpenAI-compatible API. We reach it with ChatOpenAI instead of the
# dedicated langchain-openrouter package, whose async calls ignored the configured timeout and
# hung in live tests, which would defeat the purpose of a fallback.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _with_total_deadline[M: BaseChatModel](model_cls: type[M]) -> type[M]:
    """Subclass `model_cls` so one async call can never outlive `deadline_seconds`.

    SDK timeouts bound each network read, not the whole call: a provider that keeps sending a
    byte now and then never trips them (a live OpenRouter fallback took 420 s with a 60 s
    timeout). The deadline wraps the whole call, SDK retries included, and raises
    `TimeoutError`, which is exactly what makes the next fallback take over.
    """

    class WithDeadline(model_cls):  # type: ignore[valid-type, misc]
        deadline_seconds: float = Field(default=60.0, gt=0)

        async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
            async with asyncio.timeout(self.deadline_seconds):
                return await super()._agenerate(*args, **kwargs)

    # Keep the provider's own name so traces still read "ChatOpenAI", not a wrapper name.
    WithDeadline.__name__ = WithDeadline.__qualname__ = model_cls.__name__
    return WithDeadline  # type: ignore[return-value]


DeadlineChatGoogle = _with_total_deadline(ChatGoogleGenerativeAI)
DeadlineChatMistral = _with_total_deadline(ChatMistralAI)
DeadlineChatOpenAI = _with_total_deadline(ChatOpenAI)


@dataclass(frozen=True)
class LLMStack:
    """A primary chat model plus the fallbacks to try, in order, if it fails."""

    primary: BaseChatModel
    fallbacks: tuple[BaseChatModel, ...] = ()

    def fallback_middleware(self) -> list[AgentMiddleware]:
        """Middleware to pass to `create_agent(..., middleware=...)`; empty if no fallbacks."""
        if not self.fallbacks:
            return []
        return [ModelFallbackMiddleware(*self.fallbacks)]

    def chat(self) -> Runnable[LanguageModelInput, Any]:
        """The primary model, falling back in order on failure (for plain, non-agent calls)."""
        if not self.fallbacks:
            return self.primary
        return self.primary.with_fallbacks(list(self.fallbacks))

    def structured(self, schema: type[BaseModel]) -> Runnable[LanguageModelInput, Any]:
        """A runnable that returns `schema` instances, trying each provider in order.

        Middleware only applies inside agents, so plain structured-output calls (extraction,
        grounded answers) get the same resilience here: every model is bound to the schema and
        chained with `with_fallbacks`.
        """
        primary = self.primary.with_structured_output(schema)
        if not self.fallbacks:
            return primary
        return primary.with_fallbacks(
            [model.with_structured_output(schema) for model in self.fallbacks]
        )


def build_llm_stack(settings: Settings) -> LLMStack:
    """Build the primary model and every fallback whose API key is configured."""
    retries = settings.llm_max_retries
    timeout = settings.llm_timeout_seconds

    primary = DeadlineChatGoogle(
        model=settings.model_name,
        google_api_key=settings.google_api_key,
        max_retries=retries,
        timeout=timeout,
        deadline_seconds=timeout,
    )

    fallbacks: list[BaseChatModel] = []
    if settings.mistral_api_key is not None and settings.mistral_model_name:
        fallbacks.append(
            DeadlineChatMistral(
                model=settings.mistral_model_name,
                api_key=settings.mistral_api_key,
                max_retries=retries,
                timeout=timeout,
                deadline_seconds=timeout,
            )
        )
    if settings.openrouter_api_key is not None and settings.openrouter_model_name:
        fallbacks.append(
            DeadlineChatOpenAI(
                model=settings.openrouter_model_name,
                api_key=settings.openrouter_api_key,
                base_url=OPENROUTER_BASE_URL,
                max_retries=retries,
                timeout=timeout,
                deadline_seconds=timeout,
            )
        )
    return LLMStack(primary=primary, fallbacks=tuple(fallbacks))

"""The LLM stack: Gemini as primary, Mistral and OpenRouter as ordered fallbacks.

No model name or key lives here. Providers are built from `Settings`, and a fallback only exists
when its API key is configured. Switching providers on failure is done by LangChain's
`ModelFallbackMiddleware`, which keeps tool calling working inside agents.
"""

from dataclasses import dataclass
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelFallbackMiddleware
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from tenant_copilot.core.config import Settings

# OpenRouter exposes an OpenAI-compatible API. We reach it with ChatOpenAI instead of the
# dedicated langchain-openrouter package, whose async calls ignored the configured timeout and
# hung in live tests, which would defeat the purpose of a fallback.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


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

    primary = ChatGoogleGenerativeAI(
        model=settings.model_name,
        google_api_key=settings.google_api_key,
        max_retries=retries,
        timeout=timeout,
    )

    fallbacks: list[BaseChatModel] = []
    if settings.mistral_api_key is not None and settings.mistral_model_name:
        fallbacks.append(
            ChatMistralAI(
                model=settings.mistral_model_name,
                api_key=settings.mistral_api_key,
                max_retries=retries,
                timeout=timeout,
            )
        )
    if settings.openrouter_api_key is not None and settings.openrouter_model_name:
        fallbacks.append(
            ChatOpenAI(
                model=settings.openrouter_model_name,
                api_key=settings.openrouter_api_key,
                base_url=OPENROUTER_BASE_URL,
                max_retries=retries,
                timeout=timeout,
            )
        )
    return LLMStack(primary=primary, fallbacks=tuple(fallbacks))

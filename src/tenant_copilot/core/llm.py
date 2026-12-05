"""The LLM stack: Gemini as primary, Mistral and OpenRouter as ordered fallbacks.

No model name or key lives here. Providers are built from `Settings`, and a fallback only exists
when its API key is configured. Switching providers on failure is done by LangChain's
`ModelFallbackMiddleware`, which keeps tool calling working inside agents.
"""

from dataclasses import dataclass

from langchain.agents.middleware import AgentMiddleware, ModelFallbackMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_openrouter import ChatOpenRouter

from tenant_copilot.core.config import Settings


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
            ChatOpenRouter(
                model=settings.openrouter_model_name,
                api_key=settings.openrouter_api_key,
                max_retries=retries,
                timeout=timeout,
            )
        )
    return LLMStack(primary=primary, fallbacks=tuple(fallbacks))

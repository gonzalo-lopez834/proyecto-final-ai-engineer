"""The LLM stack is Gemini first, then Mistral, then OpenRouter, wired as automatic fallbacks."""

from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_openai import ChatOpenAI

from tenant_copilot.core.config import Settings
from tenant_copilot.core.llm import LLMStack, build_llm_stack

ENV_NAMES = (
    "GOOGLE_API_KEY",
    "MODEL_NAME",
    "EMBEDDING_MODEL",
    "MISTRAL_API_KEY",
    "MISTRAL_MODEL_NAME",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL_NAME",
    "LLM_MAX_RETRIES",
    "LLM_TIMEOUT_SECONDS",
    "LANGSMITH_TRACING",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Tests must not depend on a developer's real environment or .env file."""
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    yield


def make_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "google_api_key": "g-key",
        "model_name": "gemini-test",
        "embedding_model": "embed-test",
    } | overrides
    return Settings(_env_file=None, **data)


ALL_PROVIDERS = {
    "mistral_api_key": "m-key",
    "mistral_model_name": "mistral-test",
    "openrouter_api_key": "o-key",
    "openrouter_model_name": "openrouter-test",
}


class FailingChatModel(BaseChatModel):
    """Simulates a provider that is down (quota exhausted, outage, timeout)."""

    @property
    def _llm_type(self) -> str:
        return "failing"

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("provider down")


def fake_reply(text: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=text)]))


# --- Building the stack from settings ---------------------------------------------------------


def test_primary_is_gemini_with_the_configured_model() -> None:
    stack = build_llm_stack(make_settings())

    assert isinstance(stack.primary, ChatGoogleGenerativeAI)
    assert stack.primary.model.endswith("gemini-test")


def test_without_fallback_keys_the_stack_has_no_fallbacks() -> None:
    stack = build_llm_stack(make_settings())

    assert stack.fallbacks == ()
    assert stack.fallback_middleware() == []


def test_fallbacks_are_mistral_then_openrouter() -> None:
    stack = build_llm_stack(make_settings(**ALL_PROVIDERS))

    first, second = stack.fallbacks
    assert isinstance(first, ChatMistralAI)
    assert first.model == "mistral-test"
    # OpenRouter speaks the OpenAI protocol, so it is reached through ChatOpenAI + its base URL
    assert isinstance(second, ChatOpenAI)
    assert second.model_name == "openrouter-test"
    assert second.openai_api_base == "https://openrouter.ai/api/v1"


def test_a_single_configured_fallback_is_used_alone() -> None:
    settings = make_settings(openrouter_api_key="o-key", openrouter_model_name="openrouter-test")

    stack = build_llm_stack(settings)

    assert len(stack.fallbacks) == 1
    assert isinstance(stack.fallbacks[0], ChatOpenAI)


def test_every_model_uses_the_configured_retry_limit() -> None:
    stack = build_llm_stack(make_settings(llm_max_retries=0, **ALL_PROVIDERS))

    for model in (stack.primary, *stack.fallbacks):
        assert model.max_retries == 0


# --- Fallback behaviour (no network: fake models) ---------------------------------------------


async def test_agent_answers_with_the_fallback_when_the_primary_fails() -> None:
    stack = LLMStack(primary=FailingChatModel(), fallbacks=(fake_reply("respuesta de respaldo"),))
    agent = create_agent(model=stack.primary, tools=[], middleware=stack.fallback_middleware())

    result = await agent.ainvoke({"messages": [("user", "hola")]})

    assert result["messages"][-1].content == "respuesta de respaldo"


async def test_the_second_fallback_is_tried_when_the_first_also_fails() -> None:
    stack = LLMStack(
        primary=FailingChatModel(),
        fallbacks=(FailingChatModel(), fake_reply("respuesta del segundo respaldo")),
    )
    agent = create_agent(model=stack.primary, tools=[], middleware=stack.fallback_middleware())

    result = await agent.ainvoke({"messages": [("user", "hola")]})

    assert result["messages"][-1].content == "respuesta del segundo respaldo"


async def test_the_error_surfaces_when_every_model_fails() -> None:
    stack = LLMStack(primary=FailingChatModel(), fallbacks=(FailingChatModel(),))
    agent = create_agent(model=stack.primary, tools=[], middleware=stack.fallback_middleware())

    with pytest.raises(RuntimeError, match="provider down"):
        await agent.ainvoke({"messages": [("user", "hola")]})


# --- Structured output with fallback ----------------------------------------------------------


class Verdict(BaseModel):
    ok: bool


class StructuredFake(GenericFakeChatModel):
    """A chat model whose structured output is either a fixed value or a provider failure."""

    result: Any = None
    asked_schemas: list[Any] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        self.asked_schemas.append(schema)

        def run(_: Any) -> Any:
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

        return RunnableLambda(run)


def fake(result: Any) -> StructuredFake:
    return StructuredFake(messages=iter([]), result=result, asked_schemas=[])


async def test_structured_output_uses_the_primary_model_when_it_works() -> None:
    primary, backup = fake(Verdict(ok=True)), fake(Verdict(ok=False))

    result = await LLMStack(primary, (backup,)).structured(Verdict).ainvoke("hola")

    assert result == Verdict(ok=True)
    assert primary.asked_schemas == [Verdict]


async def test_structured_output_falls_back_in_order_when_the_primary_fails() -> None:
    stack = LLMStack(
        fake(RuntimeError("quota")), (fake(RuntimeError("down")), fake(Verdict(ok=False)))
    )

    assert await stack.structured(Verdict).ainvoke("hola") == Verdict(ok=False)


async def test_structured_output_raises_when_every_model_fails() -> None:
    stack = LLMStack(fake(RuntimeError("quota")), (fake(RuntimeError("down")),))

    with pytest.raises(RuntimeError, match="quota|down"):
        await stack.structured(Verdict).ainvoke("hola")


async def test_structured_output_works_without_any_fallback() -> None:
    assert await LLMStack(fake(Verdict(ok=True))).structured(Verdict).ainvoke("x") == Verdict(
        ok=True
    )


# --- Plain chat with fallback -----------------------------------------------------------------


class FailingChat(GenericFakeChatModel):
    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("provider down")

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("provider down")


def replying(text: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=text)]))


async def test_chat_without_fallbacks_is_the_primary_model_itself() -> None:
    primary = replying("hola")

    assert LLMStack(primary).chat() is primary


async def test_chat_falls_back_to_the_next_model_when_the_primary_fails() -> None:
    failing = FailingChat(messages=iter([]))
    stack = LLMStack(failing, (FailingChat(messages=iter([])), replying("desde el respaldo")))

    reply = await stack.chat().ainvoke("hola")

    assert reply.content == "desde el respaldo"

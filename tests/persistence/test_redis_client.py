"""The Redis client is built from settings and returns raw bytes (vectors are binary)."""

from collections.abc import Iterator

import pytest
from redis.asyncio import Redis

from tenant_copilot.core.config import Settings
from tenant_copilot.persistence.redis_client import create_redis


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("GOOGLE_API_KEY", "MODEL_NAME", "EMBEDDING_MODEL", "REDIS_URL"):
        monkeypatch.delenv(name, raising=False)
    yield


def make_settings(**overrides: str) -> Settings:
    data = {"google_api_key": "g", "model_name": "m", "embedding_model": "e"} | overrides
    return Settings(_env_file=None, **data)


def test_client_points_at_the_configured_redis() -> None:
    client = create_redis(make_settings(redis_url="redis://cache.internal:6380/2"))

    kwargs = client.connection_pool.connection_kwargs
    assert isinstance(client, Redis)
    assert (kwargs["host"], kwargs["port"], kwargs["db"]) == ("cache.internal", 6380, 2)


def test_client_does_not_decode_responses_because_vectors_are_binary() -> None:
    client = create_redis(make_settings())

    assert client.connection_pool.connection_kwargs.get("decode_responses") in (False, None)

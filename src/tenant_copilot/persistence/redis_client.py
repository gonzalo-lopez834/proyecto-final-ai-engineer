"""Async Redis client built from settings."""

from redis.asyncio import Redis

from tenant_copilot.core.config import Settings


def create_redis(settings: Settings) -> Redis:
    """An async client for `REDIS_URL`.

    Responses are not decoded: vectors are binary and would be corrupted by UTF-8 decoding.
    Code that reads text fields decodes them itself.
    """
    return Redis.from_url(str(settings.redis_url), decode_responses=False)

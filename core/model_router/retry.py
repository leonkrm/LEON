"""Bounded retry and exponential backoff policy for transient AI runtime errors."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
from typing import TypeVar

import httpx

from core.model_router.errors import (
    ProviderAPIError,
    ProviderConnectionError,
    ProviderTimeoutError,
)


logger = logging.getLogger(__name__)
T = TypeVar("T")

DEFAULT_RETRYABLE_STATUS_CODES: tuple[int, ...] = (429, 502, 503, 504)


@dataclass(frozen=True)
class RetryPolicy:
    """Controls bounded retries for transient network and upstream gateway failures."""

    max_retries: int = 2
    initial_backoff_seconds: float = 0.1
    max_backoff_seconds: float = 4.0
    backoff_multiplier: float = 2.0
    retry_on_timeout: bool = False
    retryable_status_codes: tuple[int, ...] = DEFAULT_RETRYABLE_STATUS_CODES

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.initial_backoff_seconds < 0:
            raise ValueError("initial_backoff_seconds must be non-negative")
        if self.max_backoff_seconds < 0:
            raise ValueError("max_backoff_seconds must be non-negative")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be >= 1.0")


def parse_retry_after(response: httpx.Response) -> float | None:
    """Parse numeric HTTP Retry-After header seconds if present."""
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def build_httpx_timeout(
    read_timeout: float,
    *,
    connect_timeout: float = 10.0,
    write_timeout: float = 30.0,
    pool_timeout: float = 10.0,
) -> httpx.Timeout:
    """Build granular httpx.Timeout capping connect/write/pool to read_timeout."""
    read = float(read_timeout)
    if read <= 0:
        raise ValueError("Timeout must be positive")
    return httpx.Timeout(
        connect=min(float(connect_timeout), read),
        read=read,
        write=min(float(write_timeout), read),
        pool=min(float(pool_timeout), read),
    )


def is_retryable_error(error: Exception, policy: RetryPolicy) -> bool:
    """Return True strictly for transient errors safe to retry."""
    if isinstance(error, ProviderConnectionError):
        return True
    if isinstance(error, ProviderTimeoutError):
        return policy.retry_on_timeout
    if isinstance(error, ProviderAPIError):
        return (
            error.status_code is not None
            and error.status_code in policy.retryable_status_codes
        )
    return False


def compute_backoff_seconds(
    attempt: int,
    policy: RetryPolicy,
    *,
    retry_after: float | None = None,
) -> float:
    """Compute bounded exponential backoff for 0-indexed failed attempt."""
    delay = policy.initial_backoff_seconds * (policy.backoff_multiplier**attempt)
    if retry_after is not None and retry_after > delay:
        delay = retry_after
    return min(delay, policy.max_backoff_seconds)


async def execute_with_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    label: str,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Execute an async operation with bounded exponential backoff on transient failures."""
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as error:
            if attempt >= policy.max_retries or not is_retryable_error(
                error, policy
            ):
                raise
            retry_after = (
                error.retry_after
                if isinstance(error, ProviderAPIError)
                else None
            )
            delay = compute_backoff_seconds(
                attempt,
                policy,
                retry_after=retry_after,
            )
            attempt += 1
            logger.warning(
                "Transient failure in %s (attempt %d/%d): %s; retrying in %.2fs",
                label,
                attempt,
                policy.max_retries,
                error,
                delay,
            )
            if delay > 0:
                await sleep_fn(delay)

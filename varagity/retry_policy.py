"""The one retry policy every model and store client shares.

Each client decides what counts as transient for the SDK it wraps (connection
and timeout trouble, 5xx, 429) and passes that predicate in. Anything else,
an auth error or a bad request, surfaces on the first attempt.
"""

import logging
from collections.abc import Callable
from typing import Any

import tenacity
from tenacity import before_sleep_log, retry_base, stop_after_attempt, wait_exponential


def transient_retry[F: Callable[..., Any]](
    retry: retry_base, logger: logging.Logger
) -> Callable[[F], F]:
    """Retry a call while ``retry`` accepts its failure, up to 4 attempts, then re-raise.

    Backoff is exponential and capped at 10 s, with a WARNING before each
    sleep. Clients that wrap an SDK build it with ``max_retries=0``, so the
    SDK's own retries don't multiply these.

    Args:
        retry: The client's test for a transient failure.
        logger: The client module's logger, so the warnings keep its name.
    """
    return tenacity.retry(  # noqa: TID251  (the one sanctioned tenacity retry)
        retry=retry,
        wait=wait_exponential(multiplier=0.5, max=10),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )

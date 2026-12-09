"""Unit tests for ``varagity.retry_policy.transient_retry``, the clients' shared retry."""

import logging
from collections.abc import Callable

import pytest
from tenacity import retry_if_exception_type, wait_none

from varagity.retry_policy import transient_retry

LOGGER = logging.getLogger("tests.retry_policy.client")


class Transient(Exception):
    """A failure the predicate accepts."""


class Permanent(Exception):
    """A failure the predicate rejects."""


def failing(error: Exception, calls: list[int]) -> Callable[[], None]:
    """Build a retried function that records each attempt and always raises ``error``."""

    @transient_retry(retry_if_exception_type(Transient), LOGGER)
    def call() -> None:
        calls.append(1)
        raise error

    call.retry.wait = wait_none()  # type: ignore[attr-defined]
    return call


class TestTransientRetry:
    def test_a_transient_failure_gets_4_attempts_then_reraises(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        calls: list[int] = []
        call = failing(Transient("down"), calls)

        with caplog.at_level(logging.WARNING), pytest.raises(Transient, match="down"):
            call()

        assert len(calls) == 4
        warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
        assert len(warnings) == 3  # one before each sleep
        assert {record.name for record in warnings} == {LOGGER.name}

    def test_a_permanent_failure_is_tried_once(self, caplog: pytest.LogCaptureFixture) -> None:
        calls: list[int] = []
        call = failing(Permanent("bad request"), calls)

        with caplog.at_level(logging.WARNING), pytest.raises(Permanent):
            call()

        assert len(calls) == 1
        assert caplog.records == []

    def test_a_recovered_call_returns_its_value(self) -> None:
        attempts: list[int] = []

        @transient_retry(retry_if_exception_type(Transient), LOGGER)
        def flaky() -> str:
            attempts.append(1)
            if len(attempts) < 3:
                raise Transient("blip")
            return "ok"

        flaky.retry.wait = wait_none()  # type: ignore[attr-defined]

        assert flaky() == "ok"
        assert len(attempts) == 3

    def test_the_backoff_is_exponential_and_capped_at_10_seconds(self) -> None:
        @transient_retry(retry_if_exception_type(Transient), LOGGER)
        def call() -> None:
            raise Transient("down")

        wait = call.retry.wait  # type: ignore[attr-defined]
        assert (wait.multiplier, wait.max) == (0.5, 10)

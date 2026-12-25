"""Fixtures for the unit layer alone."""

import pytest

from varagity.config import Settings


@pytest.fixture(autouse=True)
def no_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's ``.env`` out of every unit test, as it is in CI.

    The suite builds ``Settings`` some 1,300 times, and parsing the file was
    16 of each one's 17 ms. It also let a setting changed for the live stack
    fail a unit test. The integration and e2e layers still read it: they
    need its credentials.
    """
    monkeypatch.setitem(Settings.model_config, "env_file", None)

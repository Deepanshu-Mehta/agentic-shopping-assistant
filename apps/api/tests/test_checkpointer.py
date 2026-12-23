"""The conversation store's connection setup. No Postgres needed: the connection pool is replaced by a stub."""

import pytest

from api.agents import checkpointer
from api.agents.checkpointer import CheckpointerUnavailableError, get_checkpointer
from api.core.config import config


@pytest.fixture(autouse=True)
def no_cached_checkpointer(monkeypatch):
    monkeypatch.setattr(checkpointer, "_checkpointer", None)
    monkeypatch.setattr(checkpointer, "_pool", None)


def test_missing_password_fails_before_connecting(monkeypatch):
    monkeypatch.setattr(config, "POSTGRES_PASSWORD", None)
    monkeypatch.setattr(checkpointer, "ConnectionPool", lambda *args, **kwargs: pytest.fail("must not connect"))
    with pytest.raises(CheckpointerUnavailableError, match="POSTGRES_PASSWORD"):
        get_checkpointer([])


def test_password_is_passed_separately_and_never_returned(monkeypatch):
    password = "p@ss%word$"  # characters that would break a URL
    seen = {}

    class FakePool:
        def __init__(self, conninfo, **options):
            seen.update(conninfo=conninfo, **options)

        def open(self, **options):
            raise ConnectionError("no database in unit tests")

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(config, "POSTGRES_PASSWORD", password)
    monkeypatch.setattr(checkpointer, "ConnectionPool", FakePool)
    with pytest.raises(CheckpointerUnavailableError) as error:
        get_checkpointer([])

    assert seen["kwargs"]["password"] == password and password not in seen["conninfo"]
    assert seen["closed"]  # the pool is closed when the connection fails
    assert password not in str(error.value)  # the message goes back to the client (503)

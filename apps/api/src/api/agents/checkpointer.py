"""Postgres checkpointer for the agent's conversations (see notebooks/week4/01-MultiTurn-Agent.ipynb).

LangGraph saves the graph state after every step under a thread_id, so the next question on the
same thread continues the conversation. One connection pool is shared by all requests; it is opened
on the first agent request, so the rest of the API works without Postgres.
"""

import logging
import threading

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from api.core.config import config

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT = 10  # seconds to wait for Postgres (or a free connection) before failing the request

_lock = threading.Lock()
_pool: ConnectionPool[Connection[DictRow]] | None = None
_checkpointer: PostgresSaver | None = None


class CheckpointerUnavailableError(Exception):
    pass


def get_checkpointer(allowed_types: list[type]) -> PostgresSaver:
    """Open the pool and create the checkpoint tables once, then reuse them.

    allowed_types: our own classes stored in the graph state. LangGraph loads only allowed types from
    a checkpoint (others are loaded with a warning today and will be blocked in a future version).
    """
    global _pool, _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    with _lock:
        if _checkpointer is not None:  # another request created it while we waited
            return _checkpointer
        if not config.POSTGRES_PASSWORD:
            raise CheckpointerUnavailableError("POSTGRES_PASSWORD is not set: add it to .env (see .env.example)")

        pool: ConnectionPool[Connection[DictRow]] = ConnectionPool(
            config.POSTGRES_URI,
            min_size=1,
            max_size=10,
            timeout=CONNECT_TIMEOUT,
            kwargs={
                # passed separately, not in the URL: no URL encoding needed for special characters
                "password": config.POSTGRES_PASSWORD,
                # same connection settings as PostgresSaver.from_conn_string
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
            open=False,
        )
        try:
            pool.open(wait=True, timeout=CONNECT_TIMEOUT)
            serde = JsonPlusSerializer(
                allowed_msgpack_modules=[(t.__module__, t.__name__) for t in allowed_types]
            )
            checkpointer = PostgresSaver(pool, serde=serde)
            checkpointer.setup()  # creates / migrates the checkpoint tables; safe to run again
        except Exception as e:
            pool.close()
            # don't put the connection details in the message: it is returned to the client
            raise CheckpointerUnavailableError(
                f"Can't connect to the conversation database (POSTGRES_URI): {type(e).__name__}"
            ) from e

        _pool, _checkpointer = pool, checkpointer
        logger.info("Postgres checkpointer ready")
        return checkpointer


def close_checkpointer() -> None:
    """Close the pool (on app shutdown)."""
    global _pool, _checkpointer
    with _lock:
        if _pool is not None:
            _pool.close()
        _pool, _checkpointer = None, None

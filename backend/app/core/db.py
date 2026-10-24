"""Small PostgreSQL connection-pool helper used by ingestion and audit storage."""
from __future__ import annotations

import logging
import threading
from typing import Optional

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)
_pool: Optional[ConnectionPool] = None
_pool_lock = threading.Lock()


def get_pool() -> ConnectionPool:
    """Return the shared PostgreSQL pool, opening it on first use."""
    global _pool
    if _pool is not None:
        return _pool

    with _pool_lock:
        if _pool is not None:
            return _pool
        settings = get_settings()
        if not settings.database_url.strip():
            raise RuntimeError(
                "DATABASE_URL is not configured. Create a Neon PostgreSQL database "
                "and set DATABASE_URL in your environment before starting the backend."
            )
        min_size = max(1, settings.postgres_pool_min_size)
        max_size = max(min_size, settings.postgres_pool_max_size)
        pool = ConnectionPool(
            conninfo=settings.database_url.strip(),
            min_size=min_size,
            max_size=max_size,
            timeout=15,
            check=ConnectionPool.check_connection,
            max_lifetime=max(60.0, settings.postgres_pool_max_lifetime_seconds),
            max_idle=max(30.0, settings.postgres_pool_max_idle_seconds),
            kwargs={"row_factory": dict_row},
            open=False,
        )
        try:
            pool.open(wait=True, timeout=15)
        except Exception:
            pool.close()
            raise
        _pool = pool
        logger.info("Connected to PostgreSQL using a connection pool (max_size=%d)", max_size)
        return _pool


def close_pool() -> None:
    """Close the shared pool during application shutdown."""
    global _pool
    with _pool_lock:
        pool = _pool
        _pool = None
    if pool is not None:
        pool.close()
        logger.info("PostgreSQL connection pool closed")

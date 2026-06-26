"""
MLOps Sentinel — Database Engine & Session Management.

Provides async SQLAlchemy engine with connection pooling and session factories
for both async (API) and sync (Airflow/scripts) contexts.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

# pyrefly: ignore [missing-import]
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.common.logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


class DatabaseManager:
    """Manages database connections for async and sync contexts.

    Usage:
        db = DatabaseManager(async_url, sync_url)
        await db.initialize()

        async with db.session() as session:
            result = await session.execute(query)

        await db.close()
    """

    def __init__(
        self,
        async_url: str,
        sync_url: str | None = None,
        pool_size: int = 20,
        max_overflow: int = 10,
        pool_recycle: int = 3600,
        echo: bool = False,
    ) -> None:
        self.async_engine = create_async_engine(
            async_url,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_recycle=pool_recycle,
            echo=echo,
            pool_pre_ping=True,
        )
        self.async_session_factory = async_sessionmaker(
            self.async_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

        # Sync engine for migrations and scripts
        if sync_url:
            self.sync_engine = create_engine(
                sync_url,
                pool_size=pool_size,
                max_overflow=max_overflow,
                pool_recycle=pool_recycle,
                echo=echo,
                pool_pre_ping=True,
            )
            self.sync_session_factory = sessionmaker(
                self.sync_engine,
                expire_on_commit=False,
            )
        else:
            self.sync_engine = None
            self.sync_session_factory = None

    async def initialize(self) -> None:
        """Create all tables (for development/testing)."""
        async with self.async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("database_initialized")

    async def close(self) -> None:
        """Close all database connections."""
        await self.async_engine.dispose()
        if self.sync_engine:
            self.sync_engine.dispose()
        logger.info("database_connections_closed")

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession, None]:
        """Provide an async transactional session scope.

        Commits on success, rolls back on exception, always closes.
        """
        session = self.async_session_factory()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    def sync_session(self) -> Session:
        """Get a sync session for scripts and Airflow tasks."""
        if not self.sync_session_factory:
            raise RuntimeError("Sync database URL not configured")
        return self.sync_session_factory()


# ---------------------------------------------------------------------------
# Global instance (initialized at app startup)
# ---------------------------------------------------------------------------
_db: DatabaseManager | None = None


def get_db() -> DatabaseManager:
    """Get the global DatabaseManager instance."""
    if _db is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _db


def init_db(async_url: str, sync_url: str | None = None, **kwargs: object) -> DatabaseManager:
    """Initialize the global DatabaseManager."""
    global _db
    _db = DatabaseManager(async_url, sync_url, **kwargs)  # type: ignore[arg-type]
    return _db

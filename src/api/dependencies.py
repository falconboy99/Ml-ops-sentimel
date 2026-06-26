"""
MLOps Sentinel — FastAPI Dependency Injection.

Provides database sessions and services to route handlers.
"""

from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession

from src.db import get_db


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Provide a database session for request handlers."""
    db = get_db()
    async with db.session() as session:
        yield session

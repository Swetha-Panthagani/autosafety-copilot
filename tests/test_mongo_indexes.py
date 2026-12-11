"""ensure_search_indexes must survive the api and the worker starting at the same time."""

from typing import Any

import pytest
from pymongo.errors import CollectionInvalid, OperationFailure

from app.config import get_settings
from app.db.mongo import CHUNKS, ensure_search_indexes


class _Cursor:
    def __init__(self, names: list[str]) -> None:
        self._names = names

    def __aiter__(self) -> "_Cursor":
        return self

    async def __anext__(self) -> dict[str, str]:
        if not self._names:
            raise StopAsyncIteration
        return {"name": self._names.pop(0)}


class _Chunks:
    def __init__(self, error: Exception | None) -> None:
        self.error = error

    async def list_search_indexes(self) -> _Cursor:
        return _Cursor([])

    async def create_search_indexes(self, models: list[Any]) -> None:
        if self.error:
            raise self.error


class _Db:
    def __init__(self, error: Exception | None) -> None:
        self.chunks = _Chunks(error)

    async def list_collection_names(self) -> list[str]:
        return []

    async def create_collection(self, name: str) -> None:
        raise CollectionInvalid(f"collection {name} already exists")

    def __getitem__(self, name: str) -> _Chunks:
        assert name == CHUNKS
        return self.chunks


async def test_concurrent_creation_is_not_an_error() -> None:
    db: Any = _Db(OperationFailure("duplicate index names for the same collection: abc"))
    assert await ensure_search_indexes(db, get_settings()) is True


async def test_other_failures_still_raise() -> None:
    db: Any = _Db(OperationFailure("not authorized"))
    with pytest.raises(OperationFailure):
        await ensure_search_indexes(db, get_settings())

"""MongoDB access using PyMongo's native async API.

Motor (the old async driver) was deprecated in May 2025 in favour of
`pymongo.AsyncMongoClient`, so this project uses the native client.
"""

from typing import Any

from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

MongoDoc = dict[str, Any]


def create_mongo_client(uri: str) -> AsyncMongoClient[MongoDoc]:
    # The client holds a connection pool; create it once per process (in the lifespan).
    return AsyncMongoClient(uri, serverSelectionTimeoutMS=3000, tz_aware=True)


def get_database(client: AsyncMongoClient[MongoDoc], name: str) -> AsyncDatabase[MongoDoc]:
    return client[name]


async def ping_mongo(client: AsyncMongoClient[MongoDoc]) -> bool:
    await client.admin.command("ping")
    return True

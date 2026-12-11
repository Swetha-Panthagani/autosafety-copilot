"""Download the public source documents listed in app/ingestion/sources.py.

Usage:  uv run python -m scripts.download_sources [--force]

Files go to data/sources/. Existing files are skipped unless --force is given.
If a site blocks automated downloads, download the PDF in a browser and save
it under data/sources/ with the filename shown in the error message.
"""

import argparse
import asyncio
import sys

import httpx

from app.config import get_settings
from app.ingestion.sources import SOURCES, Source

HEADERS = {"User-Agent": "autosafety-copilot/0.1 (source downloader)"}


async def _download(client: httpx.AsyncClient, source: Source, force: bool) -> bool:
    target = get_settings().data_dir / "sources" / source.filename
    if target.exists() and not force:
        print(f"skip      {source.id} (already downloaded)")
        return True
    try:
        resp = await client.get(source.url)
        resp.raise_for_status()
        if b"%PDF" not in resp.content[:1024]:
            raise ValueError(f"not a PDF (content-type {resp.headers.get('content-type')})")
    except (httpx.HTTPError, ValueError) as exc:
        print(f"FAILED    {source.id}: {exc}\n          save it manually as {target}")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(resp.content)
    print(f"ok        {source.id} ({len(resp.content) / 1e6:.1f} MB)")
    return True


async def main(force: bool) -> int:
    async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True, timeout=120) as client:
        results = await asyncio.gather(*(_download(client, s, force) for s in SOURCES))
    return 0 if all(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    sys.exit(asyncio.run(main(parser.parse_args().force)))

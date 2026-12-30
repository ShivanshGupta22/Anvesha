"""T28: HTTP 206 Partial Content byte-range PMTiles server."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _r416(detail: str, file_size: int) -> HTTPException:
    return HTTPException(
        status_code=416,
        detail=detail,
        headers={"Content-Range": f"bytes */{file_size}"},
    )


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse a single HTTP byte-range header into inclusive (start, end)."""
    match = _RANGE_RE.match(range_header.strip())
    if not match:
        raise _r416("Invalid Range header", file_size)
    start_str, end_str = match.groups()
    if start_str == "" and end_str == "":
        raise _r416("Empty byte range", file_size)

    if start_str == "":
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise _r416("Invalid suffix range", file_size)
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_str)
        end = min(int(end_str), file_size - 1) if end_str != "" else file_size - 1

    if start >= file_size or start > end or start < 0:
        raise _r416("Requested range not satisfiable", file_size)
    return start, end


def serve_pmtiles(path: Path, range_header: str | None) -> Response:
    """Serve a local .pmtiles file supporting HTTP 206 byte-range requests."""
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"PMTiles archive not found: {path.name}")

    file_size = path.stat().st_size
    if not range_header:
        return FileResponse(
            path=str(path),
            media_type="application/octet-stream",
            headers={
                "Accept-Ranges": "bytes",
                "Cache-Control": "public, max-age=3600",
            },
        )

    start, end = parse_byte_range(range_header, file_size)
    length = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        chunk = fh.read(length)

    return Response(
        content=chunk,
        status_code=206,
        media_type="application/octet-stream",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(length),
            "Cache-Control": "public, max-age=3600",
        },
    )

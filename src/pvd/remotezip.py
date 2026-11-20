"""Read members of a remote zip over HTTP range requests, without downloading the whole archive.

A zip keeps its central directory (the file index) at the end, so listing it costs a few MB,
and each member can then be fetched by its own byte range.
"""
from __future__ import annotations

import io
import zipfile

import requests


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, chunk: int = 1 << 20):
        self.url, self.pos, self.chunk = url, 0, chunk
        r = requests.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.bytes_read = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: off, io.SEEK_CUR: self.pos + off, io.SEEK_END: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        r = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=300)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        self.bytes_read += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def open_remote_zip(url: str) -> tuple[zipfile.ZipFile, HTTPRangeFile]:
    f = HTTPRangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20)), f

"""Random access into the 80 GB Zenodo zip with HTTP range requests.

The zip stores `rinex3_all.tar` uncompressed, so any tar member (one day's obs.crx.gz or nav.rnx.gz)
can be fetched with a single range request once its offset is known. The tar index is built once by
walking 512-byte headers and cached to data/cache/archive_index.csv.
"""
from __future__ import annotations

import csv
import gzip
import struct
import tarfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import requests

from .. import config


@dataclass(frozen=True)
class Member:
    name: str        # e.g. "./20250926/obs.crx.gz"
    size: int
    offset: int      # absolute byte offset of the member's data in the zip

    @property
    def day(self) -> str:
        return self.name.strip("./").split("/")[0]

    @property
    def kind(self) -> str:
        return "obs" if "obs" in self.name else "nav"


class ZenodoArchive:
    """Range-request client with polite pacing, 429 back-off and an on-disk tar index."""

    def __init__(self, url: str = config.ZENODO_ZIP_URL, min_interval: float = 0.6):
        self.url = url
        self.min_interval = min_interval
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "shipgnss-research-client"
        self._last = 0.0
        self._final_url: str | None = None
        self.index_path = config.CACHE / "archive_index.csv"
        self.bytes_fetched = 0

    # ------------------------------------------------------------------ low level
    def _resolve(self) -> str:
        if self._final_url is None:
            r = self.session.head(self.url, allow_redirects=True, timeout=60)
            r.raise_for_status()
            self._final_url = r.url
        return self._final_url

    def read(self, offset: int, size: int, retries: int = 8) -> bytes:
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(self._resolve(), timeout=600,
                                     headers={"Range": f"bytes={offset}-{offset + size - 1}"})
            except requests.RequestException:
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code in (429, 503):
                time.sleep(min(30 * (attempt + 1), 180))
                continue
            if r.status_code in (403, 410):          # signed redirect expired
                self._final_url = None
                continue
            r.raise_for_status()
            data = r.content
            if len(data) != size:
                raise IOError(f"short read {len(data)} != {size} at {offset}")
            self.bytes_fetched += len(data)
            return data
        raise IOError(f"gave up reading {size} bytes at {offset}")

    # ------------------------------------------------------------------ tar index
    def tar_data_start(self) -> int:
        hdr = self.read(0, 30)
        assert struct.unpack("<I", hdr[:4])[0] == 0x04034B50
        n_name, n_extra = struct.unpack("<HH", hdr[26:30])
        return 30 + n_name + n_extra

    def build_index(self, progress=print) -> list[Member]:
        """Walk tar headers (one 512-byte request per member). Resumable: appends to the CSV."""
        members = self.load_index() if self.index_path.exists() else []
        start = self.tar_data_start()
        if members:
            last = members[-1]
            off = last.offset + ((last.size + 511) // 512) * 512
        else:
            off = start
        end = start + config.TAR_SIZE
        with open(self.index_path, "a", newline="") as fh:
            wr = csv.writer(fh)
            if not members:
                wr.writerow(["name", "size", "offset"])
            while off + 512 <= end:
                block = self.read(off, 512)
                if block == b"\0" * 512:
                    break
                info = tarfile.TarInfo.frombuf(block, tarfile.ENCODING, "surrogateescape")
                data_off = off + 512
                if info.isfile():
                    m = Member(info.name, info.size, data_off)
                    members.append(m)
                    wr.writerow([m.name, m.size, m.offset])
                    fh.flush()
                    if progress and len(members) % 20 == 0:
                        progress(f"indexed {len(members)} members ({m.name})")
                off = data_off + ((info.size + 511) // 512) * 512
        return members

    def load_index(self) -> list[Member]:
        with open(self.index_path) as fh:
            return [Member(r["name"], int(r["size"]), int(r["offset"])) for r in csv.DictReader(fh)]

    def member(self, day: str, kind: str) -> Member:
        for m in self.load_index():
            if m.day == day and m.kind == kind:
                return m
        raise KeyError(f"{day} {kind} not in index")

    # ------------------------------------------------------------------ fetching
    def fetch(self, day: str, kind: str = "obs", force: bool = False) -> Path:
        """Download one member to data/raw/laura_bassi/<day>/ and return its path."""
        m = self.member(day, kind)
        out = config.RAW / "laura_bassi" / day / Path(m.name).name
        if out.exists() and out.stat().st_size == m.size and not force:
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(self.read(m.offset, m.size))
        tmp.replace(out)
        return out

    def header_text(self, day: str, nbytes: int = 262144) -> str:
        """First lines of a day's obs file (gzip -> Hatanaka header is plain RINEX header text)."""
        m = self.member(day, "obs")
        raw = self.read(m.offset, min(nbytes, m.size))
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        txt = d.decompress(raw).decode("ascii", errors="replace")
        head, _, _ = txt.partition("END OF HEADER")
        return head


def gunzip(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes())

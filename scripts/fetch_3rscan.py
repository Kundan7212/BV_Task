"""Bound one 3RScan download, with selective reads of the sequence ZIP."""

import argparse
import io
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from zlib import crc32

BASE = "https://campar.in.tum.de/public_datasets/3RScan/Dataset"
LIMITS = {"sequence.zip": 180_000_000, "semseg.v2.json": 2_000_000}
SCAN_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


class Download:
    def __init__(self, url: str, limit: int) -> None:
        self.url = url
        self.remaining = limit
        self.command = [
            "curl.exe",
            "--ssl-revoke-best-effort",
            "-fsS",
            "--connect-timeout",
            "25",
        ]
        headers = subprocess.check_output(
            [*self.command, "--head", "--max-time", "45", self.url]
        )
        lengths = re.findall(rb"(?im)^content-length:\s*(\d+)", headers)
        if not lengths:
            raise ValueError(f"no transfer size for {self.url}")
        self.size = int(lengths[-1])

    def read(self, start: int, size: int) -> bytes:
        if size < 0 or start < 0 or start + size > self.size or size > self.remaining:
            raise ValueError(f"range exceeds transfer budget for {self.url}")
        if size == 0:
            return b""
        self.remaining -= size
        data = subprocess.check_output(
            [
                *self.command,
                "--max-time",
                "300",
                "--max-filesize",
                str(size),
                "--range",
                f"{start}-{start + size - 1}",
                self.url,
            ]
        )
        if len(data) != size:
            raise ValueError(f"unexpected transfer length for {self.url}")
        return data


class RemoteZip(io.RawIOBase):
    def __init__(self, download: Download) -> None:
        super().__init__()
        self.source = download
        self.position = 0
        self.cached_at = 0
        self.cached = b""

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {
            io.SEEK_SET: 0,
            io.SEEK_CUR: self.position,
            io.SEEK_END: self.source.size,
        }[whence]
        self.position = base + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        available = self.source.size - self.position
        size = available if size < 0 else min(size, available)
        offset = self.position - self.cached_at
        if 0 <= offset and offset + size <= len(self.cached):
            data = self.cached[offset : offset + size]
        else:
            data = self.source.read(self.position, size)
        self.position += size
        return data

    def prefetch(self, offset: int, size: int) -> None:
        self.cached_at = offset
        self.cached = self.source.read(offset, min(size, self.source.size - offset))


def sequence(download: Download, output: Path) -> None:
    remote = RemoteZip(download)
    with ZipFile(remote) as archive:
        members = {
            PurePosixPath(name).name: name
            for name in archive.namelist()
            if not name.endswith("/")
        }
        frames = sorted(
            name.removesuffix(".color.jpg")
            for name in members
            if re.fullmatch(r"frame-\d+\.color\.jpg", name)
        )
        if len(frames) < 8:
            raise ValueError("sequence has fewer than eight RGB frames")
        positions = [(i * (len(frames) - 1)) // 7 for i in range(8)]
        names = [
            "_info.txt",
            *(
                f"{frames[i]}.{suffix}"
                for i in positions
                for suffix in ("color.jpg", "depth.pgm", "pose.txt")
            ),
        ]
        if any(name not in members for name in names):
            raise ValueError(f"required members absent: {set(names) - members.keys()}")
        output.mkdir(exist_ok=True)
        for name in names:
            item = archive.getinfo(members[name])
            target = output / name
            if target.exists():
                data = target.read_bytes()
                if len(data) == item.file_size and crc32(data) == item.CRC:
                    continue
                raise ValueError(
                    f"existing sequence member fails ZIP verification: {target}"
                )
            allowance = (
                item.compress_size + len(item.filename.encode()) + len(item.extra) + 256
            )
            remote.prefetch(item.header_offset, allowance)
            target.write_bytes(archive.read(item))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--type", required=True, choices=LIMITS)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("datasets/3rscan"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="use the separate, smaller restart allowance",
    )
    args = parser.parse_args()
    selected = json.loads(args.selection.read_bytes())["environments"]
    allowed = {room[visit] for room in selected for visit in ("reference", "rescan")}
    if (
        len(allowed) != 12
        or args.id not in allowed
        or any(not SCAN_ID.fullmatch(scan) for scan in allowed)
    ):
        parser.error("scan ID is outside the locked twelve-scan selection")
    script = args.root / "download.py"
    entry = runpy.run_path(str(script))["main"]

    def download_file(_url: str, out_file: str) -> None:
        output = Path(out_file)
        target = output.with_suffix("") if args.type == "sequence.zip" else output
        marker = output.with_suffix(output.suffix + ".started")
        if target.exists() and not (args.resume and args.type == "sequence.zip"):
            raise FileExistsError(target)
        reservation = marker.with_suffix(".resumed") if args.resume else marker
        reservation.touch(exist_ok=False)
        limit = (
            70_000_000
            if args.resume and args.type == "sequence.zip"
            else LIMITS[args.type]
        )
        download = Download(f"{BASE}/{args.id}/{args.type}", limit)
        if args.type == "sequence.zip":
            sequence(download, target)
        else:
            target.write_bytes(download.read(0, download.size))

    entry.__globals__["get_scans"] = (
        lambda url: sorted(allowed) if url.endswith("/release_scans.txt") else []
    )
    entry.__globals__["download_file"] = download_file
    sys.argv = [str(script), "--id", args.id, "--type", args.type, "-o", str(args.root)]
    entry()


if __name__ == "__main__":
    main()

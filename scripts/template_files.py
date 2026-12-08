from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "microtensor_subnet/validator/template_files.py"


def git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args], input=data, capture_output=True, check=True
    ).stdout


def blobs(repo: Path) -> set[str]:
    found: set[str] = set()
    for commit in git(repo, "rev-list", "--all").decode().split():
        for line in git(repo, "ls-tree", "-r", commit).decode().splitlines():
            meta, _, _ = line.partition("\t")
            kind, sha = meta.split()[1:3]
            if kind == "blob":
                found.add(sha)
    return found


def contents(repo: Path, shas: set[str]) -> list[bytes]:
    out = git(repo, "cat-file", "--batch", data="".join(f"{s}\n" for s in sorted(shas)).encode())
    found: list[bytes] = []
    at = 0
    while at < len(out):
        end = out.index(b"\n", at)
        size = int(out[at:end].split()[2])
        found.append(out[end + 1 : end + 1 + size])
        at = end + 2 + size
    return found


def variants(data: bytes) -> set[str]:
    forms = {data, data.replace(b"\r\n", b"\n")}
    forms.add(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    return {hashlib.sha256(form).hexdigest() for form in forms}


def render(digests: set[str]) -> str:
    lines = [
        "from typing import Final",
        "",
        "TEMPLATE_FILES: Final[frozenset[str]] = frozenset(",
        "    {",
        *(f'        "{digest}",' for digest in sorted(digests)),
        "    }",
        ")",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("template", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        git(args.template, "fetch", "--quiet", "origin")
    digests: set[str] = set()
    for data in contents(args.template, blobs(args.template)):
        digests |= variants(data)
    TARGET.write_bytes(render(digests).encode("utf-8"))
    print(f"{len(digests)} template file digests written to {TARGET}")


if __name__ == "__main__":
    main()

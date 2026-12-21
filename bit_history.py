"""Certify empirical fixed-width lookup scores on a synthetic bit stream."""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from typing import TextIO

MAX_WIDTH = 64


def _width(width: int) -> None:
    if type(width) is not int or not 0 <= width <= MAX_WIDTH:
        raise ValueError(f"width must be an integer from 0 through {MAX_WIDTH}")


def _bit(value: object) -> None:
    if type(value) is not int or value not in (0, 1):
        raise ValueError("the sequence must contain only integer bits 0 and 1")


def _history(key: int, width: int) -> str:
    return format(key, f"0{width}b") if width else ""


def solve(width: int, bits: Iterable[int]) -> dict:
    """Compute exact scores; input is consumed once and never stored in full."""
    _width(width)
    mask = (1 << width) - 1
    key = 0
    scanned = 0
    counts: dict[int, list[int]] = {}
    for bit in bits:
        _bit(bit)
        if scanned >= width:
            pair = counts.get(key)
            if pair is None:
                pair = counts[key] = [0, 0]
            pair[bit] += 1
        key = ((key << 1) | bit) & mask
        scanned += 1
    zeros = sum(pair[0] for pair in counts.values())
    ones = sum(pair[1] for pair in counts.values())
    error = sum(min(pair) for pair in counts.values())
    baseline = min(zeros, ones)
    rows = [{"history": _history(key, width), "zero": pair[0], "one": pair[1],
             "prediction": int(pair[1] > pair[0])} for key, pair in sorted(counts.items())]
    return {"version": 1, "width": width, "bits": scanned, "contexts": rows,
            "errors": error, "constant_errors": baseline, "gain": baseline - error}


def _natural(v: object) -> bool:
    return type(v) is int and v >= 0


def verify(width: int, bits: Iterable[int], certificate: object) -> bool:
    """Recount histories with a literal rolling queue; does not call solve()."""
    _width(width)
    names = ("version", "width", "bits", "errors", "constant_errors", "gain")
    if not isinstance(certificate, dict) or set(certificate) != {*names, "contexts"}:
        return False
    if not all(_natural(certificate[name]) for name in names):
        return False
    if certificate["version"] != 1 or certificate["width"] != width:
        return False
    rows = certificate["contexts"]
    if not isinstance(rows, list):
        return False
    claimed: dict[str, tuple[int, int]] = {}
    last = None
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"history", "zero", "one", "prediction"}:
            return False
        h, z, o, p = (row[k] for k in ("history", "zero", "one", "prediction"))
        if not isinstance(h, str) or len(h) != width or set(h) - {"0", "1"}:
            return False
        if (last is not None and last >= h) or not all(map(_natural, (z, o, p))):
            return False
        if not z+o or p != int(o > z):
            return False
        claimed[h] = (z, o)
        last = h

    # A separate representation and update rule from the solver's bitmask.
    window: deque[str] = deque(maxlen=width)
    seen: dict[str, list[int]] = {}
    scanned = 0
    for bit in bits:
        _bit(bit)
        if len(window) == width:
            h = "".join(window)
            pair = seen.get(h)
            if pair is None:
                pair = seen[h] = [0, 0]
            pair[bit] += 1
        window.append("1" if bit else "0")
        scanned += 1
    if scanned != certificate["bits"] or set(seen) != set(claimed):
        return False
    if any(tuple(seen[h]) != pair for h, pair in claimed.items()):
        return False
    count0 = sum(pair[0] for pair in seen.values())
    count1 = sum(pair[1] for pair in seen.values())
    correct = sum(max(pair) for pair in seen.values())
    error = count0 + count1 - correct
    baseline = count0 + count1 - max(count0, count1)
    return (certificate["errors"], certificate["constant_errors"], certificate["gain"]) == (
        error, baseline, baseline - error
    )


def parse_bits(stream: TextIO) -> Iterator[int]:
    """Read chunks as needed. Whitespace is ignored; any other symbol errors."""
    while True:
        chunk = stream.read(65_536)
        if not chunk:
            return
        for c in chunk:
            if c == "0" or c == "1":
                yield int(c)
            elif not c.isspace():
                raise ValueError(f"unexpected symbol {c!r} in bit input")


def _open(path: str):
    return nullcontext(sys.stdin) if path == "-" else open(path, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    solve_cmd = cmds.add_parser("solve", help="create an exact empirical score certificate")
    verify_cmd = cmds.add_parser("verify", help="recount and verify a certificate")
    for sub in (solve_cmd, verify_cmd):
        sub.add_argument("width", type=int, help=f"previous bits to use (0 through {MAX_WIDTH})")
        sub.add_argument("bits", help="binary text file or '-' to read stdin")
    verify_cmd.add_argument("certificate", help="JSON file or '-' to read stdin")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify" and args.bits == args.certificate == "-":
            raise ValueError("bit input and certificate cannot both come from stdin")
        if args.command == "solve":
            with _open(args.bits) as stream:
                print(json.dumps(solve(args.width, parse_bits(stream)), indent=2))
            return 0
        with _open(args.certificate) as handle:
            certificate = json.load(handle)
        with _open(args.bits) as stream:
            ok = verify(args.width, parse_bits(stream), certificate)
        print("VALID" if ok else "INVALID")
        return 0 if ok else 1
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

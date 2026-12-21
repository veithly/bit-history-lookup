import copy
import io
import itertools
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

from bit_history import parse_bits, solve, verify

ROOT = Path(__file__).resolve().parents[1]


def brute(width, seq):
    """Try every lookup table directly, not per-context majority counts."""
    points = [(tuple(seq[i-width:i]), seq[i]) for i in range(width, len(seq))]
    ordered = sorted({window for window, _ in points})
    decoded = [(ordered.index(window), target) for window, target in points]
    best = min(sum(rule[i] != label for i, label in decoded)
               for rule in itertools.product((0, 1), repeat=len(ordered)))
    constant = min(sum(label != b for _, label in points) for b in (0, 1))
    return best, constant


def losses(width, seq, certificate):
    table = {row["history"]: row["prediction"] for row in certificate["contexts"]}
    scored = []
    for i in range(width, len(seq)):
        history = "".join(map(str, seq[i-width:i]))
        scored.append(seq[i] != table[history])
    return sum(scored)


class ExactTests(unittest.TestCase):
    def check(self, width, seq):
        result = solve(width, iter(seq))
        self.assertTrue(verify(width, iter(seq), result))
        error, baseline = brute(width, seq)
        self.assertEqual((error, baseline, baseline-error),
                         (result["errors"], result["constant_errors"], result["gain"]))
        self.assertEqual(error, losses(width, seq, result))
        self.assertEqual(result, solve(width, seq))

    def test_exhaustive_2044(self):
        covered = 0
        for n in range(9):
            for seq in itertools.product((0, 1), repeat=n):
                for width in range(4):
                    self.check(width, seq)
                    covered += 1
        self.assertEqual(2044, covered)

    def test_seeded_1200(self):
        rng = random.Random(3132383)
        for trial in range(1200):
            n = rng.randrange(0, 41)
            width = rng.randrange(4)
            if trial % 3 == 0:
                period = [rng.randrange(2) for _ in range(rng.randrange(1, 8))]
                seq = [period[i % len(period)] for i in range(n)]
            else:
                seq = [rng.randrange(2) for _ in range(n)]
            self.check(width, seq)

    def test_boundary_ties_width64(self):
        for width, seq in [(0, []), (4, [0, 1]), (0, [0, 1]), (64, [1]*65+[0, 1])]:
            self.check(width, seq)
        self.assertEqual(
            [{"history": "", "zero": 1, "one": 1, "prediction": 0}],
            solve(0, [0, 1])["contexts"]
        )

    def test_real_stream_crosses_chunk_boundaries(self):
        class Once:
            run = False

            def __iter__(self):
                if self.run:
                    raise AssertionError("attempted repeated iteration")
                self.run = True
                stream = io.StringIO("0"*65_535 + "1\n0\t1")
                yield from parse_bits(stream)

        cert = solve(2, Once())
        self.assertEqual(65_538, cert["bits"])
        self.assertEqual(2, cert["constant_errors"])
        self.assertTrue(verify(2, Once(), cert))
        with self.assertRaises(ValueError):
            solve(1, parse_bits(io.StringIO("0"*65_536 + "x")))

    def test_invalid_cases(self):
        seq = [0, 0, 1, 1, 0, 1, 1, 0]
        c = solve(1, seq)
        muts = [
            dict(c, width=True), dict(c, bits=c["bits"]+1),
            dict(c, gain=c["gain"]+1), dict(c, errors=7),
            dict(c, contexts=list(reversed(c["contexts"]))),
            dict(c, contexts=c["contexts"] + c["contexts"]),
        ]
        changed = copy.deepcopy(c)
        changed["contexts"][0]["prediction"] ^= 1
        muts.append(changed)
        changed_count = copy.deepcopy(c)
        changed_count["contexts"][0]["zero"] += 1
        muts.append(changed_count)
        for bad in muts:
            self.assertFalse(verify(1, seq, bad))
        with self.assertRaises(ValueError):
            solve(65, seq)
        with self.assertRaises(ValueError):
            solve(1, [0, True])
        with self.assertRaises(ValueError):
            verify(1, [0, 3], c)


class CLITests(unittest.TestCase):
    def cli(self, *args, stdin=None):
        return subprocess.run([sys.executable, "-B", str(ROOT / "bit_history.py"), *args],
                              input=stdin, text=True, capture_output=True, check=False)

    def test_actual_file_and_stdin_entrypoints(self):
        for name in ("alternating", "varied"):
            p = str(ROOT / "examples" / (name+".bits"))
            solved = self.cli("solve", "1", p)
            self.assertEqual(0, solved.returncode, solved.stderr)
            cert = json.loads(solved.stdout)
            if name == "alternating":
                self.assertEqual((0, 7, 7), (cert["errors"], cert["constant_errors"], cert["gain"]))
            ok = self.cli("verify", "1", p, "-", stdin=solved.stdout)
            self.assertEqual((0, "VALID\n"), (ok.returncode, ok.stdout))
            cert["gain"] += 1
            bad = self.cli("verify", "1", p, "-", stdin=json.dumps(cert))
            self.assertEqual((1, "INVALID\n"), (bad.returncode, bad.stdout))
        piped = self.cli("solve", "0", "-", stdin="0 \n 1\t")
        self.assertEqual(2, json.loads(piped.stdout)["bits"])
        malformed = self.cli("solve", "1", "-", stdin="011x")
        self.assertEqual(2, malformed.returncode)
        conflict = self.cli("verify", "1", "-", "-", stdin="[]")
        self.assertEqual(2, conflict.returncode)


if __name__ == "__main__":
    unittest.main()

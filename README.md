# Bit-history lookup

An exact, dependency-free Python 3.9+ tool for checking an elementary
prediction exercise on **synthetic binary sequences**. Each lookup key is
the previous w bits, for a fixed width 0≤w≤64. The program finds the
lookup table that makes the fewest mistakes on the given input, and
produces a separately verifiable certificate.

```sh
python3 bit_history.py solve 1 examples/alternating.bits > result.json
python3 bit_history.py verify 1 examples/alternating.bits result.json
python3 -B -m unittest discover -s tests -v
```

The input is a text stream of 0s and 1s, optionally separated by
whitespace; any other input symbol is rejected. Use `-` for standard
input instead of a file. The score never counts the first w bits as
predictions, and width zero has one empty-history context (when the
input has any bits). An input shorter than w has no scored positions.

Each certificate row records its history, the exact number of subsequent
zero and one labels, and the better constant output for that history
(ties choose zero). These rows determine:

* `errors`: the sum of the minority counts across histories, which
  is an exact lower bound attained by this lookup table;
* `constant_errors`: the better of always zero and always one, scored
  on the same positions as the lookup table;
* `gain`: the difference in error counts, a nonnegative integer.

All decisions for different histories are independent, which proves
optimality. The solver counts with an integer shift register; the verifier
uses a separate queue representation and checks both the rows and totals.
Verification prints `VALID` or `INVALID` and exits 0 or 1. Malformed input
or usage errors exit 2. The Python API is `solve(width, bits)` and
`verify(width, bits, certificate)`, where bits is an iterable of integers.

The CLI reads bits in chunks and does not store the whole sequence. Counts
use O(d) entries for d observed histories; writing rows in sorted order
costs O(d log d) operations. The independent verifier stores each
observed history string (and at most w recent labels). Runtime and memory
grow with the number of distinct observed histories, not a table of all
2^w possible keys.

This is an in-sample exercise, not a statement about future predictive
performance or a randomness or security assessment. Both included streams
are synthetic. The tests independently enumerate every lookup table on
all 2,044 small input/width pairs and 1,200 seeded pairs, and exercise the
actual CLI, malformed certificates, and streaming behavior.

MIT licensed. See [LICENSE](LICENSE).

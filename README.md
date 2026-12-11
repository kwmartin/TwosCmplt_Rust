# twoscmplt_lib (Rust)

Two's-complement fixed-point arithmetic — the fourth library of the compatible family:
Python (CarrySave `lib/TwosCmpltLib.py`, class `TwoCmplt`, the reference),
Swift (`/home/Dropbox/programming/Swift/TwosCmplt`), Julia
(`/home/Dropbox/programming/julia/TwosCmpltLib`) and this crate. Same operations, widths,
signedness and flags; verified case by case against the shared vectors
`/home/Dropbox/programming/Python/CarrySave/tests/twoscmplt_vectors.yaml` (expected outputs
generated from the Python reference and frozen there; the Julia runner verifies the same file).

## Running the tests

    cd /home/Dropbox/programming/Rust/TwosCmplt_Lib
    cargo test    # 20 unit tests + the shared vector cases (3565 in the current file)

The vectors path comes from the environment variable `TWOSCMLTPLIB_VECTORS` (default: the
absolute path above); an optional single-op filter from `TWOSCMLTPLIB_VECTOR_OP`. No external
crates are used: the vectors' YAML subset — block style, plus the anchors (`&idN`) and aliases
(`*idN`) the generator's shared operand nodes produce — is parsed by the test itself
(`tests/twoscmplt_vectors.rs`).

## Layout

- `src/lib.rs` — the library and its unit tests (ported from the Python library's `test()`
  asserts, plus a seeded carry-save-adder property test).
- `tests/twoscmplt_vectors.rs` — the vector runner (YAML-subset parser + the 74-operation
  dispatch, mirroring the Julia runner `test/runtests.jl`).

## Limits (full list in the `src/lib.rs` module docs)

- `nbits` is 1..=63, the family limit stated by the Julia library; the Python reference is
  arbitrary-precision. Results wider than 63 bits (wide products, long concatenations) panic
  with a clear message rather than silently wrapping. Intermediate sums and products are
  computed exactly in 128 bits, so every representable width is exact.
- Modes are arguments, not globals: `AddMode::{Overflow, Saturate}` for `add_mode`/`sub_mode`;
  `mul_truncate` and `multN_trunc` are the truncating variants (Python `Glbls` equivalents).
- `setBit`/`setBits`/`set`/`setNbits` return a new value (as the Julia library); the Python
  methods mutate in place.
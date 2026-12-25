# twoscmplt_lib (Rust)

Two's-complement fixed-point arithmetic — the fourth library of the compatible family:
Python (CarrySave `lib/TwosCmpltLib.py`, class `TwoCmplt`, the reference),
Swift (`/home/Dropbox/programming/Swift/TwosCmplt`), Julia
(`/home/Dropbox/programming/julia/TwosCmpltLib`) and this crate. Same operations, widths,
signedness and flags; verified case by case against the shared vectors
`/home/Dropbox/programming/Python/CarrySave/tests/twoscmplt_vectors.yaml` (expected outputs
generated from the Python reference and frozen there; the Julia runner verifies the same file).

The crate also carries the family's second shared component: `archsim`, the cycle-by-cycle
simulator of the SimLib structural cell YAML netlists — the Rust peer of Swift's
`ArchStruct.swift` and Julia's `archsim/src/ArchStruct.jl`, hand-ported from CarrySave
`lib/arch_netlist.py`'s `Struct` and verified against it net by net, period by period.

## Running the tests

From this folder. (DigRepo's copy, `twoscmplt_rust/`, holds the sources without `tests/`: there only the unit tests run.)

    cargo test    # library units + the shared vectors (3565 cases) + the YAML readers
                  # + the structural simulator's unit tests

- The vectors path comes from `TWOSCMLTPLIB_VECTORS` (default: the absolute path above); an
  optional single-op filter from `TWOSCMLTPLIB_VECTOR_OP`.
- `tests/archsim_unit.rs` builds small netlists from the real std28_lib symbols and checks them
  by hand (combinational pass, clocked loads/clears/power-up, the two-phase Moore rule, the
  wire protocol through the binary, the load-time refusals). The tests skip with a notice when
  the std28_lib root is absent.
- No external crates are used anywhere: the vectors' YAML subset (block style, anchors
  `&idN`/aliases `*idN`) is parsed by `tests/twoscmplt_vectors.rs`; the netlists' YAML subset
  (block + flow style) by `src/yamlmini.rs`.

## The structural simulator (archsim)

    use twoscmplt_lib::archsim::Struct;
    let s = Struct::new("/path/to/cell.yml", true)?;     // use_models, as Python's Struct
    let rows = s.run_cycles(&periods, Some(&["XR", "XQ"]), None)?;   // hex rows per period
    // or one period at a time:  let out = s.step(&inputs, state.as_ref())?;

The wire protocol (the `archsim_run` binary, `cargo build --release` then
`target/release/archsim_run REQ.json OUT.txt` or `--models`) is exactly ArchSimRun.swift's:
JSON request `{"yml", "use_models", "mode": "cycles"|"steps", "save", "inputs": [{NET: hex}]}`,
answer = net names on line 1 (sorted, or the requested ones in their order), then one line of
lowercase hex per period. A CarrySave `lib/rust_struct.py` bridge can compare Python against
it the way `swift_struct.py` / `julia_struct.py` compare their ports; the full gate run
(36 structural + 4 gate-level netlists of SimLib `dsp/`, the family's 200-period random
stimulus, both modes, 0 differences required) passed on 2026-12-11.

- std28_lib root: `/home/martin/.xschem/verilogParse/lib/std28_lib`, overridable with
  `TWOSCMLTPLIB_STD28` (the same constant the Swift and Julia ports hard-code).
- `ARCHSIM_TRACE=1` makes the binary print the settle/clear/load decisions to stderr.
- Debugging aids: `cargo run --example dump_nets -- FILE.yml` (the compiled net table with
  offsets) and `cargo run --example dump_yaml -- FILE.yml [KEY]` (what the YAML reader sees).

## Layout

- `src/lib.rs` — the arithmetic library and its unit tests (ported from the Python library's
  `test()` asserts, plus a seeded carry-save-adder property test).
- `src/yamlmini.rs` — the netlist YAML reader (block + flow style, quoted scalars always
  strings, PyYAML typing for plain scalars); `src/jsonmini.rs` — the request JSON reader.
- `src/archsim/` — `mod.rs` (docs, hex/limb helpers), `reader.rs` (the netlist compiled at
  load time: pins, widths, drivers, model programs), `models.rs` (the `MODELS`/`SEQ` rules),
  `sim.rs` (the arena, `run`, `step`, `run_cycles`, the state).
- `src/bin/archsim_run.rs` — the ArchSim-style CLI.
- `tests/twoscmplt_vectors.rs`, `tests/yamlmini.rs`, `tests/archsim_unit.rs` — the test suites.

## Limits (full list in the `src/lib.rs` module docs)

- `nbits` is 1..=63, the family limit stated by the Julia library; the Python reference is
  arbitrary-precision. Results wider than 63 bits (wide products, long concatenations) panic
  with a clear message rather than silently wrapping. Intermediate sums and products are
  computed exactly in 128 bits, so every representable width is exact.
- Modes are arguments, not globals: `AddMode::{Overflow, Saturate}` for `add_mode`/`sub_mode`;
  `mul_truncate` and `multN_trunc` are the truncating variants (Python `Glbls` equivalents).
- `setBit`/`setBits`/`set`/`setNbits` return a new value (as the Julia library); the Python
  methods mutate in place.
- archsim: nets may be any width (384-bit 2-D buses included — they live in the flat arena),
  but a pin of a modelled or sequential cell must be ≤ 64 bits (model pins reach 32 in the
  netlist set; the load refuses wider ones with a clear message). `yamlmini` does not read
  anchors/aliases, block scalars or multi-line quoted scalars (none occur in the netlist set;
  the vectors file has anchors and keeps its own parser). Generated straight-line code for the
  hottest cells — the layer Swift's `ArchStructCodegen` and Julia's `FastGen` add on top,
  about 4x further — is deliberate future work.

## Licence

Apache License 2.0 (`LICENSE.txt`).

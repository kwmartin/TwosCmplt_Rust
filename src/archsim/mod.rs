//! archsim — the cycle-by-cycle simulator of the SimLib structural cell YAML netlists, the Rust
//! peer of Swift's `ArchStruct.swift` and Julia's `archsim/src/ArchStruct.jl`: hand ports of the
//! CarrySave `Struct` class (`lib/arch_netlist.py`), expression for expression, verified against
//! Python by comparison rather than translated automatically (docs/procedures/swift_sim.md §5).
//!
//! One YAML file per cell lists library-cell instances connected by bit expressions
//! (`NET[hi:lo]`, 2-D buses `NET[a:b][hi:lo]`, `{x, y}` MSB-first concatenation, `N{x}`
//! repetition, `N'bBITS` literals). Pins of a cell come from its xschem `.sym` in std28_lib or
//! from a nested structural file (`file:`); sequential cells (`state: true`) are simulated by
//! `step`: logic from the inputs and register outputs, then the registers load at the falling
//! edge of CLK; an active clear (R / INIT high) forces the output to 0 within the period;
//! registers on a derived clock load at a boundary only when their clock net falls, taking the
//! input from the period before the edge. Moore state-sub-cells (a `file:` cell flagged `state`
//! that is not one of the SEQ models) contribute outputs from their state only while the period
//! settles; their next state is computed once, from the settled inputs.
//!
//! Wire protocol (as Swift's ArchSimRun.swift and Julia's run.jl, so a CarrySave
//! `lib/rust_struct.py` bridge can compare Python with Rust the way it compares Swift and
//! Julia): a JSON request `{"yml": path, "use_models": bool, "mode": "cycles"|"steps",
//! "save": [names]|null, "inputs": [{NET: hex}, ...]}` answered with text — line 1 the net
//! names (sorted), then one line per period with each net's value as lowercase hex
//! (Python `f"{x:x}"`, the raw unsigned bit pattern). See `src/bin/archsim_run.rs`;
//! `--models` lists the model names the port simulates.
//!
//! Speed choices over the Python original (simulation time is of the highest importance):
//! nets become runs of bits in one flat `u64`-limb arena with offsets fixed at load time;
//! every bit reference is resolved to an absolute arena bit at load time; models and sequential
//! rules dispatch through resolved enum ids and pin indices, never string keys or hashes; all
//! scratch buffers are allocated once per `Struct` and reused across periods; the hot path does
//! no allocation except the returned rows. Semantics stay Python's: instance-list evaluation
//! order, the ≤8-pass settle loop, the power-up rule, and the two-phase Moore handling above.
//! Generated code (`codegen.rs`, as Swift's `ArchStructCodegen`): the cells of the netlists in
//! `archsim_gen.txt` (and every body they use) have their evaluation pass and settle checks
//! written out as straight-line Rust in `generated.rs`, used when the fingerprint of the
//! compiled tables matches (`ARCH_NOGEN=1`: interpret). Regenerate after a netlist or reader
//! change: `cargo run --release --bin archsim_gen [YML ...]`, then `cargo build --release`.
//! 2026-12-11, g23, ms per period: CMPLX_FLTR3E 0.0351 -> 0.0169, CMPLX_RSNTR1 0.0425 -> 0.0206,
//! LDI_RSNTR4 0.0506 -> 0.0209.

pub mod codegen;
mod generated;
pub mod models;
pub mod reader;
pub mod sim;

pub use models::{ModelId, SeqId};
pub use sim::{State, StepOut, Struct};

/// The designer's std28_lib, used when neither the environment variable `TWOSCMLTPLIB_STD28` nor a
/// `std28_lib` beside this package (a DigRepo copy) gives one: `std28()`.
pub const STD28_DEF: &str = "/home/martin/.xschem/verilogParse/lib/std28_lib";
/// The cell library root: `TWOSCMLTPLIB_STD28`, else `std28_lib` beside this package, else
/// `STD28_DEF`; the rule of the Swift and Julia ports.
pub fn std28() -> std::path::PathBuf {
    if let Ok(e) = std::env::var("TWOSCMLTPLIB_STD28") {
        if !e.is_empty() {
            return e.into();
        }
    }
    let beside = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).with_file_name("std28_lib");
    if beside.is_dir() { beside } else { STD28_DEF.into() }
}
/// The supply pin name skipped everywhere (Python `SUPPLY`).
pub const SUPPLY: &str = "VDD,VSS";
/// Sentinel net id for a constant bit — never interned (Python's `('1', v)` references).
pub const CONST_NET: u32 = u32::MAX;

/// Every fallible operation answers `Result<_, String>`; messages carry the cell/line context
/// the Python `ValueError`s carry (port discipline: a refusal names what and where).
pub type R<T> = Result<T, String>;

/// An unsigned hex value as limbs, least-significant 64-bit group first. Accepts any width;
/// the caller masks to the net's width (as Swift's `setInput` deposits min(64, remaining) per
/// group). A negative value is refused, as ArchSimRun does.
pub fn hex_to_limbs(h: &str) -> R<Vec<u64>> {
    let t = h.trim();
    if t.starts_with('-') {
        return Err(format!("input given as a negative hex value {t:?}"));
    }
    let b = t.as_bytes();
    let mut limbs: Vec<u64> = Vec::new();
    let mut end = b.len();
    while end > 0 {
        let start = end.saturating_sub(16);
        let mut v: u64 = 0;
        for &c in &b[start..end] {
            v = (v << 4) | hexdigit(c)?;
        }
        limbs.push(v);
        end = start;
    }
    while limbs.len() > 1 && *limbs.last().unwrap() == 0 {
        limbs.pop();
    }
    Ok(limbs)
}

fn hexdigit(c: u8) -> R<u64> {
    match c {
        b'0'..=b'9' => Ok((c - b'0') as u64),
        b'a'..=b'f' => Ok((c - b'a' + 10) as u64),
        b'A'..=b'F' => Ok((c - b'A' + 10) as u64),
        _ => Err(format!("bad hex digit {:?}", c as char)),
    }
}

/// Limbs as Python `f"{x:x}"`: lowercase, unpadded, "0" when zero.
pub fn limbs_to_hex(limbs: &[u64]) -> String {
    match limbs.iter().rposition(|&w| w != 0) {
        None => "0".to_string(),
        Some(t) => {
            let mut s = format!("{:x}", limbs[t]);
            for &w in limbs[..t].iter().rev() {
                s += &format!("{:016x}", w);
            }
            s
        }
    }
}

#[inline]
pub fn get_bit(arena: &[u64], bit: usize) -> u64 {
    (arena[bit >> 6] >> (bit & 63)) & 1
}

#[inline]
pub fn set_bit(arena: &mut [u64], bit: usize, v: u64) {
    if v != 0 {
        arena[bit >> 6] |= 1u64 << (bit & 63);
    } else {
        arena[bit >> 6] &= !(1u64 << (bit & 63));
    }
}

/// `Struct.signed(r, net)`: the low `width` bits of a net's value as a two's-complement number.
/// Returns i128, so widths up to 127 bits are exact; wider nets are not represented (none of the
/// simulation results the bridges consume is wider; the recorders pack 24-bit words instead).
pub fn signed_of(limbs: &[u64], width: u32) -> i128 {
    assert!(width >= 1 && width <= 127, "signed_of: width {width} out of 1..=127");
    let mut u: u128 = 0;
    for (i, &w) in limbs.iter().enumerate() {
        if (64 * i) >= width as usize {
            break;
        }
        u |= (w as u128) << (64 * i);
    }
    let mask = (1u128 << width) - 1;
    u &= mask;
    ((u << (128 - width)) as i128) >> (128 - width)
}

/// The model names the port simulates: the keys of Python's `MODELS` (its `SEQ` keys are all
/// also `MODELS` keys), as the peers' `--models` / `modelNames()` list them.
pub fn model_names() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    for id in [
        ModelId::Xor3, ModelId::Maj3, ModelId::Xor2, ModelId::Buf, ModelId::Inv, ModelId::Tilo,
        ModelId::Tihi, ModelId::Mux, ModelId::Reg, ModelId::Jk, ModelId::Xnor2, ModelId::Nand2,
        ModelId::Nor2, ModelId::Se2diff, ModelId::Der, ModelId::Ter, ModelId::Rg, ModelId::Rec,
        ModelId::Dx, ModelId::Ler, ModelId::Dr, ModelId::Regs, ModelId::CsaA3, ModelId::CsaA2s1,
        ModelId::CsaA2s1e, ModelId::Cla, ModelId::Inc, ModelId::Lut, ModelId::DtctZero,
        ModelId::Dbuf, ModelId::Tdr,
    ] {
        v.push(id.name());
    }
    v.sort_unstable();
    v
}
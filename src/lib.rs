//! # twoscmplt_lib
//!
//! Two's-complement fixed-point arithmetic — the fourth library of the compatible family:
//! Python (`/home/Dropbox/programming/Python/CarrySave/lib/TwosCmpltLib.py`, class `TwoCmplt`,
//! the reference), Swift (`/home/Dropbox/programming/Swift/TwosCmplt`,
//! `Sources/SharedTypes/TwoCmplt.swift`), Julia (`/home/Dropbox/programming/julia/TwosCmpltLib`,
//! module `TwosCmpltLib`) and this Rust crate.
//!
//! Compatibility is verified against the shared vectors
//! (`/home/Dropbox/programming/Python/CarrySave/tests/twoscmplt_vectors.yaml`; expected outputs
//! were generated from the Python reference and are frozen there). The Julia runner verifies the
//! same file (`julia/TwosCmpltLib/test/runtests.jl`). Here, `cargo test` runs the unit tests
//! below plus `tests/twoscmplt_vectors.rs`, which reads that file (path override: the environment
//! variable `TWOSCMLTPLIB_VECTORS`).
//!
//! A `TwoCmplt` is the masked bit pattern `val`, the width `nbits`, the `signed` flag, and the
//! `ovflw`/`crry` flags set by the producing operation (`zero` is computed). Semantics follow the
//! Python reference exactly: `+`/`-` take the wider operand's width and are signed if EITHER
//! operand is signed (a negative int counts as signed); `*` and `multN` give `na+nb` bits of the
//! signed values; `<<` never widens; `>>` is arithmetic on the signed value; `%` keeps the sign
//! of the dividend and `floormodq` the sign of the divisor; `/` and `fdivq` saturate on a zero
//! divisor while `%`/`floormodq` panic. Modes (overflow/saturate, round/truncate) are arguments,
//! not globals.
//!
//! Limits and deviations from the Python reference (documented; none exercised by the shared
//! vectors):
//! - `nbits` is 1..=63 (the family limit, as the Julia library; the Python reference is
//!   arbitrary-precision). Results wider than 63 bits (wide products, long concatenations) panic
//!   with a clear message rather than silently wrapping. Intermediate sums and products are
//!   computed exactly in 128 bits, so every representable width is exact — closer to the
//!   reference than the Julia library, whose 64-bit intermediates wrap above 63 bits.
//! - `setBit`/`setBits`/`set`/`setNbits` return a new value (as the Julia library); the Python
//!   methods mutate in place.
//! - `csS3m2`'s carry is masked to the width (as Julia); the Python `csS3m2` returns a raw,
//!   unmasked int.
//! - An empty `concatSegs` list gives nbits 0 in the Python reference; this library requires
//!   1..=63 bits and panics.
//! - The circuit helpers (stgkr, stgkq, mult4pi, rotate) stay in the Python library; they are
//!   not part of the shared operation set.

#![allow(non_snake_case)] // family names (csA3, slctBts, setNbits, toDbl, andR, ...) stay as in the other libraries

pub mod yamlmini;
pub mod archsim;
pub mod jsonmini;
pub mod tpsim;

use std::cmp::Ordering;
use std::fmt;

/// The family width limit: `nbits` is 1..=MAX_BITS (the Julia library's documented limit).
pub const MAX_BITS: u8 = 63;

/// A fixed-width two's-complement value.
///
/// The fields are public (as in the Julia library): `val` is the masked bit pattern, the other
/// fields the width, signedness and the two flags. Construct through `TwoCmplt::new` (which
/// masks and applies the negative-forces-signed rule); the fields of a value returned by an
/// operation are already final.
#[derive(Clone, Copy, Debug)]
pub struct TwoCmplt {
    /// The masked bit pattern, 0 .. 2^nbits-1.
    pub val: i64,
    /// The width in bits, 1..=MAX_BITS.
    pub nbits: u8,
    /// True when the value is interpreted as signed.
    pub signed: bool,
    /// Set by the producing operation: the exact result did not fit nbits bits.
    pub ovflw: bool,
    /// Set by the producing + or -: the carry out of the top bit (sub: 1 = no borrow).
    pub crry: bool,
}

/// The n-bit mask (2^n - 1), computed in u64 (at n = 63, 1i64 << 63 is negative — the
/// signed-shift trap, as in the Julia library).
#[inline]
pub fn msk(n: u8) -> i64 {
    assert!(n <= MAX_BITS, "nbits must be <= {MAX_BITS}, got {n}");
    ((1u64 << n) - 1) as i64
}

#[inline]
fn msk_i128(n: u8) -> i128 {
    assert!(n <= MAX_BITS, "nbits must be <= {MAX_BITS}, got {n}");
    ((1u128 << n) - 1) as i128
}

/// The signed value of the n-bit pattern x (two's complement).
#[inline]
pub fn cmpl2int(x: i64, n: u8) -> i64 {
    assert!(n >= 1 && n <= MAX_BITS, "nbits must be 1..={MAX_BITS}, got {n}");
    (x & msk(n - 1)) - (x & (1i64 << (n - 1)))
}

/// x as an n-bit two's-complement pattern (sign-extends a negative x).
#[inline]
pub fn int2cmpl(x: i64, n: u8) -> i64 {
    x & msk(n)
}

/// Whether the exact integer x fits nbits with the given signedness (Python _fits).
fn fits(x: i128, n: u8, signed: bool) -> bool {
    debug_assert!(n >= 1 && n <= MAX_BITS);
    if signed {
        let h = 1i128 << (n - 1);
        -h <= x && x < h
    } else {
        0 <= x && x < (1i128 << n)
    }
}

/// The representable value nearest to x (saturating arithmetic, Python _clamp).
fn clampv(x: i128, n: u8, signed: bool) -> i128 {
    let (lo, hi) = if signed {
        let h = 1i128 << (n - 1);
        (-h, h - 1)
    } else {
        (0, msk_i128(n))
    };
    x.clamp(lo, hi)
}

/// A result: val masked to n bits, with the signedness the operation's rule gives and the flags
/// of the producing operation (Python _mk; masking first keeps a negative val from forcing
/// signed — that rule is for values given by the user).
fn mk(val: i128, n: u8, signed: bool) -> TwoCmplt {
    mkf(val, n, signed, false, false)
}

#[inline]
fn mk64(val: i64, n: u8, signed: bool) -> TwoCmplt {
    mk(val as i128, n, signed)
}

fn mkf(val: i128, n: u8, signed: bool, ovflw: bool, crry: bool) -> TwoCmplt {
    assert!(n >= 1 && n <= MAX_BITS, "TwoCmplt width must be 1..={MAX_BITS} bits, got {n}");
    TwoCmplt {
        val: ((val as u128) & ((1u128 << n) - 1)) as i64,
        nbits: n,
        signed,
        ovflw,
        crry,
    }
}

impl TwoCmplt {
    /// The user constructor: masks val to nbits; a negative val forces signed (as Python
    /// __init__ and Swift init). Defaults: 16 bits, unsigned (TwoCmplt::default).
    pub fn new(val: i64, nbits: u8, signed: bool) -> Self {
        let signed = signed || val < 0;
        mk64(val, nbits, signed)
    }

    /// True when the value is 0; computed, so never stale (Python `zero` property).
    pub fn zero(&self) -> bool {
        self.val == 0
    }

    /// The value as a signed integer: the two's-complement value when signed, the raw pattern
    /// when unsigned (Python __int__).
    pub fn sgnval(&self) -> i64 {
        if self.signed {
            cmpl2int(self.val, self.nbits)
        } else {
            self.val
        }
    }
}
// ---------------------------------------------------------------- add / sub
/// The add mode for + and -: Overflow (the default: wraps and sets ovflw) or Saturate (clamps
/// an overflowing result; Python Glbls.addMode / Swift States.addMode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddMode {
    Overflow,
    Saturate,
}

/// Python _addSub / Julia addsub: N the wider width (an int takes self's); exact the signed
/// sum/difference; pa, pb the N-bit patterns; raw = pa+pb (add) or pa + (~pb & m) + 1 (sub,
/// so crry = 1 means no borrow); ovflw = the exact result does not fit; crry = bit N of raw;
/// Saturate clamps an overflowing result. Sums are exact in 128 bits for every nbits <= 63.
fn addsub(sa: i64, sb: i64, n: u8, sgn: bool, sub: bool, mode: AddMode) -> TwoCmplt {
    let m = msk(n);
    let pa = sa & m;
    let pb = sb & m;
    let exact = if sub { sa as i128 - sb as i128 } else { sa as i128 + sb as i128 };
    let raw: u64 = if sub {
        (pa as u64).wrapping_add((!pb as u64) & (m as u64)).wrapping_add(1)
    } else {
        (pa as u64) + (pb as u64)
    };
    let ov = !fits(exact, n, sgn);
    let cy = ((raw >> n) & 1) == 1;
    let v = if ov && mode == AddMode::Saturate { clampv(exact, n, sgn) } else { exact };
    mkf(v, n, sgn, ov, cy)
}

pub fn add(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt { add_mode(a, b, AddMode::Overflow) }

pub fn add_mode(a: TwoCmplt, b: TwoCmplt, mode: AddMode) -> TwoCmplt {
    let n = a.nbits.max(b.nbits);
    addsub(a.sgnval(), b.sgnval(), n, a.signed || b.signed, false, mode)
}

pub fn sub(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt { sub_mode(a, b, AddMode::Overflow) }

pub fn sub_mode(a: TwoCmplt, b: TwoCmplt, mode: AddMode) -> TwoCmplt {
    let n = a.nbits.max(b.nbits);
    addsub(a.sgnval(), b.sgnval(), n, a.signed || b.signed, true, mode)
}

// An int operand is taken at self's width; a negative int counts as signed (rule 2).
pub fn add_i(a: TwoCmplt, i: i64) -> TwoCmplt { add_mode_i(a, i, AddMode::Overflow) }
pub fn sub_i(a: TwoCmplt, i: i64) -> TwoCmplt { sub_mode_i(a, i, AddMode::Overflow) }

pub fn add_mode_i(a: TwoCmplt, i: i64, mode: AddMode) -> TwoCmplt {
    addsub(a.sgnval(), i, a.nbits, a.signed || i < 0, false, mode)
}

pub fn sub_mode_i(a: TwoCmplt, i: i64, mode: AddMode) -> TwoCmplt {
    addsub(a.sgnval(), i, a.nbits, a.signed || i < 0, true, mode)
}

/// int + TwoCmplt: + commutes, so it is add_i (Python __radd__).
pub fn radd_i(i: i64, a: TwoCmplt) -> TwoCmplt { add_i(a, i) }

/// int - TwoCmplt (Python __rsub__; rev swaps the operands of the subtract).
pub fn rsub_i(i: i64, a: TwoCmplt) -> TwoCmplt {
    addsub(i, a.sgnval(), a.nbits, i < 0 || a.signed, true, AddMode::Overflow)
}

// ---------------------------------------------------------------- mul / multN
pub fn mul(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt { mulm(a, b, false) }

/// Change 6 (designer, 2026-12-04), as Swift: max(na, nb) bits, the top bits of the product,
/// (a * b) >> min(na, nb) (Python Glbls.mltTruncate).
pub fn mul_truncate(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt { mulm(a, b, true) }

fn mulm(a: TwoCmplt, b: TwoCmplt, truncate: bool) -> TwoCmplt {
    let sgn = a.signed || b.signed;
    let mut vl = a.sgnval() as i128 * b.sgnval() as i128;
    let mut n = a.nbits as u32 + b.nbits as u32;
    if truncate {
        vl >>= (a.nbits.min(b.nbits)) as u32;
        n = a.nbits.max(b.nbits) as u32;
    }
    assert!(n >= 1 && n <= MAX_BITS as u32,
        "product width {n} bits is outside 1..={MAX_BITS} (the Python reference is arbitrary-precision)");
    let n = n as u8;
    let ov = !fits(vl, n, sgn);
    mkf(vl, n, sgn, ov, false)
}

/// An int operand is taken at self's width and signedness (Python __mul__).
pub fn mul_i(a: TwoCmplt, i: i64) -> TwoCmplt {
    mul(a, TwoCmplt::new(i, a.nbits, a.signed))
}

/// Product shifted right rshift bits, rounded (add 2^(rshift-1) first) — the family default.
/// rshift 0 means no shift at all (Python `if rshift:`).
pub fn multN(a: TwoCmplt, b: TwoCmplt, rshift: u32) -> TwoCmplt { multNm(a, b, rshift, true) }

/// As multN but without the rounding (Python Glbls.roundMode == 'trunc').
pub fn multN_trunc(a: TwoCmplt, b: TwoCmplt, rshift: u32) -> TwoCmplt { multNm(a, b, rshift, false) }

fn multNm(a: TwoCmplt, b: TwoCmplt, rshift: u32, round: bool) -> TwoCmplt {
    let sgn = a.signed || b.signed;
    let n0 = a.nbits as u32 + b.nbits as u32;
    let mut vl = a.sgnval() as i128 * b.sgnval() as i128;
    let mut n = n0;
    if rshift != 0 {
        assert!(rshift < n0, "multN: rshift {rshift} must be < na+nb ({n0})");
        if round {
            vl += 1i128 << (rshift - 1);
        }
        vl >>= rshift;
        n = n0 - rshift;
    }
    assert!(n >= 1 && n <= MAX_BITS as u32,
        "multN result width {n} bits is outside 1..={MAX_BITS} (the Python reference is arbitrary-precision)");
    let n = n as u8;
    let ov = !fits(vl, n, sgn);
    mkf(vl, n, sgn, ov, false)
}

// ---------------------------------------------------------------- div / mod
/// Quotient truncated toward zero, the wider width, signed if either; divide by 0 saturates
/// (signed: the largest value if a > 0, else the most negative; unsigned: all ones) and sets
/// ovflw (Python __truediv__).
pub fn divq(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt {
    let n = a.nbits.max(b.nbits);
    let sgn = a.signed || b.signed;
    let (sa, sb) = (a.sgnval(), b.sgnval());
    if sb == 0 {
        let q = if sgn {
            if sa > 0 { (1i128 << (n - 1)) - 1 } else { -(1i128 << (n - 1)) }
        } else {
            msk_i128(n)
        };
        return mkf(q, n, sgn, true, false);
    }
    let q = (sa as i128) / (sb as i128); // Rust integer division truncates toward zero
    let ov = !fits(q, n, sgn);
    mkf(q, n, sgn, ov, false)
}

pub fn divq_i(a: TwoCmplt, i: i64) -> TwoCmplt {
    divq(a, TwoCmplt::new(i, a.nbits, a.signed))
}

/// Floor quotient (toward minus infinity; Python __floordiv__ / Swift floorDiv); by 0, the
/// same as divq.
pub fn fdivq(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt {
    let n = a.nbits.max(b.nbits);
    let sgn = a.signed || b.signed;
    let (sa, sb) = (a.sgnval(), b.sgnval());
    if sb == 0 {
        return divq(a, b);
    }
    let q = floor_div(sa as i128, sb as i128);
    let ov = !fits(q, n, sgn);
    mkf(q, n, sgn, ov, false)
}

pub fn fdivq_i(a: TwoCmplt, i: i64) -> TwoCmplt {
    fdivq(a, TwoCmplt::new(i, a.nbits, a.signed))
}

fn floor_div(a: i128, b: i128) -> i128 {
    let q = a / b;
    if a % b != 0 && (a < 0) != (b < 0) { q - 1 } else { q }
}

/// Remainder with the sign of the dividend, a - b * trunc(a / b) (Python __mod__, Swift %);
/// 0 panics (Python raises ZeroDivisionError).
pub fn remq(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt {
    let sb = b.sgnval();
    assert!(sb != 0, "TwoCmplt % 0");
    let n = a.nbits.max(b.nbits);
    let sgn = a.signed || b.signed;
    let r = a.sgnval() % sb; // Rust %: the sign of the dividend
    mk64(r, n, sgn)
}

pub fn remq_i(a: TwoCmplt, i: i64) -> TwoCmplt {
    remq(a, TwoCmplt::new(i, a.nbits, a.signed))
}

/// Remainder with the sign of the divisor, a - b * floor(a / b) (Python floorMod); 0 panics.
pub fn floormodq(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt {
    let sb = b.sgnval();
    assert!(sb != 0, "TwoCmplt floorMod 0");
    let n = a.nbits.max(b.nbits);
    let sgn = a.signed || b.signed;
    let sa = a.sgnval();
    let r = sa % sb;
    let r = if r != 0 && (sa < 0) != (sb < 0) { r + sb } else { r };
    mk64(r, n, sgn)
}

pub fn floormodq_i(a: TwoCmplt, i: i64) -> TwoCmplt {
    floormodq(a, TwoCmplt::new(i, a.nbits, a.signed))
}

// ---------------------------------------------------------------- unary
pub fn neg(a: TwoCmplt) -> TwoCmplt {
    let v = -(a.sgnval() as i128);
    let ov = !fits(v, a.nbits, true);
    mkf(v, a.nbits, true, ov, false)
}

pub fn inv(a: TwoCmplt) -> TwoCmplt { mk64(!a.val, a.nbits, a.signed) }

/// abs of the signed value; abs(-2**(nbits-1)) wraps back to itself, as in hardware.
pub fn absq(a: TwoCmplt) -> TwoCmplt {
    let v = a.sgnval().abs() as i128;
    let ov = !fits(v, a.nbits, a.signed);
    mkf(v, a.nbits, a.signed, ov, false)
}

// ---------------------------------------------------------------- shifts
/// Python __lshift__ (change 4): never widens; the EXACT value sa*2^k is masked for the result
/// and tested for fits — k >= nbits gives the pattern 0 and ovflw (0 << k stays 0, no ovflw).
pub fn shl(a: TwoCmplt, k: i64) -> TwoCmplt {
    assert!(k >= 0, "shift count must be >= 0, got {k}");
    let sa = a.sgnval();
    let n = a.nbits;
    if sa == 0 {
        return mk64(0, n, a.signed);
    }
    if k >= n as i64 {
        return mkf(0, n, a.signed, true, false);
    }
    let ex = (sa as i128) << (k as u32); // |sa| < 2^n and k < n <= 63: exact in i128
    let ov = !fits(ex, n, a.signed);
    mkf(ex, n, a.signed, ov, false)
}

/// Python __rshift__: arithmetic shift of the exact signed value; k >= 63 sign-fills.
pub fn shr(a: TwoCmplt, k: i64) -> TwoCmplt {
    assert!(k >= 0, "shift count must be >= 0, got {k}");
    let sa = a.sgnval();
    let v = if k >= 63 { if sa < 0 { -1 } else { 0 } } else { sa >> (k as u32) };
    mk64(v, a.nbits, a.signed)
}

// ---------------------------------------------------------------- bitwise
// Python _bitwise: N the wider width; signed operands sign-extended to N as patterns before
// combining; signed if either (a negative int counts as signed). With an int operand N =
// self's width, va = self's raw pattern, vb = int & mask.
fn bw(a: TwoCmplt, b: TwoCmplt, op: fn(i64, i64) -> i64) -> TwoCmplt {
    let n = a.nbits.max(b.nbits);
    let va = int2cmpl(a.sgnval(), n);
    let vb = int2cmpl(b.sgnval(), n);
    mk64(op(va, vb), n, a.signed || b.signed)
}

fn bwi(a: TwoCmplt, i: i64, op: fn(i64, i64) -> i64) -> TwoCmplt {
    mk64(op(a.val, i & msk(a.nbits)), a.nbits, a.signed || i < 0)
}

fn and_i64(x: i64, y: i64) -> i64 { x & y }
fn or_i64(x: i64, y: i64) -> i64 { x | y }
fn xor_i64(x: i64, y: i64) -> i64 { x ^ y }

pub fn and(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt { bw(a, b, and_i64) }
pub fn or(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt { bw(a, b, or_i64) }
pub fn xor(a: TwoCmplt, b: TwoCmplt) -> TwoCmplt { bw(a, b, xor_i64) }
pub fn and_i(a: TwoCmplt, i: i64) -> TwoCmplt { bwi(a, i, and_i64) }
pub fn or_i(a: TwoCmplt, i: i64) -> TwoCmplt { bwi(a, i, or_i64) }
pub fn xor_i(a: TwoCmplt, i: i64) -> TwoCmplt { bwi(a, i, xor_i64) }

// ---------------------------------------------------------------- reductions, bits
impl TwoCmplt {
    /// Reductions, as Swift's prefix &&, |, ^ (and andR(), orR(), xorR()): 1 or 0.
    pub fn andR(&self) -> i64 { if self.val == msk(self.nbits) { 1 } else { 0 } }
    pub fn orR(&self) -> i64 { if self.val != 0 { 1 } else { 0 } }
    pub fn xorR(&self) -> i64 { (self.val.count_ones() & 1) as i64 }

    /// Bit n of the pattern (Python selBit); n >= 64 gives 0.
    pub fn selBit(&self, n: u32) -> i64 {
        if n >= 64 { 0 } else { ((self.val >> n) & 1) as i64 }
    }

    /// Bits n1..n2 as an unsigned (n1-n2+1)-bit value (Python slctBts / selBits).
    pub fn slctBts(&self, n1: u8, n2: u8) -> TwoCmplt { self.slctBts_signed(n1, n2, false) }
    pub fn selBits(&self, n1: u8, n2: u8) -> TwoCmplt { self.slctBts(n1, n2) }

    pub fn slctBts_signed(&self, n1: u8, n2: u8, signed: bool) -> TwoCmplt {
        assert!(n1 >= n2, "slctBts: first arg n1 must be >= n2 ({n1} < {n2})");
        let sz = n1 as u32 - n2 as u32 + 1;
        assert!(sz <= MAX_BITS as u32, "slctBts: field width {sz} exceeds the {MAX_BITS}-bit limit");
        let v = if n2 >= 64 { 0 } else { (self.val >> n2) & msk(sz as u8) };
        mk64(v, sz as u8, signed)
    }

    /// self's bits above other's (Python joinBts); signed if either, unless given.
    pub fn joinBts(&self, other: TwoCmplt) -> TwoCmplt {
        self.joinBts_signed(other, self.signed || other.signed)
    }

    pub fn joinBts_signed(&self, other: TwoCmplt, signed: bool) -> TwoCmplt {
        let n = self.nbits as u32 + other.nbits as u32;
        assert!(n <= MAX_BITS as u32,
            "joinBts: result width {n} bits exceeds the {MAX_BITS}-bit limit");
        let vl = ((self.val as i128) << other.nbits) | other.val as i128;
        mk(vl, n as u8, signed)
    }

    /// The raw pattern as an unsigned value (Python getBts).
    pub fn getBts(&self) -> TwoCmplt { mk64(self.val, self.nbits, false) }
}

// ---------------------------------------------------------------- set / width changes
impl TwoCmplt {
    /// Sets bit n1 to val & 1, returning a new value (the Python method mutates in place;
    /// n1 >= 64 leaves the value unchanged — the bit is out of range for any nbits <= 63).
    pub fn setBit(&self, val: i64, n1: u8) -> TwoCmplt {
        if n1 >= 64 {
            return *self;
        }
        let v = (self.val & !(1i64 << n1)) | ((val & 1) << n1);
        mk64(v, self.nbits, self.signed)
    }

    /// Sets bits n1..n2 to val, returning a new value (Python setBits mutates in place).
    pub fn setBits(&self, val: i64, n1: u8, n2: u8) -> TwoCmplt {
        assert!(n1 >= n2, "setBits: first arg n1 must be >= n2 ({n1} < {n2})");
        let sz = n1 as u32 - n2 as u32 + 1;
        assert!(sz <= MAX_BITS as u32, "setBits: field width {sz} exceeds the {MAX_BITS}-bit limit");
        let m = msk_i128(sz as u8);
        let v = ((self.val as i128) & !(m << (n2 as u32))) | ((val as i128 & m) << (n2 as u32));
        mk(v, self.nbits, self.signed)
    }

    /// Sets the value, masked to nbits, keeping the signed flag (does NOT force signed for a
    /// negative; Python set mutates in place).
    pub fn set(&self, value: i64) -> TwoCmplt { mk64(value, self.nbits, self.signed) }

    /// Changes the width, keeping the value (sign-extended or wrapped), forcing signed when
    /// the value is negative (Python setNbits mutates in place).
    pub fn setNbits(&self, n: u8) -> TwoCmplt {
        let v = self.sgnval();
        mk64(v, n, self.signed || v < 0)
    }

    /// Changes the width, keeping the signed flag as-is (Python resize).
    pub fn resize(&self, n: u8) -> TwoCmplt { mk64(self.sgnval(), n, self.signed) }

    /// Masks to n bits, keeping the signed flag (Python trunc).
    pub fn trunc(&self, n: u8) -> TwoCmplt { mk64(self.val, n, self.signed) }

    pub fn sgnd(&self) -> TwoCmplt { mk64(self.val, self.nbits, true) }
    pub fn unsgnd(&self) -> TwoCmplt { mk64(self.val, self.nbits, false) }

    /// The signed value as a float (Python toDbl).
    pub fn toDbl(&self) -> f64 { self.sgnval() as f64 }

    /// Lowercase hex, padded to ceil(nbits/4) digits (Python hex).
    pub fn hex(&self) -> String { format!("{:0w$x}", self.val, w = (self.nbits as usize + 3) / 4) }

    /// The nbits-wide bit pattern, leading zeros included (Python bin / bts).
    pub fn bin(&self) -> String { format!("{:0n$b}", self.val, n = self.nbits as usize) }
    pub fn bts(&self) -> String { self.bin() }
}

// ---------------------------------------------------------------- concatSegs
/// A segment of concatSegs: a TwoCmplt (its nbits bits) or a plain int (_intSegBits bits; a
/// negative int counts as signed).
#[derive(Clone, Copy, Debug)]
pub enum Segment {
    T(TwoCmplt),
    I(i64),
}

/// Python _intSegBits: a plain-int segment's width — n >= 0: its bit length, at least 1 (0 is
/// one 0 bit); n < 0: the fewest two's-complement bits, (~n).bit_length() + 1.
fn intSegBits(n: i64) -> u8 {
    if n >= 0 {
        (64 - n.leading_zeros()).max(1) as u8
    } else {
        (64 - (!n).leading_zeros() + 1) as u8
    }
}

/// Concatenates segments, the first in the most significant bits; the result is signed if any
/// segment is (rule 2). The caller's slice is not changed.
pub fn concatSegs(segs: &[Segment]) -> TwoCmplt {
    let mut val: i128 = 0;
    let mut n: u32 = 0;
    let mut sgn = false;
    for s in segs {
        let (nn, v, sg) = match s {
            Segment::T(t) => (t.nbits as u32, t.val as i128, t.signed),
            Segment::I(i) => {
                let bits = intSegBits(*i);
                assert!(bits <= MAX_BITS,
                    "concatSegs: segment width {bits} exceeds the {MAX_BITS}-bit limit");
                (bits as u32, (*i as i128) & msk_i128(bits), *i < 0)
            }
        };
        assert!(n + nn <= MAX_BITS as u32,
            "concatSegs: result width {} bits exceeds the {MAX_BITS}-bit limit", n + nn);
        val = (val << nn) | v;
        n += nn;
        sgn = sgn || sg;
    }
    mk(val, n as u8, sgn)
}

// ---------------------------------------------------------------- carry-save adders
// Python csA3 & co: patterns at one common width (checked); sum = XOR, carry = majority
// shifted left one, masked; signedness = OR of the inputs; flags false. The carry shift is
// done in 128 bits (maj << 1 can leave the 63-bit range).
fn cs_chk(a: TwoCmplt, b: TwoCmplt, c: TwoCmplt) -> u8 {
    assert!(a.nbits == b.nbits && b.nbits == c.nbits,
        "CSA input widths differ: {}, {}, {}", a.nbits, b.nbits, c.nbits);
    a.nbits
}

/// a + b: returns (sum, carry), the carry already shifted left, so sum + carry (mod 2**n) = a+b+c.
pub fn csA3(a: TwoCmplt, b: TwoCmplt, c: TwoCmplt) -> (TwoCmplt, TwoCmplt) {
    let n = cs_chk(a, b, c);
    let m = msk(n);
    let sgn = a.signed || b.signed || c.signed;
    let sum = mk64((a.val ^ b.val ^ c.val) & m, n, sgn);
    let maj = (a.val & b.val) | (a.val & c.val) | (b.val & c.val);
    let crry = mk64((((maj as i128) << 1) & msk_i128(n)) as i64, n, sgn);
    (sum, crry)
}

/// a + b + c + 1.
pub fn csA3p1(a: TwoCmplt, b: TwoCmplt, c: TwoCmplt) -> (TwoCmplt, TwoCmplt) {
    let n = cs_chk(a, b, c);
    let m = msk(n);
    let sgn = a.signed || b.signed || c.signed;
    let sum = mk64((a.val ^ b.val ^ c.val) & m, n, sgn);
    let maj = (a.val & b.val) | (a.val & c.val) | (b.val & c.val);
    let crry = mk64(((((maj as i128) << 1) | 1) & msk_i128(n)) as i64, n, sgn);
    (sum, crry)
}

/// a + b - c - 1 (the subtracted input is inverted, -x = ~x + 1, so it costs -1; the carry's
/// LSB is the one free slot, worth +1 — with one subtracted input the reach is -1 and 0).
pub fn csA2S1m1(a: TwoCmplt, b: TwoCmplt, c: TwoCmplt) -> (TwoCmplt, TwoCmplt) {
    let n = cs_chk(a, b, c);
    let m = msk(n);
    let sgn = a.signed || b.signed || c.signed;
    let ci = !c.val & m;
    let sum = mk64((a.val ^ b.val ^ ci) & m, n, sgn);
    let maj = (a.val & b.val) | (a.val & ci) | (b.val & ci);
    let crry = mk64((((maj as i128) << 1) & msk_i128(n)) as i64, n, sgn);
    (sum, crry)
}

/// a + b - c.
pub fn csA2S1(a: TwoCmplt, b: TwoCmplt, c: TwoCmplt) -> (TwoCmplt, TwoCmplt) {
    let n = cs_chk(a, b, c);
    let m = msk(n);
    let sgn = a.signed || b.signed || c.signed;
    let ci = !c.val & m;
    let sum = mk64((a.val ^ b.val ^ ci) & m, n, sgn);
    let maj = (a.val & b.val) | (a.val & ci) | (b.val & ci);
    let crry = mk64(((((maj as i128) << 1) | 1) & msk_i128(n)) as i64, n, sgn);
    (sum, crry)
}

/// -a - b - c - 2 (all three inputs inverted; the carry is masked, as in the Julia library —
/// the Python csS3m2 returns a raw, unmasked int).
pub fn csS3m2(a: TwoCmplt, b: TwoCmplt, c: TwoCmplt) -> (TwoCmplt, TwoCmplt) {
    let n = cs_chk(a, b, c);
    let m = msk(n);
    let sgn = a.signed || b.signed || c.signed;
    let (ai, bi, ci) = (!a.val & m, !b.val & m, !c.val & m);
    let sum = mk64((ai ^ bi ^ ci) & m, n, sgn);
    let maj = (ai & bi) | (ai & ci) | (bi & ci);
    let crry = mk64(((((maj as i128) << 1) | 1) & msk_i128(n)) as i64, n, sgn);
    (sum, crry)
}

// Swift-named carry-save sums: each ends with the carry-propagate add, so the result is the
// plain sum at the inputs' width (Python csAddN & co, with the add's flags).
/// The sum of 3 or more inputs: csA3 folds them two at a time, then the carry-propagate add.
pub fn csAddN(csin: &[TwoCmplt]) -> TwoCmplt {
    assert!(csin.len() >= 3, "csAddN: needs at least 3 inputs, got {}", csin.len());
    let (mut s, mut c) = csA3(csin[0], csin[1], csin[2]);
    for &x in &csin[3..] {
        (s, c) = csA3(s, c, x);
    }
    add(s, c)
}

/// a + b - c.
pub fn csAdd2Subt1(csin: &[TwoCmplt]) -> TwoCmplt {
    assert!(csin.len() >= 3, "csAdd2Subt1: needs 3 inputs, got {}", csin.len());
    let (s, c) = csA2S1(csin[0], csin[1], csin[2]);
    add(s, c)
}

/// a + b + c - d.
pub fn csAdd3Subt1(csin: &[TwoCmplt]) -> TwoCmplt {
    assert!(csin.len() >= 4, "csAdd3Subt1: needs 4 inputs, got {}", csin.len());
    let (s, c) = csA3(csin[0], csin[1], csin[2]);
    let (s, c) = csA2S1(s, c, csin[3]);
    add(s, c)
}

// ---------------------------------------------------------------- operators
// The operator traits use the default mode (overflow, round); the explicit functions above
// take the mode. Reverse int-op-TwoCmplt operators: + and * commute (radd_i, mul_i); - is
// rsub_i.
impl std::ops::Add for TwoCmplt {
    type Output = TwoCmplt;
    fn add(self, rhs: Self) -> Self { crate::add(self, rhs) }
}
impl std::ops::Sub for TwoCmplt {
    type Output = TwoCmplt;
    fn sub(self, rhs: Self) -> Self { crate::sub(self, rhs) }
}
impl std::ops::Mul for TwoCmplt {
    type Output = TwoCmplt;
    fn mul(self, rhs: Self) -> Self { crate::mul(self, rhs) }
}
impl std::ops::Neg for TwoCmplt {
    type Output = TwoCmplt;
    fn neg(self) -> Self { crate::neg(self) }
}
impl std::ops::Not for TwoCmplt {
    type Output = TwoCmplt;
    fn not(self) -> Self { crate::inv(self) }
}
impl std::ops::Shl<u32> for TwoCmplt {
    type Output = TwoCmplt;
    fn shl(self, rhs: u32) -> Self { crate::shl(self, rhs as i64) }
}
impl std::ops::Shr<u32> for TwoCmplt {
    type Output = TwoCmplt;
    fn shr(self, rhs: u32) -> Self { crate::shr(self, rhs as i64) }
}
impl std::ops::BitAnd for TwoCmplt {
    type Output = TwoCmplt;
    fn bitand(self, rhs: Self) -> Self { crate::and(self, rhs) }
}
impl std::ops::BitOr for TwoCmplt {
    type Output = TwoCmplt;
    fn bitor(self, rhs: Self) -> Self { crate::or(self, rhs) }
}
impl std::ops::BitXor for TwoCmplt {
    type Output = TwoCmplt;
    fn bitxor(self, rhs: Self) -> Self { crate::xor(self, rhs) }
}
impl std::ops::BitAnd<i64> for TwoCmplt {
    type Output = TwoCmplt;
    fn bitand(self, rhs: i64) -> Self { crate::and_i(self, rhs) }
}
impl std::ops::BitOr<i64> for TwoCmplt {
    type Output = TwoCmplt;
    fn bitor(self, rhs: i64) -> Self { crate::or_i(self, rhs) }
}
impl std::ops::BitXor<i64> for TwoCmplt {
    type Output = TwoCmplt;
    fn bitxor(self, rhs: i64) -> Self { crate::xor_i(self, rhs) }
}
impl std::ops::Add<i64> for TwoCmplt {
    type Output = TwoCmplt;
    fn add(self, rhs: i64) -> Self { crate::add_i(self, rhs) }
}
impl std::ops::Sub<i64> for TwoCmplt {
    type Output = TwoCmplt;
    fn sub(self, rhs: i64) -> Self { crate::sub_i(self, rhs) }
}
impl std::ops::Mul<i64> for TwoCmplt {
    type Output = TwoCmplt;
    fn mul(self, rhs: i64) -> Self { crate::mul_i(self, rhs) }
}
impl std::ops::Div for TwoCmplt {
    type Output = TwoCmplt;
    fn div(self, rhs: Self) -> Self { crate::divq(self, rhs) }
}
impl std::ops::Rem for TwoCmplt {
    type Output = TwoCmplt;
    fn rem(self, rhs: Self) -> Self { crate::remq(self, rhs) }
}
impl std::ops::Add<TwoCmplt> for i64 {
    type Output = TwoCmplt;
    fn add(self, rhs: TwoCmplt) -> TwoCmplt { crate::radd_i(self, rhs) }
}
impl std::ops::Sub<TwoCmplt> for i64 {
    type Output = TwoCmplt;
    fn sub(self, rhs: TwoCmplt) -> TwoCmplt { crate::rsub_i(self, rhs) }
}
impl std::ops::Mul<TwoCmplt> for i64 {
    type Output = TwoCmplt;
    fn mul(self, rhs: TwoCmplt) -> TwoCmplt { crate::mul_i(rhs, self) }
}

// ---------------------------------------------------------------- comparisons
// Python: < <= > >= compare the signed values; == also needs equal widths (an int compares
// by value only); != is not ==. Flags are never compared. (So PartialOrd does not imply the
// == rule across different widths — as in Python and Julia; no Ord is implemented.)
impl PartialEq for TwoCmplt {
    fn eq(&self, other: &Self) -> bool { self.sgnval() == other.sgnval() && self.nbits == other.nbits }
}
impl Eq for TwoCmplt {}
impl PartialEq<i64> for TwoCmplt {
    fn eq(&self, other: &i64) -> bool { self.sgnval() == *other }
}
impl PartialOrd for TwoCmplt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.sgnval().cmp(&other.sgnval())) }
}
impl PartialOrd<i64> for TwoCmplt {
    fn partial_cmp(&self, other: &i64) -> Option<Ordering> { Some(self.sgnval().cmp(other)) }
}

// ---------------------------------------------------------------- Display, Hash, Default
impl fmt::Display for TwoCmplt {
    /// As Python __str__: hex padded to ceil(nbits/4) digits, then the nbits-wide bit pattern.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:0w$x} ({:0v$b})", self.val, self.val,
               w = (self.nbits as usize + 3) / 4, v = self.nbits as usize)
    }
}

impl std::hash::Hash for TwoCmplt {
    /// Consistent with ==: equal value and width hash alike (Python __hash__).
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.sgnval().hash(state);
        self.nbits.hash(state);
    }
}

impl Default for TwoCmplt {
    /// Python defaults: TwoCmplt() is 0, 16 bits, unsigned.
    fn default() -> Self { TwoCmplt::new(0, 16, false) }
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;

    fn s8(v: i64) -> TwoCmplt { TwoCmplt::new(v, 8, true) }

    fn chk(r: TwoCmplt, v: i64, n: u8, sgn: bool, nm: &str) {
        assert_eq!((r.sgnval(), r.nbits, r.signed), (v, n, sgn), "{nm}");
    }

    fn flg(r: TwoCmplt, v: i64, ov: bool, cy: bool, nm: &str) {
        assert_eq!((r.sgnval(), r.ovflw, r.crry), (v, ov, cy), "{nm}");
    }

    #[test]
    fn constructor() {
        let d = TwoCmplt::default();
        assert_eq!((d.val, d.nbits, d.signed), (0, 16, false), "default");
        chk(TwoCmplt::new(127, 16, false), 127, 16, false, "new(127)");
        chk(TwoCmplt::new(-5, 8, false), -5, 8, true, "negative forces signed");
        chk(TwoCmplt::new(-5, 8, true), -5, 8, true, "explicit signed");
        chk(TwoCmplt::new(250, 8, false), 250, 8, false, "250 stays unsigned");
        chk(TwoCmplt::new(250, 8, true), -6, 8, true, "250 signed");
        // Results of operations take the operation's signedness, even when the value is negative
        chk(inv(TwoCmplt::new(5, 8, false)), 250, 8, false, "~ unsigned 5 stays unsigned");
        chk(sub(TwoCmplt::new(3, 8, false), TwoCmplt::new(5, 8, false)), 254, 8, false,
            "unsigned 3 - 5 wraps, stays unsigned");
    }

    #[test]
    fn add_sub() {
        let a = TwoCmplt::new(-11, 8, true);
        let u = TwoCmplt::new(255, 8, false);
        let u200 = TwoCmplt::new(200, 8, false);
        let s1 = TwoCmplt::new(1, 8, true);
        chk(add_i(a, 3), -8, 8, true, "a + 3");
        chk(add(a, TwoCmplt::new(3, 4, true)), -8, 8, true, "a + 3@4");
        chk(add(a, TwoCmplt::new(127, 8, true)), 116, 8, true, "a + 127 (wraps)");
        chk(add(u, TwoCmplt::new(3, 8, false)), 2, 8, false, "u255 + 3 (wraps)");
        chk(sub_i(a, 3), -14, 8, true, "a - 3");
        chk(rsub_i(3, a), 14, 8, true, "3 - a");
        chk(sub(a, TwoCmplt::new(120, 8, true)), 125, 8, true, "a - 120 (wraps)");
        // Rule 2: a result is signed if either operand is; a negative int counts as signed
        chk(add(u200, s1), -55, 8, true, "u200 + s1");
        chk(add(s1, u200), -55, 8, true, "s1 + u200");
        chk(sub(u200, s1), -57, 8, true, "u200 - s1");
        chk(sub(s1, u200), 57, 8, true, "s1 - u200");
        chk(add_i(u200, 1), 201, 8, false, "u200 + 1 stays unsigned");
        chk(add_i(u200, -1), -57, 8, true, "u200 + int -1 is signed");
        chk(rsub_i(3, u200), 59, 8, false, "3 - u200 stays unsigned");
        chk(radd_i(10, u200), 210, 8, false, "10 + u200");
        // Operator traits
        assert_eq!((a + s1).sgnval(), -10, "a + s1");
        assert_eq!((a - s1).sgnval(), -12, "a - s1");
        assert_eq!((a + 3).sgnval(), -8, "a + 3 (op)");
        assert_eq!((3 + a).sgnval(), -8, "3 + a (reverse op)");
        assert_eq!((3 - a).sgnval(), 14, "3 - a (reverse op)");
    }

    #[test]
    fn flags() {
        let s127 = s8(127);
        let sm1 = TwoCmplt::new(-1, 8, false); // negative forces signed
        let u255 = TwoCmplt::new(255, 8, false);
        let u200 = TwoCmplt::new(200, 8, false);
        let a = TwoCmplt::new(-11, 8, true);
        flg(add_i(s127, 1), -128, true, false, "signed 127 + 1");
        flg(add(sm1, sm1), -2, false, true, "signed -1 + -1");
        flg(add_i(u255, 1), 0, true, true, "unsigned 255 + 1");
        assert!(add_i(u255, 1).zero(), "zero flag");
        assert!(!u255.zero(), "zero flag");
        flg(sub(TwoCmplt::new(3, 8, false), TwoCmplt::new(5, 8, false)), 254, true, false, "u3 - u5 (borrow)");
        flg(sub(TwoCmplt::new(5, 8, false), TwoCmplt::new(3, 8, false)), 2, false, true, "u5 - u3 (no borrow)");
        flg(add(u200, s8(1)), -55, true, false, "201 does not fit signed 8 bits");
        flg(shl(a, 2), -44, false, false, "-11 << 2");
        flg(shl(a, 4), 80, true, false, "-11 << 4 = -176 does not fit");
        flg(shl(u200, 1), 144, true, false, "u200 << 1 = 400 does not fit");
        flg(neg(TwoCmplt::new(-128, 8, true)), -128, true, false, "-(-128)");
        flg(mul_i(u200, 3), 600, false, false, "u200 * 3 (full width fits)");
    }

    #[test]
    fn saturate() {
        let u255 = TwoCmplt::new(255, 8, false);
        flg(add_mode(s8(127), s8(1), AddMode::Saturate), 127, true, false, "saturating 127 + 1");
        flg(sub_mode(s8(-128), s8(1), AddMode::Saturate), -128, true, true, "saturating -128 - 1");
        flg(add_mode_i(u255, 1, AddMode::Saturate), 255, true, true, "saturating u255 + 1");
        flg(sub_mode(TwoCmplt::new(3, 8, false), TwoCmplt::new(5, 8, false), AddMode::Saturate),
            0, true, false, "saturating u3 - u5");
    }

    #[test]
    fn multiply() {
        let a = TwoCmplt::new(-11, 8, true);
        let e = TwoCmplt::new(16, 6, true);
        chk(mul(a, e), -176, 14, true, "a * 16@6");
        let u200 = TwoCmplt::new(200, 8, false);
        chk(mul(u200, TwoCmplt::new(3, 8, false)), 600, 16, false, "u200 * 3");
        chk(mul_i(u200, 3), 600, 16, false, "u200 * int 3");
        chk(mul_i(u200, -1), -200, 16, true, "u200 * int -1 (signed)");
        let m1 = TwoCmplt::new(-1, 4, true);
        chk(mul(m1, m1), 1, 8, true, "-1 * -1 (4 bits)");
        // Change 6: truncating multiply keeps max(na, nb) bits, the top bits of the product
        chk(mul_truncate(TwoCmplt::new(-64, 8, true), TwoCmplt::new(64, 12, true)), -16, 12, true,
            "trunc -64 * 64");
        chk(mul_truncate(TwoCmplt::new(1024, 12, true), TwoCmplt::new(64, 8, true)), 256, 12, true,
            "trunc 1024 * 64");
        chk(mul(TwoCmplt::new(-64, 8, true), TwoCmplt::new(64, 12, true)), -4096, 20, true,
            "full -64 * 64 is 20 bits");
        chk(shr(mul(TwoCmplt::new(250, 8, true), TwoCmplt::new(100, 8, true)), 8), -3, 16, true,
            "(250 * 100) >> 8");
        // multN: rounded by default (add 2^(rshift-1) first)
        chk(multN(a, e, 6), -3, 8, true, "multN(-11, 16, 6)");
        chk(multN(TwoCmplt::new(-11, 8, true), TwoCmplt::new(3, 8, true), 2), -8, 14, true,
            "multN(-11, 3, 2) rounded");
        chk(multN_trunc(TwoCmplt::new(-11, 8, true), TwoCmplt::new(3, 8, true), 2), -9, 14, true,
            "multN(-11, 3, 2) trunc");
        assert_eq!((a * e).nbits, 14, "mul op width");
        assert_eq!((2 * u200).sgnval(), 400, "2 * u200 (reverse op)");
    }

    #[test]
    fn divide_mod() {
        let u200 = TwoCmplt::new(200, 8, false);
        chk(divq(s8(-7), s8(2)), -3, 8, true, "-7 / 2 truncates toward 0");
        chk(remq(s8(-7), s8(2)), -1, 8, true, "-7 % 2 has the sign of -7");
        chk(remq(s8(7), s8(-2)), 1, 8, true, "7 % -2");
        flg(divq(u200, TwoCmplt::new(0, 8, false)), 255, true, false, "u200 / 0 saturates to all ones");
        flg(divq(s8(-5), s8(0)), -128, true, false, "-5 / 0 saturates to the most negative");
        flg(divq(s8(5), s8(0)), 127, true, false, "5 / 0 saturates to the largest");
        flg(divq(s8(-128), s8(-1)), -128, true, false, "-128 / -1 overflows");
        chk(divq_i(u200, 3), 66, 8, false, "u200 / 3");
        // Floor division (//): toward minus infinity
        chk(fdivq(s8(-7), s8(2)), -4, 8, true, "-7 // 2 = -4");
        chk(fdivq(s8(7), s8(-2)), -4, 8, true, "7 // -2 = -4");
        chk(fdivq(TwoCmplt::new(-7, 4, true), TwoCmplt::new(2, 8, true)), -4, 8, true,
            "-7@4 // 2@8 is 8 bits");
        chk(fdivq_i(u200, 3), 66, 8, false, "u200 // 3");
        flg(fdivq(s8(-5), s8(0)), -128, true, false, "-5 // 0 saturates as /");
        flg(fdivq(s8(-128), s8(-1)), -128, true, false, "-128 // -1 overflows");
        // floorMod: the sign of the divisor
        chk(floormodq(s8(-7), s8(2)), 1, 8, true, "floorMod(-7, 2) = 1");
        chk(floormodq(s8(7), s8(-2)), -1, 8, true, "floorMod(7, -2) = -1");
        chk(floormodq_i(u200, 3), 2, 8, false, "u200 floorMod 3");
        // (a // b) * b + floorMod(a, b) == a
        for (av, bv) in [(-7, 2), (7, -2), (-7, -2), (7, 2), (-128, 3)] {
            let a = s8(av);
            let b = s8(bv);
            assert_eq!(fdivq(a, b).sgnval() * bv + floormodq(a, b).sgnval(), av, "// floorMod identity");
        }
        assert_eq!((s8(-7) / s8(2)).sgnval(), -3, "div op");
        assert_eq!((s8(-7) % s8(2)).sgnval(), -1, "rem op");
    }

    #[test]
    fn shifts() {
        let a = TwoCmplt::new(-11, 8, true);
        let u = TwoCmplt::new(255, 8, false);
        chk(shr(a, 4), -1, 8, true, "a >> 4 (arithmetic)");
        chk(shr(u, 4), 15, 8, false, "u >> 4");
        chk(shl(a, 2), -44, 8, true, "a << 2");
        chk(shl(a, 10), 0, 8, true, "a << 10 (never widens)");
        assert!(shl(a, 10).ovflw, "a << 10 sets ovflw");
        flg(shl(TwoCmplt::new(1, 8, false), 70), 0, true, false, "1 << 70 overflows");
        chk(shr(s8(-11), 70), -1, 8, true, "-11 >> 70");
        assert_eq!((a >> 4).sgnval(), -1, "shr op");
        assert_eq!((a << 2).sgnval(), -44, "shl op");
    }

    #[test]
    fn bitwise() {
        let a = TwoCmplt::new(-11, 8, true);
        let u = TwoCmplt::new(255, 8, false);
        let u200 = TwoCmplt::new(200, 8, false);
        let s1 = TwoCmplt::new(1, 8, true);
        chk(and_i(a, 0xF), 5, 8, true, "a & 0xF");
        chk(or(a, TwoCmplt::new(16, 6, true)), -11, 8, true, "a | 16@6");
        chk(xor_i(a, 0xFF), 10, 8, true, "a ^ 0xFF");
        chk(and_i(u, 0xF), 15, 8, false, "u & 0xF stays unsigned");
        chk(or(u, s1), -1, 8, true, "unsigned | signed is signed (rule 2)");
        chk(xor(u200, s1), -55, 8, true, "u200 ^ s1");
        chk(and_i(u200, -1), -56, 8, true, "u200 & int -1 is signed");
        // Width: sign- (or zero-) extend a narrower operand to the wider width
        chk(or(TwoCmplt::new(1, 4, true), TwoCmplt::new(0x100, 12, true)), 0x101, 12, true,
            "4-bit | 12-bit is 12 bits");
        chk(and(TwoCmplt::new(-1, 4, true), TwoCmplt::new(0x0F0, 12, true)), 0x0F0, 12, true,
            "signed -1 (4 bits) sign-extends to 12 bits");
        chk(and(TwoCmplt::new(15, 4, false), TwoCmplt::new(0x0F0, 12, false)), 0, 12, false,
            "unsigned 15 (4 bits) zero-extends to 12 bits");
        assert_eq!(and_i(a, 0xF).sgnval(), 5, "and_i op");
        assert_eq!((a ^ 0xFF).sgnval(), 10, "xor_i op");
    }

    #[test]
    fn compare() {
        assert_ne!(TwoCmplt::new(5, 8, false), TwoCmplt::new(5, 12, false), "== needs equal widths");
        assert_eq!(TwoCmplt::new(5, 8, false), s8(5), "5@8 == 5 signed");
        assert_eq!(TwoCmplt::new(5, 8, false), 5_i64, "an int compares by value only");
        assert_ne!(TwoCmplt::new(255, 8, false), -1_i64, "unsigned 255 is not -1");
        assert_ne!(TwoCmplt::new(255, 8, false), s8(-1), "unsigned 255 is not -1 signed");
        assert!(TwoCmplt::new(200, 8, false) < 300_i64, "u200 < 300");
        assert!(TwoCmplt::new(200, 8, false) > -1_i64, "u200 > -1");
        assert!(s8(-1) < TwoCmplt::new(200, 8, false), "s8(-1) < u200");
    }

    #[test]
    fn reductions_and_bits() {
        assert_eq!((TwoCmplt::new(0xFF, 8, false).andR(), TwoCmplt::new(0xFE, 8, false).andR(),
                    TwoCmplt::new(0, 8, false).orR(), TwoCmplt::new(0b1011, 4, false).xorR()),
                   (1, 0, 0, 1), "reductions");
        let x = TwoCmplt::new(-11, 8, true); // 11110101
        assert_eq!(x.selBit(0), 1, "selBit(0)");
        assert_eq!(x.selBits(7, 4).val, 15, "selBits(7,4)");
        chk(x.setBit(0, 0), -12, 8, true, "setBit(0, 0) of -11");
        let x2 = x.setBit(0, 0);
        chk(x2.setBits(0b11, 3, 2), -4, 8, true, "setBits(3, 3, 2) of -12");
        chk(TwoCmplt::new(0, 8, false).set(300), 44, 8, false, "set(300) wraps to 8 bits");
        chk(TwoCmplt::new(-11, 8, true).setNbits(12), -11, 12, true, "setNbits(12) sign-extends");
        chk(TwoCmplt::new(-11, 8, true).setNbits(4), 5, 4, true, "setNbits(4) keeps the low 4 bits");
        chk(s8(-11).resize(12), -11, 12, true, "resize(12)");
        chk(s8(-11).trunc(4), 5, 4, true, "trunc(4)");
        chk(TwoCmplt::new(200, 8, false).sgnd(), -56, 8, true, "sgnd");
        chk(s8(-11).unsgnd(), 245, 8, false, "unsgnd");
        chk(s8(-11).getBts(), 245, 8, false, "getBts");
    }

    #[test]
    fn strings_and_double() {
        let b = TwoCmplt::new(127, 20, true);
        assert_eq!(b.bin(), "00000000000001111111", "bts, 20 bits");
        assert_eq!(b.hex(), "0007f", "hex padded to 5 digits");
        assert_eq!(b.to_string(), "0x0007f (00000000000001111111)", "Display");
        let a = TwoCmplt::new(-11, 8, true);
        assert_eq!(a.hex(), "f5", "hex");
        assert_eq!(a.bin(), "11110101", "bin");
        assert_eq!(a.to_string(), "0xf5 (11110101)", "Display -11");
        assert_eq!(TwoCmplt::new(14, 8, true).to_string(), "0x0e (00001110)", "Display 14");
        assert_eq!(TwoCmplt::new(5, 6, true).to_string(), "0x05 (000101)", "Display 5@6");
        assert_eq!(TwoCmplt::new(0, 4, true).bin(), "0000", "4-bit zero");
        assert_eq!((TwoCmplt::new(200, 8, false).toDbl(), a.toDbl()), (200.0, -11.0), "toDbl");
    }

    /// xorshift64 — the property test needs random patterns and no dependency is allowed.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[test]
    fn csa_property() {
        // Python test(): sum + carry (mod 2**n) equals the stated sum, for random inputs of
        // several widths and both signednesses (seeded, so failures repeat).
        let mut rng = Rng(1);
        let fns: [(&str, fn(TwoCmplt, TwoCmplt, TwoCmplt) -> (TwoCmplt, TwoCmplt),
                   fn(i128, i128, i128) -> i128); 5] = [
            ("csA3", csA3, |x, y, z| x + y + z),
            ("csA3p1", csA3p1, |x, y, z| x + y + z + 1),
            ("csA2S1m1", csA2S1m1, |x, y, z| x + y - z - 1),
            ("csA2S1", csA2S1, |x, y, z| x + y - z),
            ("csS3m2", csS3m2, |x, y, z| -x - y - z - 2),
        ];
        for n in [1u8, 4, 8, 20, 24] {
            for sgn in [true, false] {
                for _ in 0..200 {
                    let t = |v: u64| TwoCmplt::new(v as i64, n, sgn);
                    let m = 1u64 << n;
                    let (x, y, z) = (t(rng.next() % m), t(rng.next() % m), t(rng.next() % m));
                    for (nm, f, reference) in fns {
                        let (s, cy) = f(x, y, z);
                        let got = (s.val as i128 + cy.val as i128) & msk_i128(n);
                        let want = reference(x.val as i128, y.val as i128, z.val as i128) & msk_i128(n);
                        assert_eq!(got, want, "{} at {} bits signed={}: {x}, {y}, {z}", nm, n, sgn);
                        assert_eq!((s.nbits, cy.nbits), (n, n), "{nm} output widths");
                    }
                }
            }
        }
    }

    #[test]
    fn cs_sums() {
        // Python test(): csAddN / csAdd2Subt1 / csAdd3Subt1
        let q = [1, 2, 3, 4].map(|v| TwoCmplt::new(v, 8, false));
        assert_eq!(csAddN(&q).sgnval(), 10, "csAddN 1+2+3+4");
        assert_eq!(csAdd2Subt1(&[q[3], q[1], q[0]]).sgnval(), 5, "csAdd2Subt1 4+2-1");
        assert_eq!(csAdd3Subt1(&q).sgnval(), 2, "csAdd3Subt1 1+2+3-4");
    }

    #[test]
    fn concat() {
        chk(concatSegs(&[Segment::T(TwoCmplt::new(3, 4, false)), Segment::I(5)]),
            0b0011101, 7, false, "concat 4-bit 3, int 5 (3 bits)");
        chk(concatSegs(&[Segment::T(TwoCmplt::new(1, 2, false)), Segment::I(-1)]),
            3, 3, true, "concat 2-bit 1, int -1 (1 bit): 011, signed");
        chk(concatSegs(&[Segment::I(-3), Segment::T(TwoCmplt::new(0, 2, false))]),
            -12, 5, true, "concat int -3 (3 bits 101), 2-bit 0: 10100");
        chk(concatSegs(&[Segment::T(TwoCmplt::new(1, 1, false)), Segment::I(0)]),
            2, 2, false, "concat 1-bit 1, int 0 (one 0 bit)");
        // Rule 2: signed if any segment is
        assert!(concatSegs(&[Segment::T(TwoCmplt::new(3, 4, false)),
                             Segment::T(TwoCmplt::new(1, 8, true))]).signed, "concat signedness");
        assert!(!concatSegs(&[Segment::T(TwoCmplt::new(3, 4, false)),
                              Segment::T(TwoCmplt::new(3, 4, false))]).signed, "concat unsigned");
    }

    #[test]
    fn join_and_select() {
        let a = TwoCmplt::new(-11, 8, true); // 11110101
        let e = TwoCmplt::new(16, 6, true);
        let j = a.joinBts(e);
        assert_eq!((j.val, j.nbits, j.signed), (0b11110101_010000, 14, true), "a.joinBts(e)");
        let j2 = a.joinBts_signed(e, false);
        assert_eq!((j2.val, j2.signed), (0b11110101010000, false), "joinBts signed=False");
        let u1 = TwoCmplt::new(0b10, 2, false);
        let u2 = TwoCmplt::new(0b011, 3, false);
        assert_eq!(u1.joinBts(u2).val, 0b10011, "u1.joinBts(u2)");
        let s = a.slctBts(4, 1);
        assert_eq!((s.val, s.nbits, s.signed), (0b1010, 4, false), "slctBts(4,1)");
        let s = a.slctBts(7, 0);
        assert_eq!((s.val, s.nbits), (a.val, 8), "slctBts(7,0)");
        let s = a.slctBts_signed(7, 4, true);
        assert_eq!((s.sgnval(), s.signed), (-1, true), "slctBts(7,4,signed)");
    }

    // Loud failures where an argument is wrong, or the result is outside the documented limits
    // (the Python reference is arbitrary-precision; this library follows the family limit).
    #[test]
    #[should_panic]
    fn remq_zero_panics() { remq(s8(1), s8(0)); }
    #[test]
    #[should_panic]
    fn floormodq_zero_panics() { floormodq(s8(1), s8(0)); }
    #[test]
    #[should_panic]
    fn csa_widths_must_match() {
        csA3(TwoCmplt::new(1, 8, true), TwoCmplt::new(1, 8, true), TwoCmplt::new(1, 12, true));
    }
    #[test]
    #[should_panic]
    fn slctbts_order_panics() { TwoCmplt::new(-11, 8, true).slctBts(1, 4); }
    #[test]
    #[should_panic]
    fn width_over_63_panics() {
        mul(TwoCmplt::new(0, 40, false), TwoCmplt::new(0, 40, false));
    }
}

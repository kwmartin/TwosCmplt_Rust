//! The netlist reader: the YAML structural format (docs/procedures/flow.md 3.3) compiled once
//! into flat arrays, the Rust peer of `Struct.__init__`/`declare`/`connect`/`cellPins` in
//! CarrySave `lib/arch_netlist.py` (and of the same-named parts of Swift's `ArchStruct.swift`
//! and Julia's `ArchStruct.jl`). Every rule, order and error message follows the Python:
//! widths inferred from output connections in instance-list order, drivers claimed per bit
//! (parallel identical buffers excepted), a register's inputs allowed to be driven later (the
//! `late` list, checked at the end), state bits existing before they are evaluated.
//!
//! What differs is only the representation: Python keeps each net as one integer read and
//! written bit by bit through (net, bit) tuples; here every reference is resolved at load time
//! to an absolute bit in a flat `u64`-limb arena (nets reach 384 bits, e.g. `RC[15:0][23:0]`),
//! and every model/sequential pin role to an index in the cell's pin-table order. One deliberate
//! hardening: a bit index outside its net's width is refused at load time instead of silently
//! reading 0 (Python's arbitrary-precision ints allow it; no netlist in the set exercises it).

use super::models::{GOp, MKind, ModelId, NO_PIN, PIdx, SKind, SeqId};
use crate::archsim::{CONST_NET, R, SUPPLY};
use crate::yamlmini::Y;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dir {
    In,
    Out,
}

/// One pin of a cell, in symbol or sub-file order. `key` is Python's pinkey form (`A`, `D[15]`,
/// `OP,ON`); comma keys are the symbol's multi-net pins, split MSB-first by `_split`.
#[derive(Clone, Debug)]
pub struct PinDef {
    pub name: String,
    pub key: String,
    pub width: u32,
    pub dir: Dir,
}

/// A resolved bit reference inside a pin connection. A net bit: `net` (interned id), `bit`
/// (its position in the net) and `abs` (its bit in the arena). A constant (an `N'bBITS`
/// literal, Python's `('1', v)`): `net == CONST_NET` and the value in `val`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RR {
    pub net: u32,
    pub bit: u32,
    pub abs: u32,
    pub val: u64,
}

const fn rr_const(v: u64) -> RR {
    RR { net: CONST_NET, bit: 0, abs: 0, val: v }
}

/// One pin of one instance: the parsed connection, per chunk (an array instance `NAME[hi:lo]`
/// is `n` chunks; a shared expression is the same refs repeated, as Python's `[refs] * n`).
#[derive(Clone, Debug)]
pub struct PinConn {
    pub chunks: Vec<Vec<RR>>,
    /// the same references as runs (one per chunk), for whole-word reads and writes
    pub runs: Vec<Runs>,
}

/// A stretch of consecutive bits: arena bit `src` onward maps to pin bit `dst` onward, `len`
/// (1..=64) long.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub src: u32,
    pub dst: u32,
    pub len: u32,
}

/// A chunk's bit references compiled to runs (as Swift's ArchStruct `Runs`): `r` reads (the
/// constant bits apart: the 1s are `ones` positions, `ones_mask` for pins up to 64 bits), `w`
/// writes (every reference, a constant one at its `abs` as the bit-by-bit code wrote it).
#[derive(Clone, Debug, Default)]
pub struct Runs {
    pub r: Vec<Run>,
    pub w: Vec<Run>,
    pub ones: Vec<u32>,
    pub ones_mask: u64,
}

fn push_bit(v: &mut Vec<Run>, src: u32, dst: u32) {
    if let Some(l) = v.last_mut() {
        if l.src + l.len == src && l.dst + l.len == dst && l.len < 64 {
            l.len += 1;
            return;
        }
    }
    v.push(Run { src, dst, len: 1 });
}

impl Runs {
    pub fn of(refs: &[RR]) -> Runs {
        let mut rs = Runs::default();
        for (j, rr) in refs.iter().enumerate() {
            let j = j as u32;
            push_bit(&mut rs.w, rr.abs, j);
            if rr.net == CONST_NET {
                if rr.val & 1 != 0 {
                    rs.ones.push(j);
                    if j < 64 {
                        rs.ones_mask |= 1u64 << j;
                    }
                }
            } else {
                push_bit(&mut rs.r, rr.abs, j);
            }
        }
        rs
    }
}

/// The compiled pin table and behaviour of one cell definition (`y['cells']` entry).
pub struct CellDef {
    pub name: String,
    pub pins: Vec<PinDef>,
    pub has_model: bool,
    pub model: Option<ModelId>,
    pub mkind: Option<MKind>,
    pub state: bool,          // the cell carries sequential state (`state: true`)
    pub has_file: bool,       // a structural body (`file:`)
    pub sub: Option<Rc<super::Struct>>, // the body, when `file:` (cached per path+use_models)
    /// The sequential rule, when `state` and the model is one of the nine SEQ keys.
    pub seq_kind: Option<SKind>,
}

impl CellDef {
    /// The index of the pin whose KEY is `key` (Python looks pins up by their pinkey form,
    /// which for a symbol bus pin drops the brackets: 'RC[15:0]' keys as 'RC').
    pub fn pin(&self, key: &str) -> Option<usize> {
        self.pins.iter().position(|p| p.key == key)
    }
}

// ---- the expression tokenizer: Python TOK = \s*(\d+'b[01]+|\d+|[A-Za-z_]\w*|[{}\[\],:]) ----

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Digits(String),
    Bin { count: u32, bits: String },
    Word(String),
    P(char),
}

fn tokenize(s: &str) -> R<Vec<Tok>> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        while b[i] == b' ' || b[i] == b'\t' {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let st = i;
        if b[i].is_ascii_digit() {
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < b.len() && b[i] == b'\'' && b[i + 1] == b'b' {
                let cnt: u32 = s[st..i].parse().map_err(|e| format!("bad expression {s:?}: {e}"))?;
                i += 2;
                let bs = i;
                while i < b.len() && (b[i] == b'0' || b[i] == b'1') {
                    i += 1;
                }
                if i == bs {
                    return Err(format!("bad expression {s:?} at {bs}"));
                }
                out.push(Tok::Bin { count: cnt, bits: s[bs..i].to_string() });
                continue;
            }
            out.push(Tok::Digits(s[st..i].to_string()));
            continue;
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Word(s[st..i].to_string()));
            continue;
        }
        if matches!(b[i], b'{' | b'}' | b'[' | b']' | b',' | b':') {
            out.push(Tok::P(b[i] as char));
            i += 1;
            continue;
        }
        return Err(format!("bad expression {s:?} at {i}"));
    }
    Ok(out)
}
// ---- .sym pin parsing and pin keys (Python parse_sym, pinkey) ------------------------------

/// The pins of an xschem `.sym`, in `sim_pinnumber` order (stable, ties keep file order, as
/// Python's sorted-by-num): (name, dir). The x/y centres Python parses are used nowhere
/// downstream and are not read here. A line that does not match `B 5 x1 y1 x2 y2 {props}` is
/// skipped; a matching line without `name=`/`dir=` is refused (Python would raise KeyError).
fn parse_sym(path: &Path) -> R<Vec<(String, String)>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut pins: Vec<(i64, usize, String, String)> = Vec::new();
    for ln in text.lines() {
        let Some(rest) = ln.strip_prefix("B 5 ") else { continue };
        let mut it = rest.split_whitespace();
        if it.next().is_none() || it.next().is_none() || it.next().is_none() || it.next().is_none() {
            continue; // fewer than four \S+ tokens before the braces
        }
        let (Some(open), Some(close)) = (rest.rfind('{'), rest.rfind('}')) else { continue };
        if close <= open {
            continue;
        }
        let mut name = String::new();
        let mut dir = String::new();
        let mut num: i64 = 0;
        for tok in rest[open + 1..close].split_whitespace() {
            if let Some((k, v)) = tok.split_once('=') {
                if !k.is_empty() && k.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
                    match k {
                        "name" => name = v.to_string(),
                        "dir" => dir = v.to_string(),
                        "sim_pinnumber" => num = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        }
        if name.is_empty() || dir.is_empty() {
            return Err(format!("{}: pin line without name=/dir=: {ln}", path.display()));
        }
        pins.push((num, pins.len(), name, dir));
    }
    pins.sort_by_key(|p| (p.0, p.1));
    Ok(pins.into_iter().map(|(_, _, n, d)| (n, d)).collect())
}

/// Python `pinkey`: 'A[19:0]' -> ("A", 20); 'D[15][23:0]' -> ("D[15]", 24); 'D[15:0][23:0]' ->
/// ("D", 384); 'CI' -> ("CI", 1); 'OP,ON' -> ("OP,ON", 2). The PINRE grammar is checked
/// structurally: a leading identifier, then bracket groups '[hi[:lo]]' optionally joined by '_'.
fn pinkey(name: &str) -> R<(String, u32)> {
    if name == SUPPLY {
        return Ok((SUPPLY.to_string(), 0));
    }
    if name.contains(',') {
        return Ok((name.to_string(), name.matches(',').count() as u32 + 1));
    }
    let bad = || Err(format!("bad pin name {name:?}"));
    let b = name.as_bytes();
    let mut j = 0;
    if j >= b.len() || !(b[j].is_ascii_alphabetic() || b[j] == b'_') {
        return bad();
    }
    j += 1;
    while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
        j += 1;
    }
    let base = &name[..j];
    let rest = &name[j..];
    let rb = rest.as_bytes();
    let mut idx: Vec<(i64, Option<i64>)> = Vec::new();
    let mut i = 0;
    while i < rb.len() {
        if rb[i] == b'_' {
            // an underscore may only join two bracket groups ('D[15]_[23:0]'): the byte
            // before it must close a group (Python's grammar allows '_?' between brackets)
            if i == 0 || rb[i - 1] != b']' {
                return bad();
            }
            i += 1;
        }
        if i >= rb.len() || rb[i] != b'[' {
            return bad();
        }
        i += 1;
        let ns = i;
        while i < rb.len() && rb[i].is_ascii_digit() {
            i += 1;
        }
        if i == ns {
            return bad();
        }
        let hi: i64 = rest[ns..i].parse().map_err(|_| format!("bad pin name {name:?}"))?;
        let mut lo: Option<i64> = None;
        if i < rb.len() && rb[i] == b':' {
            i += 1;
            let ls = i;
            while i < rb.len() && rb[i].is_ascii_digit() {
                i += 1;
            }
            if i == ls {
                return bad();
            }
            lo = Some(rest[ls..i].parse().map_err(|_| format!("bad pin name {name:?}"))?);
        }
        if i >= rb.len() || rb[i] != b']' {
            return bad();
        }
        i += 1;
        idx.push((hi, lo));
    }
    let pos = |v: i64| -> R<u32> {
        if v < 0 {
            return Err(format!("bad pin name {name:?}: negative bit"));
        }
        Ok(v as u32)
    };
    let width = match idx.len() {
        0 => return Ok((base.to_string(), 1)),
        1 => {
            let (hi, lo) = idx[0];
            pos(hi - lo.unwrap_or(hi) + 1)?
        }
        2 => {
            let ((a, b), (hi, lo)) = (idx[0], idx[1]);
            if b.is_none() {
                // D[15][23:0]: one element, its own pin name
                return Ok((format!("{base}[{a}]"), pos(hi - lo.unwrap_or(hi) + 1)?));
            }
            pos((a - b.unwrap() + 1) * (hi - lo.unwrap_or(hi) + 1))?
        }
        _ => return bad(), // more than two bracket groups: Python's unpack raises
    };
    Ok((base.to_string(), width))
}

// ---- expressions: Python Struct.bits / item / concat ----------------------------------------

/// A pending bit reference while reading: a constant bit, or (net id, bit within the net).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PR {
    C(u64),
    N(u32, u32),
}

/// What the expression parser consults: the widths and 2-D dims by name and the interned net
/// ids (Python's `self.width`, `self.dims` and the name half of its (net, bit) tuples).
struct ExprCtx<'a> {
    widths: &'a HashMap<String, u32>,
    dims: &'a HashMap<String, (u32, u32)>,
    net_id: &'a HashMap<String, u32>,
    cellname: &'a str,
}

/// bits(s): the whole expression must be consumed (Python raises on trailing tokens).
fn eval_bits(c: &ExprCtx, s: &str) -> R<Vec<PR>> {
    let t = tokenize(s)?;
    if t.is_empty() {
        return Err(format!("{}: empty expression", c.cellname));
    }
    let (r, p) = eval_item(c, &t, 0)?;
    if p != t.len() {
        return Err(format!("{}: trailing tokens in {s:?}", c.cellname));
    }
    Ok(r)
}

fn num_tok(t: &[Tok], i: usize, what: &str) -> R<i64> {
    match t.get(i) {
        Some(Tok::Digits(d)) => d.parse().map_err(|_| format!("bad {what} in expression")),
        _ => Err(format!("bad {what} in expression")),
    }
}

/// item(t, p): one expression element — `N{x}` repetition, `{a, b}` concatenation (MSB first),
/// an `N'bBITS` literal, or a net with optional `[hi:lo]` indices (and 2-D `[a:b][hi:lo]`).
fn eval_item(c: &ExprCtx, t: &[Tok], p: usize) -> R<(Vec<PR>, usize)> {
    if p >= t.len() {
        return Err("truncated expression".to_string());
    }
    if let Tok::Digits(d) = &t[p] {
        if p + 1 < t.len() && t[p + 1] == Tok::P('{') {
            let n: usize = d.parse().map_err(|_| format!("bad repetition {d}"))?;
            let (r, p2) = eval_concat(c, t, p + 1)?;
            let mut out = Vec::with_capacity(r.len() * n);
            for _ in 0..n {
                out.extend_from_slice(&r);
            }
            return Ok((out, p2));
        }
    }
    if t[p] == Tok::P('{') {
        return eval_concat(c, t, p);
    }
    if let Tok::Bin { count, bits } = &t[p] {
        // v.rjust(count, '0'), reversed: the LSB of the literal lands at position 0
        let mut out: Vec<PR> = Vec::new();
        for ch in bits.chars().rev() {
            out.push(PR::C(u64::from(ch == '1')));
        }
        let pad = count.saturating_sub(bits.chars().count() as u32) as usize;
        for _ in 0..pad {
            out.push(PR::C(0));
        }
        return Ok((out, p + 1));
    }
    let Tok::Word(name) = &t[p] else {
        return Err(format!("unexpected token in expression at {p}"));
    };
    let p = p + 1;
    let Some(&w) = c.widths.get(name.as_str()) else {
        return Err(format!("{}: net {name} not driven", c.cellname));
    };
    let Some(&id) = c.net_id.get(name.as_str()) else {
        return Err(format!("{}: net {name} has no id (internal)", c.cellname));
    };
    // index pairs '[a[:b]]', however many (Python collects them all, then uses what it needs)
    let mut idx: Vec<(i64, i64)> = Vec::new();
    let mut q = p;
    while q < t.len() && t[q] == Tok::P('[') {
        let a = num_tok(t, q + 1, "index")?;
        let mut b = a;
        q += 2;
        if q < t.len() && t[q] == Tok::P(':') {
            b = num_tok(t, q + 1, "index")?;
            q += 2;
        }
        if q >= t.len() || t[q] != Tok::P(']') {
            return Err(format!("{}: bad index on {name}", c.cellname));
        }
        q += 1;
        idx.push((a, b));
    }
    if let Some(&(n, ew)) = c.dims.get(name.as_str()) {
        // 2-D: (element range, bit range); defaults fill in as in Python's slice-or-default
        let picked: Vec<(i64, i64)> = if idx.is_empty() {
            vec![((n as i64) - 1, 0), ((ew as i64) - 1, 0)]
        } else {
            let mut l = idx.clone();
            l.push(((ew as i64) - 1, 0));
            l.truncate(2);
            l
        };
        let (a, b) = picked[0];
        let (hi, lo) = picked[1];
        if b > a || lo > hi {
            return Err(format!("{}: {name}[{hi}:{lo}][{a}:{b}] empty range", c.cellname));
        }
        let mut out = Vec::new();
        for k in b..=a {
            for j in lo..=hi {
                let bit = k * ew as i64 + j;
                if bit < 0 || bit >= w as i64 {
                    // the one deliberate hardening: Python's ints would answer 0 for a bit the
                    // net does not have; an arena index outside it must not happen silently
                    return Err(format!("{}: {name}[{hi}:{lo}] out of range (net is {w} bits)", c.cellname));
                }
                out.push(PR::N(id, bit as u32));
            }
        }
        return Ok((out, q));
    }
    let (hi, lo) = match idx.first() {
        None => ((w as i64) - 1, 0),
        Some(&(h, l)) => (h, l),
    };
    if !(0 <= lo && lo <= hi && hi < w as i64) {
        return Err(format!("{}: {name}[{hi}:{lo}] out of range", c.cellname));
    }
    let out = (lo..=hi).map(|k| PR::N(id, k as u32)).collect();
    Ok((out, q))
}

/// concat(t, p): `{x, y}` MSB first — the parts come back reversed and flattened.
fn eval_concat(c: &ExprCtx, t: &[Tok], p: usize) -> R<(Vec<PR>, usize)> {
    let mut p = p + 1; // past '{'
    let mut parts: Vec<Vec<PR>> = Vec::new();
    loop {
        let (r, p2) = eval_item(c, t, p)?;
        parts.push(r);
        p = p2;
        match t.get(p) {
            Some(Tok::P(',')) => p += 1,
            Some(Tok::P('}')) => {
                let mut out = Vec::new();
                for part in parts.iter().rev() {
                    out.extend_from_slice(part);
                }
                return Ok((out, p + 1));
            }
            _ => return Err(format!("{}: unterminated concatenation", c.cellname)),
        }
    }
}

// ---- the loader ------------------------------------------------------------------------------

/// What a net bit is currently driven by: an input (exists, never owned — Python's `None`
/// entries), a state bit of instance `ord`, or owned by instance `ord`. Absent = `None`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DrvV {
    In,
    State(usize),
    Own(usize),
}

/// One `instances:` entry before connecting: the array form of its name resolved (`NAME[hi:lo]`
/// is `n` chunks starting at `lo`), the cell, and its pins in YAML order (expressions cloned).
struct RawInst {
    name: String,
    lo: i64,
    n: usize,
    cell: Rc<CellDef>,
    pins: Vec<(String, Y)>,
}

/// Everything under construction while one netlist loads. Produced once per `Struct`; the
/// result is the immutable compiled form in `super::Struct`.
pub(crate) struct Loader {
    path: PathBuf,
    y: Y,
    name: String,
    use_models: bool,
    widths: HashMap<String, u32>,
    order: Vec<String>,
    dims: HashMap<String, (u32, u32)>,
    net_id: HashMap<String, u32>,
    n_nets: u32,
    inputs: Vec<String>,
    outputs: Vec<String>,
    cells: HashMap<String, Rc<CellDef>>,
    raw: Vec<RawInst>,
    /// (instance ordinal, pin key, non-constant refs) of a state cell's inputs allowed to be
    /// driven later in the list; checked once every instance is connected.
    late: Vec<(usize, String, Vec<PR>)>,
    /// the connected chunks per raw instance, aligned with the cell pin-table order
    conn_store: Vec<Vec<PinConn>>,
    /// parallel-buffer exception: (net, bit) -> the IN chunk that claimed it first, compared
    /// by equality as Python compares the reference lists
    bufin: HashMap<(u32, u32), Vec<PR>>,
    drv: Vec<Option<DrvV>>,
    offs: Vec<u32>,
    total_bits: u32,
    mainclk: HashSet<u32>,
    midclk: HashSet<u32>,
}

/// The first identifier of an expression (Python's FIRSTNAME `\s*\{?\s*(\w+)`).
fn first_word(s: &str) -> Option<String> {
    let mut t = s.trim_start();
    if let Some(r) = t.strip_prefix('{') {
        t = r.trim_start();
    }
    let b = t.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i].is_ascii_alphabetic() || b[i] == b'_') {
        i += 1;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        Some(t[..i].to_string())
    } else {
        None
    }
}

/// An internal 2-D net declaration `NAME[a:b][c:d]` alone on the line (Python's NET2D).
fn net2d(s: &str) -> Option<(String, i64, i64, i64, i64)> {
    let t = s.trim();
    let b = t.as_bytes();
    let mut i = 0;
    let ws = i;
    if i >= b.len() || !(b[i].is_ascii_alphabetic() || b[i] == b'_') {
        return None;
    }
    i += 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        i += 1;
    }
    let name = t[ws..i].to_string();
    let mut g = [0i64; 4];
    for k in 0..2 {
        if i >= b.len() || b[i] != b'[' {
            return None;
        }
        i += 1;
        for m in 0..2 {
            let ns = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i == ns {
                return None;
            }
            g[2 * k + m] = t[ns..i].parse().ok()?;
            if m == 0 {
                if i >= b.len() || b[i] != b':' {
                    return None;
                }
                i += 1;
            }
        }
        if i >= b.len() || b[i] != b']' {
            return None;
        }
        i += 1;
    }
    if !t[i..].trim().is_empty() {
        return None;
    }
    Some((name, g[0], g[1], g[2], g[3]))
}

/// One comma-separated part of an output expression: `NAME` or `NAME[hi[:lo]]` (Python's PART).
fn part_expr(s: &str) -> Option<(String, Option<i64>)> {
    let t = s.trim();
    let b = t.as_bytes();
    let mut i = 0;
    if i >= b.len() || !(b[i].is_ascii_alphabetic() || b[i] == b'_') {
        return None;
    }
    i += 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        i += 1;
    }
    let name = t[..i].to_string();
    if i >= b.len() {
        return Some((name, None));
    }
    if b[i] != b'[' {
        return None;
    }
    i += 1;
    let ns = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == ns {
        return None;
    }
    let hi: i64 = t[ns..i].parse().ok()?;
    if i < b.len() && b[i] == b':' {
        // the low index is validated but deliberately dropped: Python's width formula takes
        // the HIGH index alone (`int(m[2]) + 1`)
        i += 1;
        let ls = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == ls {
            return None;
        }
        let _: i64 = t[ls..i].parse().ok()?;
    }
    if i >= b.len() || b[i] != b']' || !t[i + 1..].trim().is_empty() {
        return None;
    }
    Some((name, Some(hi)))
}

/// An instance name of the array form `NAME[hi:lo]` (Python's INSTRE): the base name, the high
/// index and the low index.
fn inst_array(name: &str) -> Option<(String, i64, i64)> {
    let b = name.as_bytes();
    let ident = |i: usize| i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_');
    let digits = |i: &mut usize| {
        let s0 = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        &name[s0..*i]
    };
    let mut i = 0;
    if !ident(i) {
        return None;
    }
    i += 1;
    while ident(i) {
        i += 1;
    }
    let base = &name[..i];
    if b.get(i) != Some(&b'[') {
        return None;
    }
    i += 1;
    let hi_s = digits(&mut i);
    if hi_s.is_empty() || b.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    let lo_s = digits(&mut i);
    if lo_s.is_empty() || b.get(i) != Some(&b']') || i + 1 != b.len() {
        return None;
    }
    let hi: i64 = hi_s.parse().ok()?;
    let lo: i64 = lo_s.parse().ok()?;
    if hi < lo {
        return None; // Python would iterate range(lo, hi+1) empty or negative; refuse loudly
    }
    Some((base.to_string(), hi, lo))
}

impl Loader {
    fn cx(&self) -> ExprCtx<'_> {
        ExprCtx { widths: &self.widths, dims: &self.dims, net_id: &self.net_id, cellname: &self.name }
    }

    /// Register (or widen) a net's width, interning it on first sight — Python's two dicts
    /// growing together (`self.width[name]`, and the name half of every (net, bit) reference).
    fn reg_width(&mut self, name: &str, w: u32) {
        match self.widths.get(name) {
            Some(&cur) => {
                if w > cur {
                    self.widths.insert(name.to_string(), w);
                }
            }
            None => {
                self.net_id.insert(name.to_string(), self.n_nets);
                self.order.push(name.to_string());
                self.widths.insert(name.to_string(), w);
                self.n_nets += 1;
            }
        }
    }

    /// The expression of a YAML pin value: these are strings in every netlist of the set.
    fn expr_of(inst: &str, pin: &str, v: &Y) -> R<String> {
        v.as_str().map(str::to_string).ok_or_else(|| {
            format!("{inst}.{pin}: a pin expression must be a quoted string")
        })
    }
}

/// Load one structural cell file, sharing sub-file results through `cache` (Python's
/// class-level `Struct.cache`, keyed there by (resolved file, use_models); here one top-level
/// load owns the cache, and `use_models` is fixed per run as it is per bridge call).
pub fn load_cached(
    std28: &Path,
    cache: &mut HashMap<PathBuf, Rc<super::Struct>>,
    path: &Path,
    use_models: bool,
) -> R<Rc<super::Struct>> {
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if let Some(s) = cache.get(&key) {
        return Ok(Rc::clone(s));
    }
    let s = build_one(std28, cache, path, use_models)?;
    cache.insert(key, Rc::clone(&s));
    Ok(s)
}

/// Phases 1-4 of `Struct.__init__`: the YAML, the block name, the input/output widths and 2-D
/// dims, and the cell table (pins from the `.sym` or the sub-file, compiled model programs).
fn load_root(
    std28: &Path,
    cache: &mut HashMap<PathBuf, Rc<super::Struct>>,
    path: &Path,
    use_models: bool,
) -> R<Loader> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let y = crate::yamlmini::load(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let ymap = match &y {
        Y::Map(_) => y.clone(),
        _ => return Err(format!("{}: the root must be a mapping", path.display())),
    };
    let name = ymap
        .get("block")
        .and_then(|b| b.ms("name"))
        .ok_or_else(|| format!("{}: no block.name", path.display()))?
        .to_string();
    let mut l = Loader {
        path: path.to_path_buf(),
        y: ymap,
        name,
        use_models,
        widths: HashMap::new(),
        order: Vec::new(),
        dims: HashMap::new(),
        net_id: HashMap::new(),
        n_nets: 0,
        inputs: Vec::new(),
        outputs: Vec::new(),
        cells: HashMap::new(),
        raw: Vec::new(),
        late: Vec::new(),
        conn_store: Vec::new(),
        bufin: HashMap::new(),
        drv: Vec::new(),
        offs: Vec::new(),
        total_bits: 0,
        mainclk: HashSet::new(),
        midclk: HashSet::new(),
    };

    // ---- inputs / outputs: widths, and the [a, b] 2-D form (Python __init__ lines 330-336)
    for sec in ["inputs", "outputs"] {
        let items = l
            .y
            .get(sec)
            .and_then(|v| v.as_seq())
            .map(|s| s.to_vec())
            .unwrap_or_default();
        for io in items.iter() {
            let nm = io.ms("name").ok_or_else(|| format!("{}: {sec} entry without a name", l.name))?;
            let wd = match io.get("width") {
                Some(Y::I(v)) if *v > 0 => *v as u32,
                Some(Y::Seq(d)) if d.len() == 2 => {
                    let (Some(a), Some(b)) = (d[0].as_i(), d[1].as_i()) else {
                        return Err(format!("{}: {nm} width dims must be integers", l.name));
                    };
                    if a <= 0 || b <= 0 {
                        return Err(format!("{}: {nm} width dims must be positive", l.name));
                    }
                    l.dims.insert(nm.to_string(), (a as u32, b as u32));
                    (a * b) as u32
                }
                _ => return Err(format!("{}: {nm}: bad width", l.name)),
            };
            l.reg_width(nm, wd);
            if sec == "inputs" {
                l.inputs.push(nm.to_string());
            } else {
                l.outputs.push(nm.to_string());
            }
        }
    }

    // ---- the cell table (Python __init__ line 337 -> cellPins)
    for (cname, def) in l.y.get("cells").and_then(|v| match v { Y::Map(p) => Some(p), _ => None }).unwrap_or(&vec![]).iter() {
        let model = match def.ms("model") {
            None => None,
            Some(m) => Some(ModelId::from_name(m).ok_or_else(|| {
                format!("{}: cell {cname}: unknown model '{m}'", l.name)
            })?),
        };
        let state = def.mt("state");
        let file = def.ms("file").map(str::to_string);
        // The structural body: loaded whenever `file:` is present, even when a symbol also
        // exists — Python's cellPins prefers the symbol for the PIN TABLE, but the simulation
        // recurses into the body (`sub()`) for the Moore, sub-step and gate-level paths.
        let mut sub: Option<Rc<super::Struct>> = None;
        if let Some(f) = &file {
            let fp = l.path.parent().unwrap_or(Path::new(".")).join(f);
            sub = Some(load_cached(std28, cache, &fp, use_models)?);
        }
        let mut pins: Vec<PinDef> = Vec::new();
        if let Some(symrel) = def.ms("sym") {
            let sp = std28.join(symrel);
            if sp.exists() {
                for (nm, dr) in parse_sym(&sp)? {
                    let (key, wdt) = pinkey(&nm)?;
                    if key == SUPPLY {
                        continue;
                    }
                    pins.push(PinDef {
                        name: nm,
                        key,
                        width: wdt,
                        dir: if dr == "out" { Dir::Out } else { Dir::In },
                    });
                }
            }
        }
        if pins.is_empty() {
            // no usable symbol: the body's own inputs and outputs are the pin table
            let s = sub.as_ref().ok_or_else(|| {
                format!("{}: cell {cname}: needs an existing sym or a file", l.name)
            })?;
            for (nm, wdt) in s.in_pins() {
                pins.push(PinDef { name: nm.clone(), key: nm.clone(), width: wdt, dir: Dir::In });
            }
            for (nm, wdt) in s.out_pins() {
                pins.push(PinDef { name: nm.clone(), key: nm.clone(), width: wdt, dir: Dir::Out });
            }
        }
        let mkind = match model {
            Some(m) => Some(compile_mkind(m, cname, &pins, def)?),
            None => None,
        };
        let seq_kind = if state {
            model
                .and_then(|m| SeqId::from_name(m.name()))
                .map(|sq| compile_skind(sq, cname, &pins))
                .transpose()?
        } else {
            None
        };
        // Every pin of a modelled or sequential cell flows through a u64 (model pins, register
        // inputs, power-up reads): above 64 bits the simulation cannot represent them faithfully.
        if mkind.is_some() || seq_kind.is_some() {
            for pp in pins.iter() {
                if pp.width > 64 {
                    return Err(format!(
                        "{}: cell {cname}: pin {} is {} bits wide; a modelled or sequential cell \
                         keeps every pin within 64 bits (the family limit)",
                        l.name, pp.key, pp.width
                    ));
                }
            }
        }
        l.cells.insert(
            cname.clone(),
            Rc::new(CellDef {
                name: cname.clone(),
                pins,
                has_model: model.is_some(),
                model,
                mkind,
                state,
                has_file: file.is_some(),
                sub,
                seq_kind,
            }),
        );
    }
    Ok(l)
}

/// The whole load, in Python's order: root -> cell table -> prescan -> declare -> net table ->
/// connect -> clock analysis and the end-of-init checks -> the compiled `Struct`.
fn build_one(
    std28: &Path,
    cache: &mut HashMap<PathBuf, Rc<super::Struct>>,
    path: &Path,
    use_models: bool,
) -> R<Rc<super::Struct>> {
    let l = load_root(std28, cache, path, use_models)?;
    let l = prescan(l)?;
    let l = declare(l)?;
    let l = nets_finalize(l)?;
    let l = connect_all(l)?;
    let l = clock_and_checks(l)?;
    assemble_struct(l)
}

/// One compiled instance: chunk count and start index, its place in the shared pin-value
/// scratch (chunk i occupies `base + i*stride`), the connections per cell pin in table order,
/// the sequential / Moore / sub-cell roles, and the per-chunk first-ref net of the clock pin
/// (`None` = the cell has no clock pin at all, `CONST_NET` = driven by a constant).
impl InstPlan {
    pub(crate) fn seq_kind_ref(&self) -> &SKind {
        self.cell.seq_kind.as_ref().expect("a seq plan carries its rule")
    }
}

pub(crate) struct InstPlan {
    pub name: String,
    pub cell: Rc<CellDef>,
    pub n: usize,
    pub base: u32,
    pub stride: u32,
    pub conns: Vec<PinConn>,
    pub seq: bool,
    pub moore: bool,
    /// A non-state structural body simulated by its OWN `step` in the third evaluate loop,
    /// chaining the child's state across periods (Python's `subst[key]`).
    pub substep: bool,
    pub clk: Option<Vec<Option<u32>>>,
    /// The wiring to a structural body (`file:`), resolved at load time: how the sub-cell's
    /// inputs are fed from the parent's pin values (Python `_split`, comma pins yielding
    /// single bits MSB-first) and how its nets are taken back (Python `_join` plus the
    /// output-pin lookups of `put`). Only present when the cell has a body.
    pub submaps: Option<SubMaps>,
}

/// One sub-input's feed: straight from a parent pin, one bit extracted from a comma pin, or
/// unwired (Python leaves such an input at 0 — `iv.update` never adds it).
#[derive(Clone, Debug)]
pub enum Feed {
    Direct(u16),                                  // parent pin-table index
    Bit { pd: u16, shift: u32 },                  // comma pin: (value >> shift) & 1
    Zero,
}

/// One sub-net taken back for a parent output pin: its place in the sub's arena (and, for a
/// comma pin, the several sub-names joined MSB-first).
#[derive(Clone, Debug)]
pub enum Take {
    Direct { off: u32, w: u32 },
    Joined { parts: Vec<(u32, u32, u32)> },       // (offset, width, shift) MSB-first
}

#[derive(Clone, Debug)]
pub struct SubMaps {
    /// aligned with the sub-cell's input names
    pub feeds: Vec<Feed>,
    /// aligned with the parent's OUT pins (index = parent pin-table index, holes for others)
    pub takes: Vec<Option<Take>>,
}

// ---- phase 5: the instance prescan (array names, pin-set equality) ---------------------------

fn prescan(mut l: Loader) -> R<Loader> {
    let insts = l
        .y
        .get("instances")
        .and_then(|v| v.as_seq())
        .ok_or_else(|| format!("{}: no instances list", l.name))?
        .to_vec();
    for b in insts.iter() {
        let ym: &Vec<(String, Y)> = match b {
            Y::Map(p) => p,
            _ => return Err(format!("{}: an instance must be a mapping", l.name)),
        };
        let get = |k: &str| ym.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        let name = get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("{}: an instance without a name", l.name))?
            .to_string();
        let cellname = get("cell")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("{name}: no cell"))?;
        let cell = l.cells.get(cellname).ok_or_else(|| {
            format!("{}: {name}: unknown cell {cellname}", l.name)
        })?;
        let pins_map = match get("pins") {
            Some(Y::Map(p)) => p.clone(),
            _ => return Err(format!("{name}: no pins")),
        };
        // Python connect's first check: the two pin sets are equal
        let mut want: Vec<&str> = cell.pins.iter().map(|p| p.key.as_str()).collect();
        want.sort_unstable();
        want.dedup();
        let mut got: Vec<&str> = pins_map.iter().map(|(k, _)| k.as_str()).collect();
        got.sort_unstable();
        got.dedup();
        if want != got {
            return Err(format!(
                "{}: {name}: pins {got:?} != cell {cellname} pins {want:?}",
                l.name
            ));
        }
        let (lo, n) = match inst_array(&name) {
            Some((_, hi, low)) => (low, (hi - low + 1) as usize),
            None => (0, 1),
        };
        l.raw.push(RawInst { name, lo, n, cell: Rc::clone(cell), pins: pins_map });
    }
    Ok(l)
}

// ---- phase 6: declare — widths inferred from the output connections (Python lines 382-409) --

fn declare(mut l: Loader) -> R<Loader> {
    for ord in 0..l.raw.len() {
        let (inst_name, cell, pins_yaml) = {
            let ri = &l.raw[ord];
            (ri.name.clone(), Rc::clone(&ri.cell), ri.pins.clone())
        };
        for (pin, e_y) in pins_yaml.iter() {
            let Some(pd) = cell.pin(pin) else { continue }; // the prescan made this total
            if cell.pins[pd].dir != Dir::Out {
                continue;
            }
            let e = Loader::expr_of(&inst_name, pin, e_y)?;
            // a declared 2-D output, e.g. D[5][23:0]: its dims are already known
            if let Some(fw) = first_word(&e) {
                if l.dims.contains_key(&fw) {
                    continue;
                }
            }
            // an internal 2-D net declaration NAME[a:b][c:d], alone on the line
            if let Some((nm, a, _b, c_hi, _d_lo)) = net2d(&e) {
                if l.inputs.contains(&nm) {
                    return Err(format!("{inst_name}.{pin} drives the input {nm}"));
                }
                // Python: dims = (first hi + 1, second hi + 1) — arch_netlist.py line 390
                l.dims.insert(nm.clone(), ((a + 1) as u32, (c_hi + 1) as u32));
                l.reg_width(&nm, ((a + 1) * (c_hi + 1)) as u32);
                continue;
            }
            // nets or slices, comma separated (Python strips a '{}' shell, then splits on ',')
            let stripped = e.trim_matches(|ch| matches!(ch, '{' | '}' | ' '));
            let parts: Vec<&str> = stripped.split(',').map(str::trim).collect();
            for part in parts.iter() {
                let Some((nm, hi)) = part_expr(part) else {
                    return Err(format!(
                        "{inst_name}.{pin}: output {e:?} must be nets or slices"
                    ));
                };
                // Python takes the width from the HIGH index alone (`int(m[2]) + 1`); a bare
                // name takes the pin's width on its own and one bit inside a concatenation.
                let wd = match hi {
                    Some(h) => (h + 1) as u32,
                    None => {
                        if parts.len() == 1 {
                            cell.pins[pd].width
                        } else {
                            1
                        }
                    }
                };
                if l.inputs.contains(&nm) {
                    return Err(format!("{inst_name}.{pin} drives the input {nm}"));
                }
                l.reg_width(&nm, wd);
            }
        }
    }
    Ok(l)
}

// ---- phase 7: the net table — offsets, drivers of the input bits, the state bits -------------

fn nets_finalize(mut l: Loader) -> R<Loader> {
    let mut cur = 0u32;
    l.offs = Vec::with_capacity(l.n_nets as usize);
    for nm in l.order.iter() {
        l.offs.push(cur);
        cur += l.widths[nm];
    }
    l.total_bits = cur;
    l.drv = vec![None; cur as usize];
    for nm in l.inputs.iter() {
        let id = l.net_id[nm];
        let off = l.offs[id as usize];
        for k in 0..l.widths[nm] {
            l.drv[(off + k) as usize] = Some(DrvV::In);
        }
    }
    // The state cells' outputs exist before they are evaluated, so a feedback path (a JK whose
    // K is its own QP) is allowed; collected first, then marked, to keep the borrows apart.
    let mut marks: Vec<(usize, String)> = Vec::new(); // (raw ordinal, expression)
    for ord in 0..l.raw.len() {
        if !l.raw[ord].cell.state {
            continue;
        }
        for pd in 0..l.raw[ord].cell.pins.len() {
            let key = l.raw[ord].cell.pins[pd].key.clone();
            if l.raw[ord].cell.pins[pd].dir != Dir::Out {
                continue;
            }
            let (_, e_y) = l.raw[ord]
                .pins
                .iter()
                .find(|(k, _)| *k == key)
                .ok_or_else(|| format!("{}: {}: pin {key} lost", l.name, l.raw[ord].name))?;
            let e = Loader::expr_of(&l.raw[ord].name, &key, e_y)?;
            marks.push((ord, e));
        }
    }
    for (ord, e) in marks {
        let prs = eval_bits(&l.cx(), &e)?;
        for pr in prs {
            match pr {
                PR::N(id, bit) => {
                    let abs = (l.offs[id as usize] + bit) as usize;
                    l.drv[abs] = Some(DrvV::State(ord));
                }
                PR::C(_) => {
                    return Err(format!("{}: a state output must drive nets", l.name));
                }
            }
        }
    }
    Ok(l)
}

// ---- phase 8: connect (Python lines 448-489) -------------------------------------------------

/// Fill every `${i}` of a per-instance template (setTmplt) — done before the arithmetic join.
fn fill_template(e: &str, i: i64) -> String {
    let mut out = String::with_capacity(e.len());
    let mut rest = e;
    while let Some(pos) = rest.find("${i}") {
        out.push_str(&rest[..pos]);
        out.push_str(&i.to_string());
        rest = &rest[pos + 4..];
    }
    out.push_str(rest);
    out
}

/// Collapse `a+b` sums left to right in one pass, exactly as Python's ARITH.sub does (it does
/// NOT iterate: "3+16+5" becomes "19+5", which then fails tokenizing — refused, as in Python).
fn arith_sub(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            let ns = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i < b.len() && b[i] == b'+' {
                let mut j = i + 1;
                let ds = j;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                if j > ds {
                    if let (Ok(a), Ok(bb)) = (s[ns..i].parse::<i64>(), s[ds..j].parse::<i64>()) {
                        out.push_str(&(a + bb).to_string());
                        i = j;
                        continue;
                    }
                }
            }
            out.push_str(&s[ns..i]);
            continue;
        }
        let c = s[i..].chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}

fn connect_all(mut l: Loader) -> R<Loader> {
    for ord in 0..l.raw.len() {
        let (inst_name, cell, n, lo) = {
            let ri = &l.raw[ord];
            (ri.name.clone(), Rc::clone(&ri.cell), ri.n, ri.lo)
        };
        let pins_yaml = l.raw[ord].pins.clone();
        let npins = cell.pins.len();

        // -- parse every pin expression into chunks (an immutable-cx pass: nothing mutates yet)
        let mut chunks_by_pin: Vec<Vec<Vec<PR>>> = vec![Vec::new(); npins];
        for (pin_key, e_y) in pins_yaml.iter() {
            let pd = cell.pin(pin_key).expect("prescan checked the pin sets");
            let wd = cell.pins[pd].width as usize;
            let e = Loader::expr_of(&inst_name, pin_key, e_y)?;
            if e.contains("${i}") {
                let mut chs: Vec<Vec<PR>> = Vec::with_capacity(n);
                for i in 0..n {
                    let arith = arith_sub(&fill_template(&e, lo + i as i64));
                    let prs = eval_bits(&l.cx(), &arith)?;
                    if prs.len() != wd {
                        return Err(format!(
                            "{}: {inst_name}.{pin_key}: template gives {} bits for a {}-bit pin",
                            l.name,
                            prs.len(),
                            wd
                        ));
                    }
                    chs.push(prs);
                }
                chunks_by_pin[pd] = chs;
            } else {
                let prs = eval_bits(&l.cx(), &e)?;
                if prs.len() != wd && prs.len() != n * wd {
                    return Err(format!(
                        "{}: {inst_name}.{pin_key}: {} bits for a {}-bit pin x {}",
                        l.name,
                        prs.len(),
                        wd,
                        n
                    ));
                }
                chunks_by_pin[pd] = if prs.len() == wd {
                    vec![prs.clone(); n] // a shared expression feeds every chunk ([refs] * n)
                } else {
                    (0..n).map(|i| prs[i * wd..(i + 1) * wd].to_vec()).collect()
                };
            }
        }

        // -- input pins: driven before use, or remembered whole for the late check (state
        // cells append ONE entry per pin holding every non-constant reference, as Python does)
        let mut late_here: Vec<(String, Vec<PR>)> = Vec::new();
        for pd in 0..npins {
            if cell.pins[pd].dir != Dir::In {
                continue;
            }
            let key = cell.pins[pd].key.clone();
            let mut all_refs: Vec<PR> = Vec::new();
            for ch in chunks_by_pin[pd].iter() {
                for pr in ch.iter() {
                    if let PR::N(id, bit) = *pr {
                        let abs = (l.offs[id as usize] + bit) as usize;
                        if l.drv[abs].is_none() && !cell.state {
                            let nm = l.order[id as usize].clone();
                            return Err(format!(
                                "{}: {inst_name}.{key}: {nm}[{bit}] used before it is driven",
                                l.name
                            ));
                        }
                        all_refs.push(*pr);
                    }
                }
            }
            if cell.state && !all_refs.is_empty() {
                late_here.push((key, all_refs));
            }
        }
        for (key, prs) in late_here {
            l.late.push((ord, key, prs));
        }

        // -- output pins: claim each bit, with the parallel-buffer and own-state exceptions
        let in_sig_pd = if cell.model == Some(ModelId::Buf) {
            cell.pin("IN")
        } else {
            None
        };
        for pd in 0..npins {
            if cell.pins[pd].dir != Dir::Out {
                continue;
            }
            let key = cell.pins[pd].key.clone();
            for i in 0..n {
                let ch = &chunks_by_pin[pd][i];
                let in_chunk: Option<&Vec<PR>> =
                    in_sig_pd.and_then(|ipd| chunks_by_pin[ipd].get(i));
                for pr in ch.iter() {
                    let PR::N(id, bit) = *pr else {
                        return Err(format!("{}: {inst_name}.{key}: a constant cannot drive a net", l.name));
                    };
                    let abs = (l.offs[id as usize] + bit) as usize;
                    let par = match (in_sig_pd, in_chunk) {
                        (Some(_), Some(sig)) => l
                            .bufin
                            .get(&(id, bit))
                            .map_or(false, |first| *first == *sig),
                        _ => false,
                    };
                    let own_state = matches!(l.drv[abs], Some(DrvV::State(o)) if o == ord);
                    if own_state {
                        continue; // a state cell re-driving its own Q bit: untouched
                    }
                    if par {
                        continue; // parallel identical buffers: the first one keeps the claim
                    }
                    let is_input_net = l.order.get(id as usize).map_or(false, |nm| l.inputs.contains(nm));
                    if l.drv[abs].is_some() || is_input_net {
                        let nm = l.order[id as usize].clone();
                        return Err(format!(
                            "{}: {inst_name}.{key}: {nm}[{bit}] driven twice",
                            l.name
                        ));
                    }
                    l.drv[abs] = Some(DrvV::Own(ord));
                    if in_sig_pd.is_some() {
                        if let Some(sig) = in_chunk {
                            l.bufin.insert((id, bit), sig.clone());
                        }
                    }
                }
            }
        }

        // -- resolve the connections to arena bits and keep them in cell-pin order
        let mut conns: Vec<PinConn> = Vec::with_capacity(npins);
        for pd in 0..npins {
            let rr_chunks: Vec<Vec<RR>> = chunks_by_pin[pd]
                .iter()
                .map(|ch| {
                    ch.iter()
                        .map(|pr| match *pr {
                            PR::C(v) => rr_const(v),
                            PR::N(id, bit) => RR {
                                net: id,
                                bit,
                                abs: l.offs[id as usize] + bit,
                                val: 0,
                            },
                        })
                        .collect()
                })
                .collect();
            let runs = rr_chunks.iter().map(|c| Runs::of(c)).collect();
            conns.push(PinConn { chunks: rr_chunks, runs });
        }
        l.conn_store.push(conns);
    }
    Ok(l)
}

// ---- phase 9: clock domains (mainclk/midclk) and the end-of-init checks -----------------------

/// The net a connection's first reference resolves to (None for a constant bit).
fn first_ref_net(conns: &[PinConn], pd: usize) -> Option<u32> {
    conns
        .get(pd)?
        .chunks
        .first()?
        .first()
        .filter(|rr| rr.net != CONST_NET)
        .map(|rr| rr.net)
}

fn clock_and_checks(mut l: Loader) -> R<Loader> {
    // Python keeps net NAMES here; ids behave identically ('1' constants never join the sets).
    let mut mainclk: HashSet<u32> = HashSet::new();
    if l.inputs.iter().any(|n| n == "CLK") {
        if let Some(&id) = l.net_id.get("CLK") {
            mainclk.insert(id);
        }
    }
    let mut midclk: HashSet<u32> = HashSet::new();
    // a cell clocked by a differential pair has inputs CP, CN and no CLK: CP is its CLK, CN the complement
    if !l.inputs.iter().any(|n| n == "CLK") && l.inputs.iter().any(|n| n == "CP") {
        mainclk.extend(l.net_id.get("CP"));
        if l.inputs.iter().any(|n| n == "CN") {
            midclk.extend(l.net_id.get("CN"));
        }
    }
    for _ in 0..4 {
        for k in 0..l.raw.len() {
            let m = match l.raw[k].cell.model {
                Some(m) => m,
                None => continue,
            };
            let conns = l.conn_store[k].clone();
            let (pa, pb) = match m {
                ModelId::Buf => (l.raw[k].cell.pin("IN"), l.raw[k].cell.pin("OUT")),
                ModelId::Se2diff => (l.raw[k].cell.pin("IN"), l.raw[k].cell.pin("OUTP")),
                ModelId::Dbuf => (l.raw[k].cell.pin("DP"), l.raw[k].cell.pin("QP").or(l.raw[k].cell.pin("OP"))),
                _ => (None, None),
            };
            if let (Some(pa), Some(pb)) = (pa, pb) {
                if let Some(srcnet) = first_ref_net(&conns, pa) {
                    if mainclk.contains(&srcnet) {
                        for ch in conns[pb].chunks.iter() {
                            if let Some(rr) = ch.first() {
                                if rr.net != CONST_NET {
                                    mainclk.insert(rr.net);
                                }
                            }
                        }
                    }
                }
            }
            // the complement falls mid-period: registers there load at the rising edge of CLK
            let (ia, ib) = match m {
                ModelId::Se2diff => (l.raw[k].cell.pin("IN"), l.raw[k].cell.pin("OUTN")),
                ModelId::Dbuf => (l.raw[k].cell.pin("DP"), l.raw[k].cell.pin("QN").or(l.raw[k].cell.pin("ON"))),
                ModelId::Inv => (l.raw[k].cell.pin("IN"), l.raw[k].cell.pin("OUT")),
                _ => (None, None),
            };
            if let (Some(ia), Some(ib)) = (ia, ib) {
                if let Some(srcnet) = first_ref_net(&conns, ia) {
                    if mainclk.contains(&srcnet) {
                        for ch in conns[ib].chunks.iter() {
                            if let Some(rr) = ch.first() {
                                if rr.net != CONST_NET {
                                    midclk.insert(rr.net);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    l.mainclk = mainclk;
    l.midclk = midclk;

    // a register's remembered inputs must have been driven by the end of the list
    for (ord, pin_key, refs) in l.late.iter() {
        let iname = l.raw[*ord].name.clone();
        for pr in refs.iter() {
            if let PR::N(id, bit) = *pr {
                if l.drv[(l.offs[id as usize] + bit) as usize].is_none() {
                    let nm = l.order[id as usize].clone();
                    return Err(format!(
                        "{}: {iname}.{pin_key}: {nm}[{bit}] never driven",
                        l.name
                    ));
                }
            }
        }
    }
    // every output bit must be driven somewhere
    for o in l.outputs.iter() {
        let id = l.net_id[o];
        let w = l.widths[o] as usize;
        let mut miss: Vec<usize> = Vec::new();
        for k in 0..w {
            if l.drv[(l.offs[id as usize] + k as u32) as usize].is_none() {
                miss.push(k);
            }
        }
        if !miss.is_empty() {
            return Err(format!("{}: output {o} bits {miss:?} not driven", l.name));
        }
    }
    Ok(l)
}

// ---- phase 10: assemble the compiled Struct ---------------------------------------------------

fn assemble_struct(l: Loader) -> R<Rc<super::Struct>> {
    let mut plans: Vec<InstPlan> = Vec::with_capacity(l.raw.len());
    let mut cursor: u32 = 0;
    for ord in 0..l.raw.len() {
        let ri = &l.raw[ord];
        let stride = ri.cell.pins.len() as u32;
        let is_seq = ri.cell.state && ri.cell.seq_kind.is_some();
        // Moore state-sub-cell: a flagged structural body that is not simulated by a SEQ rule
        // (with use_models = False EVERY flagged body recurses, as the gate-level pass does).
        let is_moore = ri.cell.state
            && ri.cell.has_file
            && !(l.use_models && ri.cell.seq_kind.is_some());
        // the third evaluate loop: a non-state body without a model shortcut runs its own step
        let is_substep = !ri.cell.state
            && ri.cell.has_file
            && !(l.use_models && ri.cell.has_model);
        if ri.cell.state && !ri.cell.has_file && ri.cell.seq_kind.is_none() {
            return Err(format!(
                "{}: {}: a state cell needs a structural body or a SEQ model",
                l.name, ri.name
            ));
        }
        let clk = if is_seq {
            let seqid = ri.cell.seq_kind.as_ref().map(|s| s.id()).unwrap();
            ri.cell
                .pin(seqid.clock())
                .map(|cp| {
                    (0..ri.n)
                        .map(|i| l.conn_store[ord][cp as usize].chunks[i].first().map(|rr| rr.net))
                        .collect()
                })
        } else {
            None
        };
        let submaps = match &ri.cell.sub {
            Some(sub) => Some(compile_submaps(&ri.name, &ri.cell, sub)?),
            None => None,
        };
        plans.push(InstPlan {
            name: ri.name.clone(),
            cell: Rc::clone(&ri.cell),
            n: ri.n,
            base: cursor,
            stride,
            conns: l.conn_store[ord].clone(),
            seq: is_seq,
            moore: is_moore,
            substep: is_substep,
            clk,
            submaps,
        });
        cursor += stride * ri.n as u32;
    }
    let arena_words = ((l.total_bits as usize + 63) / 64).max(1);
    Ok(Rc::new(super::Struct {
        path: l.path,
        name: l.name,
        use_models: l.use_models,
        order: l.order,
        widths: l.widths,
        net_id: l.net_id,
        dims: l.dims,
        offs: l.offs,
        total_bits: l.total_bits,
        arena_words,
        inputs: l.inputs,
        outputs: l.outputs,
        plans,
        mainclk: l.mainclk,
        midclk: l.midclk,
        pinvals_len: cursor as usize,
        rt: Default::default(),
    }))
}

// ---- compiling the built-in models into resolved programs -------------------------------------

/// Compile one `MODELS` entry: every pin role the Python lambda touches is resolved here, so
/// evaluation never looks a name up. A role Python would reach as `p['X']` (KeyError without
/// it) is required at load time; an output the symbol does not have is simply not written.
fn compile_mkind(m: ModelId, cname: &str, pins: &[PinDef], def: &Y) -> R<MKind> {
    let idx = |k: &str| -> PIdx {
        pins.iter().position(|p| p.key == k).map_or(NO_PIN, |i| i as PIdx)
    };
    let width = |k: &str| -> Option<u32> { pins.iter().find(|p| p.key == k).map(|p| p.width) };
    let need = |k: &str| -> R<PIdx> {
        let i = idx(k);
        if i == NO_PIN {
            return Err(format!("cell {cname}: model {}: no pin {k}", m.name()));
        }
        Ok(i)
    };
    let bad = |what: &str| Err(format!("cell {cname}: model {}: {what}", m.name()));
    let n_chk = |n: u32| -> R<()> {
        if !(1..=63).contains(&n) {
            return Err(format!(
                "cell {cname}: model {}: width {n} outside the family limit 1..=63",
                m.name()
            ));
        }
        Ok(())
    };
    Ok(match m {
        ModelId::Xor3 => MKind::Gate { op: GOp::Xor3, a: need("A")?, b: need("B")?, c: need("C")?, out: need("OUT")? },
        ModelId::Maj3 => MKind::Gate { op: GOp::Maj3, a: need("A")?, b: need("B")?, c: need("C")?, out: need("OUT")? },
        ModelId::Xor2 => MKind::Gate { op: GOp::Xor2, a: need("A")?, b: need("B")?, c: NO_PIN, out: need("OUT")? },
        ModelId::Xnor2 => MKind::Gate { op: GOp::Xnor2, a: need("A")?, b: need("B")?, c: NO_PIN, out: need("OUT")? },
        ModelId::Nand2 => MKind::Gate { op: GOp::Nand2, a: need("A")?, b: need("B")?, c: NO_PIN, out: need("OUT")? },
        ModelId::Nor2 => MKind::Gate { op: GOp::Nor2, a: need("A")?, b: need("B")?, c: NO_PIN, out: need("OUT")? },
        ModelId::Buf => MKind::Buf { inp: need("IN")?, out: need("OUT")? },
        ModelId::Inv => MKind::Inv { inp: need("IN")?, out: need("OUT")? },
        ModelId::Tilo => MKind::Tilo { out: need("OUT")? },
        ModelId::Tihi => MKind::Tihi { out: need("OUT")? },
        ModelId::Mux => {
            let sel = if idx("S") != NO_PIN { idx("S") } else { need("SL")? };
            let out = if idx("OUT") != NO_PIN { idx("OUT") } else { need("O")? };
            if idx("D") != NO_PIN {
                // one data bus D[n-1:0]: wo bits per entry (Python: wo = w[out])
                let wo = width("OUT").or(width("O")).filter(|w| *w > 0)
                    .ok_or_else(|| format!("cell {cname}: model mux: output width unknown"))?;
                MKind::MuxBus { sel, d: idx("D"), wo, out }
            } else {
                // one pin per entry, keyed D[k]
                let mut din: Vec<(u32, PIdx)> = Vec::new();
                for p in pins.iter().enumerate() {
                    if let Some(k) = p.1.key.strip_prefix("D[") {
                        if let Some(num) = k.strip_suffix(']') {
                            if let Ok(v) = num.parse::<u32>() {
                                din.push((v, p.0 as PIdx));
                            }
                        }
                    }
                }
                if din.is_empty() {
                    return bad("no D bus and no D[k] entries");
                }
                din.sort_by_key(|(k, _)| *k);
                MKind::MuxEnt { sel, din: din.into_iter().map(|(_, i)| i).collect(), out }
            }
        }
        ModelId::Reg => MKind::QpD { d: need("D")?, qp: idx("QP"), qn: NO_PIN },
        ModelId::Dbuf => {
            let either = |a: &str, b: &str| if idx(a) != NO_PIN { idx(a) } else { idx(b) }; // QP, QN or OP, ON
            MKind::Dbuf { dp: need("DP")?, dn: need("DN")?, qp: either("QP", "OP"), qn: either("QN", "ON") }
        }
        ModelId::Jk | ModelId::Ter | ModelId::Tdr => MKind::ZeroOne { qp: idx("QP"), qn: idx("QN") },
        ModelId::Se2diff => MKind::Se2Diff {
            inp: need("IN")?,
            enbl: if idx("ENBL") != NO_PIN { idx("ENBL") } else { idx("E") },
            outp: need("OUTP")?,
            outn: need("OUTN")?,
        },
        ModelId::Der | ModelId::Ler | ModelId::Dx | ModelId::Dr => {
            MKind::QpD { d: need("D")?, qp: idx("QP"), qn: idx("QN") }
        }
        ModelId::Rg => MKind::QpD { d: need("D")?, qp: idx("QP"), qn: NO_PIN },
        ModelId::Rec => {
            let found: Vec<PIdx> = ["DAT_BS", "DATA"].iter().filter_map(|k| {
                let i = idx(k);
                (i != NO_PIN).then_some(i)
            }).collect();
            MKind::Rec { bs: idx("BS"), pins: found }
        }
        ModelId::DtctZero => MKind::DtctZero { d: need("D")?, zero: need("ZERO")? },
        ModelId::Regs => {
            let iw = width("IN_").ok_or_else(|| format!("cell {cname}: model regs: no pin IN_"))?;
            MKind::QpIn { inp: idx("IN_"), qp: idx("QP"), qn: idx("QN"), qn_w: iw }
        }
        ModelId::CsaA3 | ModelId::CsaA2s1 | ModelId::CsaA2s1e => {
            let n = width("A").ok_or_else(|| format!("cell {cname}: model {}: no pin A", m.name()))?;
            n_chk(n)?;
            MKind::Csa {
                a: need("A")?,
                b: need("B")?,
                c: need("C")?,
                enbl: if m == ModelId::CsaA2s1e { need("ENBL")? } else { NO_PIN },
                inv: m == ModelId::CsaA2s1,
                cin: u64::from(m == ModelId::CsaA2s1 || m == ModelId::CsaA2s1e),
                sum: need("SUM")?,
                cry: need("CRY")?,
                n,
            }
        }
        ModelId::Cla => {
            let n = width("A").ok_or_else(|| format!("cell {cname}: model cla: no pin A"))?;
            n_chk(n)?;
            MKind::Cla { a: need("A")?, b: need("B")?, ci: need("CI")?, s: idx("S"), co: idx("CO"), gt: idx("G"), pp: idx("P"), n }
        }
        ModelId::Inc => {
            let n = width("A").ok_or_else(|| format!("cell {cname}: model inc: no pin A"))?;
            n_chk(n)?;
            let ci = if idx("CI") != NO_PIN { idx("CI") } else { idx("INC") };
            MKind::Inc { a: need("A")?, ci, s: idx("S"), co: idx("CO"), pn: idx("PN"), n }
        }
        ModelId::Lut => {
            // the cell entry's `inputs` (index order) and `table` (output pin -> int), lib/arch_netlist.py _lut
            let ins = match def.get("inputs") {
                Some(Y::Seq(v)) => v.iter().map(|x| match x {
                    Y::S(s) => need(s),
                    _ => Err(format!("cell {cname}: model lut: inputs: not a list of pin names")),
                }).collect::<R<Vec<PIdx>>>()?,
                _ => return bad("no inputs list"),
            };
            let outs = match def.get("table") {
                Some(Y::Map(v)) => v.iter().map(|(k, x)| match x {
                    Y::I(t) => Ok((need(k)?, *t as u64)),
                    _ => Err(format!("cell {cname}: model lut: table: not an integer")),
                }).collect::<R<Vec<(PIdx, u64)>>>()?,
                _ => return bad("no table"),
            };
            if ins.len() > 5 {
                return bad("more than 5 inputs");
            }
            MKind::Lut { ins, outs }
        }
    })
}

/// Compile one `SEQ` entry (its `CLEAR`/`ALOAD`/`CLOCK` tables live on `SeqId`). The pins the
/// Python lambdas index are required; QP/QN follow the symbol (reg and rg emit no QN).
fn compile_skind(sq: SeqId, cname: &str, pins: &[PinDef]) -> R<SKind> {
    let idx = |k: &str| -> PIdx {
        pins.iter().position(|p| p.key == k).map_or(NO_PIN, |i| i as PIdx)
    };
    let need = |k: &str| -> R<PIdx> {
        let i = idx(k);
        if i == NO_PIN {
            return Err(format!("cell {cname}: sequential model {}: no pin {k}", sq.name()));
        }
        Ok(i)
    };
    let qp = idx("QP");
    let no_qn = matches!(sq, SeqId::Reg | SeqId::Rg);
    let qn = if no_qn { NO_PIN } else { idx("QN") };
    Ok(match sq {
        SeqId::Dx => SKind::Dx { d: need("D")?, d0: need("D0")?, init: need("INIT")?, qp, qn },
        SeqId::Dr => SKind::Dr { d: need("D")?, r: need("R")?, qp, qn },
        SeqId::Regs => {
            let qw = pins.iter().find(|p| p.key == "QP").map(|p| p.width).unwrap_or(0);
            // SET_ may be absent (KM_REGS18): the bank then loads 0, as Python's p.get('SET_', 0)
            SKind::Regs { inp: need("IN_")?, set_: idx("SET_"), init: need("INIT")?, qp, qn, qn_w: qw }
        }
        SeqId::Reg => SKind::Reg { d: need("D")?, init: need("INIT")?, qp },
        SeqId::Jk => SKind::Jk { j: need("J")?, k: need("K")?, r: need("R")?, qp, qn },
        SeqId::Der => SKind::Der { d: need("D")?, r: need("R")?, qp, qn },
        SeqId::Ter => SKind::Ter { t: need("T")?, r: need("R")?, qp, qn },
        SeqId::Tdr => SKind::Tdr { l: need("L")?, li: need("LI").or_else(|_| need("D"))?, t: need("T")?, r: need("R")?, qp, qn },
        SeqId::Rg => SKind::Rg { d: need("D")?, init: need("INIT")?, qp },
        SeqId::Ler => SKind::Ler { d: need("D")?, r: need("R")?, l: need("L")?, qp, qn },
        SeqId::Rec => SKind::Rec { bs: need("BS")?, data: idx("DATA"), dat_bs: idx("DAT_BS") },
    })
}

/// Resolve the wiring to a structural body. The sub's input names are matched against the
/// parent's pin keys exactly; a sub-name that only occurs inside a comma pin ('A,B') is fed
/// that pin's single bit (Python `_split`: MSB first). Unmatched inputs stay at 0 (as
/// `sub.run(**_split(...))` leaves them). Every parent OUT pin takes either one sub-net by
/// name or, for a comma key, several joined MSB-first (Python `_join`); the sub's lookup
/// domain is the arena of its OWN run/step result, so offsets are resolved here against the
/// sub's net table.
fn compile_submaps(inst: &str, cell: &CellDef, sub: &super::Struct) -> R<SubMaps> {
    let feeds: Vec<Feed> = sub
        .input_names()
        .iter()
        .map(|s| {
            if let Some(pd) = cell.pin(s) {
                return Feed::Direct(pd as u16);
            }
            for pd in 0..cell.pins.len() {
                let key = &cell.pins[pd].key;
                if key.contains(',') {
                    let parts: Vec<&str> = key.split(',').collect();
                    if let Some(pos) = parts.iter().position(|&x| x == *s) {
                        let np = parts.len() as u32;
                        return Feed::Bit { pd: pd as u16, shift: np - 1 - pos as u32 };
                    }
                }
            }
            Feed::Zero
        })
        .collect();
    let mut takes: Vec<Option<Take>> = vec![None; cell.pins.len()];
    for pd in 0..cell.pins.len() {
        if cell.pins[pd].dir != Dir::Out {
            continue;
        }
        let key = &cell.pins[pd].key;
        let t = if key.contains(',') {
            let parts: Vec<&str> = key.split(',').collect();
            let np = parts.len() as u32;
            let mut mem = Vec::new();
            for (i, nm) in parts.iter().enumerate() {
                let (off, w) = sub_net(sub, nm, inst, key)?;
                mem.push((off, w, np - 1 - i as u32));
            }
            Take::Joined { parts: mem }
        } else {
            let (off, w) = sub_net(sub, key, inst, key)?;
            Take::Direct { off, w }
        };
        takes[pd] = Some(t);
    }
    Ok(SubMaps { feeds, takes })
}

/// One sub-net's place in its own arena: id -> offset and width, refused with the instance and
/// pin context when the body does not have the net (Python would raise KeyError mid-simulation).
fn sub_net(sub: &super::Struct, nm: &str, inst: &str, key: &str) -> R<(u32, u32)> {
    let id = sub
        .net_id_of(nm)
        .ok_or_else(|| format!("{inst}: sub-cell has no net {nm} for pin {key}"))?;
    Ok((sub.off_of(id), sub.width_of_id(id)))
}

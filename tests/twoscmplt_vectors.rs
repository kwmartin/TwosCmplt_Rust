//! Vector runner for twoscmplt_lib — the Rust counterpart of the Julia runner
//! (julia/TwosCmpltLib/test/runtests.jl), the Python runner (CarrySave
//! tests/test_twoscmplt_vectors.py) and the Swift runner (TwosCmpltVectors).
//!
//! Reads the shared vectors (tests/twoscmplt_vectors.yaml in CarrySave; the expected outputs
//! were generated from the Python reference and are frozen there), computes every case with
//! this library and compares field by field: a TwoCmplt by v, n, s, o, c, z; a pair by both;
//! a scalar by value.
//!
//! usage:  cargo test --test twoscmplt_vectors   (plain `cargo test` runs it too)
//!   the path comes from the environment variable TWOSCMLTPLIB_VECTORS (default: the absolute
//!   path below); an optional single-op filter from TWOSCMLTPLIB_VECTOR_OP. Prints up to 20
//!   failing cases and a summary; the test fails if any case fails.
//!
//! The vectors file is block-style YAML dumped by yaml.safe_dump (CarrySave
//! tools/tc_vectors_gen.py): no flow mappings, single-quoted strings only, plus YAML anchors
//! (&idN) and aliases (*idN) for operand nodes shared between cases. The parser below covers
//! exactly that subset — no dependency is allowed in this crate.

use twoscmplt_lib::{
    absq, add, add_i, add_mode, and, and_i, csA3, csAdd2Subt1, csAdd3Subt1, csAddN, concatSegs,
    divq, divq_i, fdivq, fdivq_i, floormodq, floormodq_i, inv, mul, mul_i, mul_truncate, multN,
    multN_trunc, neg, or, or_i, remq, remq_i, rsub_i, shl, shr, sub, sub_i, sub_mode, xor, xor_i,
    AddMode, Segment, TwoCmplt,
};

const DEFAULT_VECTORS: &str = "/home/Dropbox/programming/Python/CarrySave/tests/twoscmplt_vectors.yaml";

// ---------------------------------------------------------------- minimal YAML subset
#[derive(Clone, Debug)]
enum Sc {
    B(bool),
    I(i64),
    F(f64),
    S(String),
}

#[derive(Clone, Debug)]
enum Yaml {
    Map(Vec<(String, Yaml)>),
    Seq(Vec<Yaml>),
    S(Sc),
    Null,
}

impl Yaml {
    fn get(&self, key: &str) -> Option<&Yaml> {
        match self {
            Yaml::Map(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_seq(&self) -> &[Yaml] {
        match self {
            Yaml::Seq(v) => v,
            _ => panic!("expected a sequence, got {self:?}"),
        }
    }
    fn as_i64(&self) -> i64 {
        match self {
            Yaml::S(Sc::I(i)) => *i,
            _ => panic!("expected an int, got {self:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        match self {
            Yaml::S(Sc::B(b)) => *b,
            _ => panic!("expected a bool, got {self:?}"),
        }
    }
}

fn parse_scalar(t: &str) -> Sc {
    let t = t.trim();
    if t == "true" { return Sc::B(true); }
    if t == "false" { return Sc::B(false); }
    if let Ok(i) = t.parse::<i64>() { return Sc::I(i); }
    if t.contains('.') {
        if let Ok(f) = t.parse::<f64>() { return Sc::F(f); }
    }
    if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        return Sc::S(t[1..t.len() - 1].to_string());
    }
    Sc::S(t.to_string())
}

struct Line {
    indent: usize,
    text: String,
}

fn lex(src: &str) -> Vec<Line> {
    src.lines()
        .filter_map(|l| {
            let trimmed = l.trim_start();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return None;
            }
            Some(Line { indent: l.len() - trimmed.len(), text: trimmed.to_string() })
        })
        .collect()
}

/// "key: value" or "key:" — split at the first ": ", or a trailing ":".
fn split_key(text: &str) -> (&str, &str) {
    if let Some(pos) = text.find(": ") {
        (&text[..pos], text[pos + 2..].trim())
    } else if text.ends_with(':') {
        (&text[..text.len() - 1], "")
    } else {
        panic!("not a mapping line: {text:?}");
    }
}

fn is_seq_item(text: &str) -> bool {
    text == "-" || text.starts_with("- ")
}

fn looks_like_key(rest: &str) -> bool {
    rest.contains(": ") || rest.ends_with(':')
}

use std::collections::HashMap;

/// Anchor table: name -> the node it was defined on (an alias clones from it).
type Anchors = HashMap<String, Yaml>;

fn parse_doc(src: &str) -> Yaml {
    let lines = lex(src);
    let mut pos = 0;
    let mut an: Anchors = HashMap::new();
    if lines.is_empty() {
        return Yaml::Null;
    }
    let indent = lines[0].indent;
    parse_block(&lines, &mut pos, indent, &mut an)
}

/// The value after "key: " (or "- "): an anchored value (&name — its nested block or inline
/// scalar follows), an alias (*name — a clone of the anchored node), a nested block (empty
/// rest) or a plain scalar.
fn value_of(
    lines: &[Line],
    pos: &mut usize,
    nest_indent: usize,
    rest: &str,
    an: &mut Anchors,
) -> Yaml {
    if rest.is_empty() {
        return nested(lines, pos, nest_indent, an);
    }
    if let Some(after) = rest.strip_prefix('&') {
        let mut it = after.splitn(2, ' ');
        let name = it.next().unwrap_or("").to_string();
        let inline = it.next().map(str::trim).unwrap_or("");
        let v = if inline.is_empty() {
            nested(lines, pos, nest_indent, an)
        } else {
            Yaml::S(parse_scalar(inline))
        };
        an.insert(name, v.clone());
        return v;
    }
    if let Some(name) = rest.strip_prefix('*') {
        return an
            .get(name)
            .cloned()
            .unwrap_or_else(|| panic!("unknown alias {name}"));
    }
    Yaml::S(parse_scalar(rest))
}

fn parse_block(lines: &[Line], pos: &mut usize, indent: usize, an: &mut Anchors) -> Yaml {
    if *pos < lines.len() && lines[*pos].indent == indent && is_seq_item(&lines[*pos].text) {
        parse_seq(lines, pos, indent, an)
    } else {
        parse_map(lines, pos, indent, an)
    }
}

fn parse_map(lines: &[Line], pos: &mut usize, indent: usize, an: &mut Anchors) -> Yaml {
    let mut pairs: Vec<(String, Yaml)> = Vec::new();
    map_pairs(lines, pos, indent, &mut pairs, an);
    Yaml::Map(pairs)
}

fn map_pairs(
    lines: &[Line],
    pos: &mut usize,
    indent: usize,
    pairs: &mut Vec<(String, Yaml)>,
    an: &mut Anchors,
) {
    while *pos < lines.len() {
        let l = &lines[*pos];
        if l.indent != indent || is_seq_item(&l.text) {
            break;
        }
        let text = l.text.clone();
        let (key, rest) = split_key(&text);
        *pos += 1;
        let val = value_of(lines, pos, indent, rest, an);
        pairs.push((key.to_string(), val));
    }
}

/// The value of a "key:" line with no inline value: a nested block at a deeper indent, or a
/// sequence at the same indent as the key (YAML allows that).
fn nested(lines: &[Line], pos: &mut usize, indent: usize, an: &mut Anchors) -> Yaml {
    if *pos < lines.len() {
        let l = &lines[*pos];
        if l.indent > indent {
            return parse_block(lines, pos, l.indent, an);
        }
        if l.indent == indent && is_seq_item(&l.text) {
            return parse_seq(lines, pos, indent, an);
        }
    }
    Yaml::Null
}

fn parse_seq(lines: &[Line], pos: &mut usize, indent: usize, an: &mut Anchors) -> Yaml {
    let mut items: Vec<Yaml> = Vec::new();
    while *pos < lines.len() {
        let l = &lines[*pos];
        if l.indent != indent || !is_seq_item(&l.text) {
            break;
        }
        let rest = if l.text == "-" { "" } else { l.text[2..].trim_start() };
        *pos += 1;
        let item = if looks_like_key(rest) {
            // "- key: value": a mapping whose first pair is inline; the continuation pairs
            // sit at indent + 2
            let sub = indent + 2;
            let mut pairs: Vec<(String, Yaml)> = Vec::new();
            let (key, v) = split_key(rest);
            let vval = value_of(lines, pos, sub, v, an);
            pairs.push((key.to_string(), vval));
            map_pairs(lines, pos, sub, &mut pairs, an);
            Yaml::Map(pairs)
        } else {
            value_of(lines, pos, indent, rest, an)
        };
        items.push(item);
    }
    Yaml::Seq(items)
}

// ---------------------------------------------------------------- results
#[derive(Debug)]
enum Enc {
    Tc(TwoCmplt),
    Pair(TwoCmplt, TwoCmplt),
    Sc(Sc),
}

fn tc(d: &Yaml) -> TwoCmplt {
    let v = d.get("v").expect("operand without v").as_i64();
    let n = d.get("n").expect("operand without n").as_i64();
    let s = d.get("s").expect("operand without s").as_bool();
    assert!(n >= 1 && n <= 63, "vector operand width {n} outside 1..=63");
    TwoCmplt::new(v, n as u8, s)
}

fn tc_list(c: &Yaml, op: &str) -> Vec<TwoCmplt> {
    c.get("list")
        .unwrap_or_else(|| panic!("{op} without a list"))
        .as_seq()
        .iter()
        .map(tc)
        .collect()
}

fn op_name(c: &Yaml) -> String {
    match c.get("op") {
        Some(Yaml::S(Sc::S(s))) => s.clone(),
        _ => panic!("case without op"),
    }
}

fn shift_u32(k: i64) -> u32 {
    assert!(k >= 0, "negative k {k}");
    k as u32
}

fn width_u8(k: i64) -> u8 {
    assert!((0..=63).contains(&k), "k {k} outside 0..=63");
    k as u8
}

/// Computes one case (mirrors the Julia runner's compute).
fn compute(c: &Yaml) -> Enc {
    let op = op_name(c);
    let a_opt = c.get("a").map(tc);
    let b_opt = c.get("b").map(tc);
    let c3 = c.get("c3").map(tc);
    let i = c.get("i").map(|v| v.as_i64()).unwrap_or(0);
    let k = c.get("k").map(|v| v.as_i64()).unwrap_or(0);
    let k2 = c.get("k2").map(|v| v.as_i64()).unwrap_or(0);
    // only the two-TwoCmplt operations have a b operand; the int-operand, unary and list
    // operations do not
    let needs_b = matches!(op.as_str(),
        "add" | "sub" | "mul" | "div" | "mod" | "fdiv" | "fmod" | "and" | "or" | "xor"
        | "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "iadd" | "isub" | "join" | "csa"
        | "multN" | "multNt" | "mulT" | "addS" | "subS");
    let b = if needs_b { b_opt.unwrap_or_else(|| panic!("{op} without operand b")) } else { TwoCmplt::default() };
    // the four list operations have no a operand
    let needs_a = !matches!(op.as_str(), "concat" | "csAddN" | "csAdd2Subt1" | "csAdd3Subt1");
    let a = if needs_a { a_opt.unwrap_or_else(|| panic!("{op} without operand a")) } else { TwoCmplt::default() };
    match op.as_str() {
        // two TwoCmplt operands
        "add" | "iadd" => Enc::Tc(add(a, b)),
        "sub" | "isub" => Enc::Tc(sub(a, b)),
        "mul" => Enc::Tc(mul(a, b)),
        "div" => Enc::Tc(divq(a, b)),
        "mod" => Enc::Tc(remq(a, b)),
        "fdiv" => Enc::Tc(fdivq(a, b)),
        "fmod" => Enc::Tc(floormodq(a, b)),
        "and" => Enc::Tc(and(a, b)),
        "or" => Enc::Tc(or(a, b)),
        "xor" => Enc::Tc(xor(a, b)),
        "eq" => Enc::Sc(Sc::B(a == b)),
        "ne" => Enc::Sc(Sc::B(a != b)),
        "lt" => Enc::Sc(Sc::B(a < b)),
        "le" => Enc::Sc(Sc::B(a <= b)),
        "gt" => Enc::Sc(Sc::B(a > b)),
        "ge" => Enc::Sc(Sc::B(a >= b)),
        "join" => Enc::Tc(a.joinBts(b)),
        "csa" => {
            let c3 = c3.expect("csa without c3");
            let (s, cy) = csA3(a, b, c3);
            Enc::Pair(s, cy)
        }
        "multN" => Enc::Tc(multN(a, b, shift_u32(k))),
        "multNt" => Enc::Tc(multN_trunc(a, b, shift_u32(k))),
        "mulT" => Enc::Tc(mul_truncate(a, b)),
        "addS" => Enc::Tc(add_mode(a, b, AddMode::Saturate)),
        "subS" => Enc::Tc(sub_mode(a, b, AddMode::Saturate)),
        // a TwoCmplt and an int (+ and * commute: raddI is addI, rmulI is mulI)
        "addI" | "iaddI" | "raddI" => Enc::Tc(add_i(a, i)),
        "subI" | "isubI" => Enc::Tc(sub_i(a, i)),
        "mulI" | "rmulI" => Enc::Tc(mul_i(a, i)),
        "divI" => Enc::Tc(divq_i(a, i)),
        "modI" => Enc::Tc(remq_i(a, i)),
        "fdivI" => Enc::Tc(fdivq_i(a, i)),
        "fmodI" => Enc::Tc(floormodq_i(a, i)),
        "andI" => Enc::Tc(and_i(a, i)),
        "orI" => Enc::Tc(or_i(a, i)),
        "xorI" => Enc::Tc(xor_i(a, i)),
        "eqI" => Enc::Sc(Sc::B(a == i)),
        "neI" => Enc::Sc(Sc::B(a != i)),
        "ltI" => Enc::Sc(Sc::B(a < i)),
        "leI" => Enc::Sc(Sc::B(a <= i)),
        "gtI" => Enc::Sc(Sc::B(a > i)),
        "geI" => Enc::Sc(Sc::B(a >= i)),
        "rsubI" => Enc::Tc(rsub_i(i, a)),
        // one TwoCmplt
        "neg" => Enc::Tc(neg(a)),
        "inv" => Enc::Tc(inv(a)),
        "abs" => Enc::Tc(absq(a)),
        "shl" => Enc::Tc(shl(a, k)),
        "shr" => Enc::Tc(shr(a, k)),
        "sgnd" => Enc::Tc(a.sgnd()),
        "unsgnd" => Enc::Tc(a.unsgnd()),
        "resize" | "setNbitsNM" => Enc::Tc(a.resize(width_u8(k))),
        "trunc" => Enc::Tc(a.trunc(width_u8(k))),
        "slct" => Enc::Tc(a.slctBts(width_u8(k), width_u8(k2))),
        "selBit" => Enc::Sc(Sc::I(a.selBit(shift_u32(k)))),
        "selBits" => Enc::Tc(a.selBits(width_u8(k), width_u8(k2))),
        "andR" => Enc::Sc(Sc::I(a.andR())),
        "orR" => Enc::Sc(Sc::I(a.orR())),
        "xorR" => Enc::Sc(Sc::I(a.xorR())),
        "toDbl" => Enc::Sc(Sc::F(a.toDbl())),
        "hex" => Enc::Sc(Sc::S(a.hex())),
        "bin" => Enc::Sc(Sc::S(a.bin())),
        "getBts" => Enc::Tc(a.getBts()),
        "setBit" => Enc::Tc(a.setBit(k2, width_u8(k))),
        "setBits" => Enc::Tc(a.setBits(i, width_u8(k), width_u8(k2))),
        "set" => Enc::Tc(a.set(i)),
        "setNbits" => Enc::Tc(a.setNbits(width_u8(k))),
        // lists
        "concat" => {
            let segs = c.get("segs")
                .expect("concat without segs")
                .as_seq()
                .iter()
                .map(|s| match s {
                    Yaml::Map(_) => Segment::T(tc(s)),
                    Yaml::S(Sc::I(v)) => Segment::I(*v),
                    _ => panic!("concat segment: expected an operand or an int, got {s:?}"),
                })
                .collect::<Vec<_>>();
            Enc::Tc(concatSegs(&segs))
        }
        "csAddN" => Enc::Tc(csAddN(&tc_list(c, "csAddN"))),
        "csAdd2Subt1" => Enc::Tc(csAdd2Subt1(&tc_list(c, "csAdd2Subt1"))),
        "csAdd3Subt1" => Enc::Tc(csAdd3Subt1(&tc_list(c, "csAdd3Subt1"))),
        other => panic!("unknown op {other}"),
    }
}

// ---------------------------------------------------------------- compare
fn yaml_keys(y: &Yaml) -> Vec<String> {
    match y {
        Yaml::Map(pairs) => pairs.iter().map(|(k, _)| k.clone()).collect(),
        _ => Vec::new(),
    }
}

/// Julia scalarEq: bools compare strictly; ints and floats compare numerically across kinds;
/// strings compare strictly.
fn sc_eq(g: &Sc, w: &Yaml) -> bool {
    match (g, w) {
        (Sc::B(x), Yaml::S(Sc::B(y))) => x == y,
        (Sc::I(x), Yaml::S(Sc::I(y))) => x == y,
        (Sc::I(x), Yaml::S(Sc::F(y))) => (*x as f64) == *y,
        (Sc::F(x), Yaml::S(Sc::I(y))) => *x == (*y as f64),
        (Sc::F(x), Yaml::S(Sc::F(y))) => x == y,
        (Sc::S(x), Yaml::S(Sc::S(y))) => x == y,
        _ => false,
    }
}

fn field_diff(out: &mut Vec<String>, key: &str, want: &Yaml, g: Sc) {
    let wv = want.get(key).unwrap_or_else(|| panic!("expect without {key}"));
    if !sc_eq(&g, wv) {
        out.push(key.to_string());
    }
}

/// The fields of `got` that differ from `want` (mirrors the Julia runner's fieldsDiffer:
/// a kind mismatch reports "kind"; a pair reports each differing field prefixed "j.").
fn fields_differ(got: &Enc, want: &Yaml) -> Vec<String> {
    match got {
        Enc::Pair(g0, g1) => {
            let wp = want.get("p").expect("pair result expected without p");
            let witems = wp.as_seq();
            assert_eq!(witems.len(), 2, "pair expect without exactly 2 results");
            let mut out = Vec::new();
            for (j, (g, w)) in [g0, g1].iter().zip(witems.iter()).enumerate() {
                for f in fields_differ(&Enc::Tc(**g), w) {
                    out.push(format!("{j}.{f}"));
                }
            }
            out
        }
        Enc::Tc(g) => {
            let mut wk = yaml_keys(want);
            wk.sort();
            let mut gk: Vec<String> =
                vec!["v".into(), "n".into(), "s".into(), "o".into(), "c".into(), "z".into()];
            gk.sort();
            if wk != gk {
                return vec!["kind".to_string()];
            }
            let mut out = Vec::new();
            field_diff(&mut out, "v", want, Sc::I(g.val));
            field_diff(&mut out, "n", want, Sc::I(g.nbits as i64));
            field_diff(&mut out, "s", want, Sc::B(g.signed));
            field_diff(&mut out, "o", want, Sc::B(g.ovflw));
            field_diff(&mut out, "c", want, Sc::B(g.crry));
            field_diff(&mut out, "z", want, Sc::B(g.zero()));
            out
        }
        Enc::Sc(g) => {
            let mut wk = yaml_keys(want);
            wk.sort();
            if wk != vec!["x".to_string()] {
                return vec!["kind".to_string()];
            }
            let mut out = Vec::new();
            field_diff(&mut out, "x", want, g.clone());
            out
        }
    }
}

#[test]
fn twoscmplt_vectors() {
    let path = std::env::var("TWOSCMLTPLIB_VECTORS").unwrap_or_else(|_| DEFAULT_VECTORS.to_string());
    let opfilter = std::env::var("TWOSCMLTPLIB_VECTOR_OP").ok();
    let src = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read the shared vectors {path}: {e}"));
    let doc = parse_doc(&src);
    let cases = doc.get("cases").expect("vectors without cases").as_seq();
    // the meta count checks that the parser saw every case
    if let Some(mc) = doc.get("meta").and_then(|m| m.get("cases")) {
        assert_eq!(cases.len(), mc.as_i64() as usize, "parsed case count != meta count");
    }
    let mut fails = 0usize;
    let mut total = 0usize;
    for c in cases {
        let cop = op_name(c);
        if let Some(f) = &opfilter {
            if &cop != f {
                continue;
            }
        }
        total += 1;
        let got = compute(c);
        let want = c.get("expect").expect("case without expect");
        let d = fields_differ(&got, want);
        if !d.is_empty() {
            fails += 1;
            if fails <= 20 {
                let id = match c.get("id") {
                    Some(Yaml::S(Sc::S(s))) => s.clone(),
                    _ => "?".to_string(),
                };
                println!("FAIL {id} {cop}: {d:?}");
                println!("  got  {got:?}");
                println!("  want {want:?}");
            }
        }
    }
    println!("TwosCmpltLib vectors: {total} cases, {fails} failures ({path})");
    assert_eq!(fails, 0, "{fails} vector cases failed");
}

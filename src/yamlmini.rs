//! yamlmini — a minimal reader for the YAML subset the SimLib structural netlists use.
//!
//! Ported for the Rust peer of the Swift (`ArchStruct.swift`, Yams) and Julia (`ArchStruct.jl`,
//! YAML.jl) ports of CarrySave `lib/arch_netlist.py`; zero dependencies, like the rest of this
//! crate. It covers, and was scanned against, every feature the 40 structural YAMLs under
//! `/home/martin/IC_Design/Testbenches/NgSpice/SimLib/dsp` exercise (2026-12-11):
//!
//! - block mappings and block sequences, nested to any depth, comments (`#`) anywhere;
//! - flow mappings and flow sequences (`{k: v, ...}`, `[a, b]`), **spanning several lines**;
//! - single- and double-quoted scalars (expressions such as `"RC[15:0][23:0]"` keep their
//!   `[ ] , : #` and spaces), plain scalars typed as in PyYAML's `safe_load` (the reference
//!   reader): `true/false/yes/no/on/off` families -> bool, integers -> i64, decimals -> f64,
//!   `null`/`~`/empty -> Null, everything else -> string;
//! - duplicate keys: the last value wins (as a Python dict).
//!
//! Deliberately NOT supported (none occur in the netlist set; each fails with a clear message):
//! anchors/aliases/tags (`&a`, `*a`, `!!str` — the vectors file uses anchors but is read by
//! `tests/twoscmplt_vectors.rs` with its own parser), block scalars (`|`, `>`), multi-line
//! plain or quoted scalars, documents beyond the first (extra `---` separators are skipped); tabs in
//! indentation are read as spaces. Mapping order is preserved (pin order matters in `_split`/`_join`).

/// A YAML value. Mappings keep insertion order as a Vec of pairs.
#[derive(Clone, Debug, PartialEq)]
pub enum Y {
    Map(Vec<(String, Y)>),
    Seq(Vec<Y>),
    S(String),
    I(i64),
    F(f64),
    B(bool),
    Null,
}

impl Y {
    /// The value of mapping key `k` (None for a non-mapping or a missing key).
    pub fn get(&self, k: &str) -> Option<&Y> {
        match self {
            Y::Map(p) => p.iter().find(|(n, _)| n == k).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Y::S(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_i(&self) -> Option<i64> {
        match self {
            Y::I(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_b(&self) -> Option<bool> {
        match self {
            Y::B(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_seq(&self) -> Option<&[Y]> {
        match self {
            Y::Seq(v) => Some(v),
            _ => None,
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Y::Null)
    }
    /// `get(k)` then `as_str` — the common netlist lookup (a net name, a model name, a path).
    pub fn ms(&self, k: &str) -> Option<&str> {
        self.get(k).and_then(|v| v.as_str())
    }
    /// `get(k)` then `as_i`.
    pub fn mi(&self, k: &str) -> Option<i64> {
        self.get(k).and_then(|v| v.as_i())
    }
    /// The bool at key `k` as Python reads it in a truth test: missing/Null -> false, bool ->
    /// itself, nonzero int -> true, non-empty string -> true (arch_netlist.py only ever tests
    /// `cell.get('state')` and flags like this).
    pub fn mt(&self, k: &str) -> bool {
        match self.get(k) {
            None | Some(Y::Null) => false,
            Some(Y::B(b)) => *b,
            Some(Y::I(v)) => *v != 0,
            Some(Y::F(v)) => *v != 0.0,
            Some(Y::S(s)) => !s.is_empty(),
            Some(Y::Map(_)) | Some(Y::Seq(_)) => true,
        }
    }
}

/// Read a whole YAML document (the first one; leading `---` is skipped). Errors carry a line
/// number and enough context to find the spot in a netlist.
pub fn load(text: &str) -> Result<Y, String> {
    let mut p = P { b: text.as_bytes(), i: 0, line: 1, line_start: 0 };
    p.park();
    if p.eof() {
        return Ok(Y::Map(vec![]));
    }
    let y = p.block()?;
    if !p.eof() {
        return Err(format!("line {}: trailing content after the document", p.line));
    }
    Ok(y)
}

struct P<'a> {
    b: &'a [u8],
    i: usize,
    line: usize,
    line_start: usize, // byte index of the current line's first byte
}


impl<'a> P<'a> {
    fn eof(&self) -> bool {
        self.i >= self.b.len()
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn ahead(&self, k: usize) -> Option<u8> {
        self.b.get(self.i + k).copied()
    }
    fn nl(&mut self) {
        self.i += 1;
        self.line += 1;
        self.line_start = self.i;
    }
    fn sp(&mut self) {
        while matches!(self.peek(), Some(b' ') | Some(b'\t')) {
            self.i += 1;
        }
    }
    fn col(&self) -> usize {
        self.i - self.line_start
    }
    fn err<T>(&self, m: String) -> Result<T, String> {
        Err(format!("line {}: {}", self.line, m))
    }
    fn eat_comment(&mut self) {
        while !self.eof() && self.peek() != Some(b'\n') {
            self.i += 1;
        }
    }
    fn dash_ahead(&self) -> bool {
        self.peek() == Some(b'-') && matches!(self.ahead(1), None | Some(b' ') | Some(b'\n') | Some(b'\t'))
    }
    fn dash3_ahead(&self) -> bool {
        self.ahead(1) == Some(b'-') && self.ahead(2) == Some(b'-')
            && matches!(self.ahead(3), None | Some(b' ') | Some(b'\n'))
    }

    /// Idempotent: move the cursor to the first content byte of the next significant line
    /// (blank lines, comment-only lines and `---` separators are skipped) or to EOF; `col()`
    /// is then that line's indentation. Every block parser leaves the cursor parked, so a
    /// caller may park again without skipping a line twice.
    fn park(&mut self) {
        loop {
            if self.eof() {
                return;
            }
            self.sp();
            match self.peek() {
                None => return,
                Some(b'\n') => self.nl(),
                Some(b'#') => self.eat_comment(),
                _ => {
                    if self.col() == 0 && self.dash3_ahead() {
                        self.i += 3;
                        continue;
                    }
                    return;
                }
            }
        }
    }

    /// A block node, dispatched on the parked line: a sequence when it starts with a lone dash, a
    /// flow collection on its own line (`inputs:` then `  []`, as port_bench.py writes a cell
    /// without inputs), else a mapping.
    fn block(&mut self) -> Result<Y, String> {
        if matches!(self.peek(), Some(b'[') | Some(b'{')) {
            return self.inline();
        }
        let ind = self.col();
        if self.dash_ahead() {
            self.seq(ind)
        } else {
            self.map(ind)
        }
    }

    fn seq(&mut self, ind: usize) -> Result<Y, String> {
        let mut out = Vec::new();
        loop {
            // invariant: parked at the '-' of a dash in column `ind`
            self.i += 1; // past the dash
            self.sp();
            let item = match self.peek() {
                None | Some(b'\n') => {
                    // a bare '-': the item comes from the deeper-indented lines below, if any
                    let save = (self.i, self.line);
                    self.park();
                    if !self.eof() && self.col() > ind {
                        self.block()?
                    } else {
                        self.i = save.0;
                        self.line = save.1;
                        Y::Null
                    }
                }
                _ => self.inline()?,
            };
            out.push(item);
            self.park();
            if self.eof() {
                break;
            }
            let c = self.col();
            if c == ind {
                if self.dash_ahead() {
                    continue;
                }
                break; // a key at the same column: the enclosing mapping owns this line
            }
            if c > ind {
                return self.err("unexpected indentation inside a block sequence".to_string());
            }
            break; // shallower: the enclosing context owns this line
        }
        Ok(Y::Seq(out))
    }

    fn map(&mut self, ind: usize) -> Result<Y, String> {
        let mut pairs: Vec<(String, Y)> = Vec::new();
        loop {
            // invariant: parked at a key line in column `ind` (not a dash)
            if self.dash_ahead() {
                return self.err("a `-` sequence entry where a mapping key was expected".to_string());
            }
            let key = self.key()?;
            self.sp();
            let val = match self.peek() {
                None => Y::Null,
                Some(b'\n') | Some(b'#') => self.nested_value(ind)?,
                _ => self.inline()?,
            };
            match pairs.iter_mut().find(|(n, _)| *n == key) {
                Some(slot) => slot.1 = val, // duplicate key: the last value wins, as in a Python dict
                None => pairs.push((key.clone(), val)),
            }
            self.park();
            if self.eof() {
                break;
            }
            let c = self.col();
            if c == ind {
                continue;
            }
            if c > ind {
                return self.err(format!("unexpected indentation after the value of `{key}`"));
            }
            break; // shallower: the enclosing context owns this line
        }
        Ok(Y::Map(pairs))
    }

    /// The value of a `key:` whose own line ends there: a nested block when the next significant
    /// line is deeper — or a same-column sequence — else null. The cursor is restored on null.
    fn nested_value(&mut self, ind: usize) -> Result<Y, String> {
        let save = (self.i, self.line);
        self.park();
        if !self.eof() && (self.col() > ind || (self.col() == ind && self.dash_ahead())) {
            self.block()
        } else {
            self.i = save.0;
            self.line = save.1;
            Ok(Y::Null)
        }
    }

    /// A mapping key: plain word characters or a quoted string, then `:` followed by whitespace
    /// or end of line (PyYAML: `key:value` without the space is one scalar, not a pair).
    fn key(&mut self) -> Result<String, String> {
        let k = match self.peek() {
            Some(b'"') | Some(b'\'') => self.quoted()?,
            _ => {
                let start = self.i;
                while matches!(self.peek(), Some(c) if is_keychar(c)) {
                    self.i += 1;
                }
                if self.i == start {
                    return self.err("expected a mapping key".to_string());
                }
                String::from_utf8_lossy(&self.b[start..self.i]).into_owned()
            }
        };
        self.sp();
        if self.peek() != Some(b':') {
            return self.err(format!("expected `:` after the key `{k}`"));
        }
        if !matches!(
            self.ahead(1),
            None | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r') | Some(b'#')
        ) {
            return self.err(format!("`{k}:` must be followed by a space or end of line"));
        }
        self.i += 1; // past ':'
        Ok(k)
    }

    /// True when the content ahead opens a block mapping on this very line (`name: ...`, as in
    /// `- name: X`): a speculative scan, the cursor does not move.
    fn key_like_ahead(&self) -> bool {
        let mut j = self.i;
        let q = self.b[j];
        if q == b'"' || q == b'\'' {
            j += 1;
            while j < self.b.len() && self.b[j] != q {
                j += 1;
            }
            if j >= self.b.len() {
                return false;
            }
            j += 1;
        } else {
            while j < self.b.len() && is_keychar(self.b[j]) {
                j += 1;
            }
            if j == self.i {
                return false;
            }
        }
        while j < self.b.len() && (self.b[j] == b' ' || self.b[j] == b'\t') {
            j += 1;
        }
        if j >= self.b.len() || self.b[j] != b':' {
            return false;
        }
        matches!(
            self.b.get(j + 1),
            None | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r') | Some(b'#')
        )
    }

    /// The value or sequence item starting at the parked content position: a flow collection,
    /// a quoted scalar, a mapping opened on this line, or a plain scalar to the end of it.
    fn inline(&mut self) -> Result<Y, String> {
        match self.peek() {
            Some(b'{') | Some(b'[') => self.flow(),
            Some(b'"') | Some(b'\'') => Ok(Y::S(self.quoted()?)),
            Some(b'|') | Some(b'>') => self.err("block scalars (| and >) are not supported".to_string()),
            Some(b'&') | Some(b'*') | Some(b'!') => {
                self.err("anchors, aliases and tags are not supported".to_string())
            }
            _ if self.key_like_ahead() => {
                let ind = self.col();
                self.map(ind)
            }
            _ => {
                let start = self.i;
                loop {
                    match self.peek() {
                        None | Some(b'\n') => break,
                        Some(b'#') => {
                            let prev = self.b.get(self.i.wrapping_sub(1)).copied();
                            if self.i == start || matches!(prev, Some(b' ') | Some(b'\t')) {
                                break; // a comment starts here
                            }
                            self.i += 1;
                        }
                        _ => {
                            self.i += 1;
                        }
                    }
                }
                let raw = &self.b[start..self.i];
                let t = bytes_to_s(trim_ws(raw));
                Ok(infer(&t))
            }
        }
    }
}

// ---- flow collections, quoted scalars, plain-scalar typing -------------------------------

impl<'a> P<'a> {
    /// Spaces, tabs, newlines and comments between flow tokens (a newline is a separator inside
    /// a flow collection, never an indentation).
    fn flow_ws(&mut self) {
        loop {
            match self.peek() {
                Some(b' ') | Some(b'\t') => self.i += 1,
                Some(b'\n') => self.nl(),
                Some(b'\r') => self.i += 1,
                Some(b'#') => self.eat_comment(),
                _ => return,
            }
        }
    }

    fn flow(&mut self) -> Result<Y, String> {
        match self.peek() {
            Some(b'{') => self.flow_map(),
            Some(b'[') => self.flow_seq(),
            _ => self.err("internal: a flow collection was expected".to_string()),
        }
    }

    fn flow_map(&mut self) -> Result<Y, String> {
        self.i += 1; // '{'
        let mut pairs: Vec<(String, Y)> = Vec::new();
        loop {
            self.flow_ws();
            match self.peek() {
                None => return self.err("unterminated flow mapping".to_string()),
                Some(b'}') => {
                    self.i += 1;
                    break;
                }
                _ => {}
            }
            let key = self.flow_token(&[b':', b',', b'}', b']'])?;
            if key.is_empty() {
                return self.err("empty key in a flow mapping".to_string());
            }
            self.flow_ws();
            if self.peek() != Some(b':') {
                return self.err(format!("flow-mapping member `{key}` without `:`"));
            }
            self.i += 1;
            self.flow_ws();
            let val = match self.peek() {
                None => return self.err("unterminated flow mapping".to_string()),
                Some(b',') | Some(b'}') => Y::Null,
                Some(b'{') | Some(b'[') => self.flow()?,
                // a quoted scalar is ALWAYS a string (PyYAML: "ON" is a name, ON is a bool) —
                // only a plain scalar goes through the type inference
                Some(b'"') | Some(b'\'') => Y::S(self.quoted()?),
                _ => {
                    let tok = self.flow_token(&[b',', b'}', b']', b':'])?;
                    infer(&tok)
                }
            };
            match pairs.iter_mut().find(|(n, _)| *n == key) {
                Some(slot) => slot.1 = val,
                None => pairs.push((key.clone(), val)),
            }
            self.flow_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                    self.flow_ws();
                    if self.peek() == Some(b'}') {
                        self.i += 1;
                        break; // trailing comma
                    }
                }
                Some(b'}') => {
                    self.i += 1;
                    break;
                }
                _ => {
                    return self.err(format!(
                        "`, ` or `}}` expected in a flow mapping (found {:?})",
                        self.peek().map(|c| c as char)
                    ))
                }
            }
        }
        Ok(Y::Map(pairs))
    }

    fn flow_seq(&mut self) -> Result<Y, String> {
        self.i += 1; // '['
        let mut out: Vec<Y> = Vec::new();
        loop {
            self.flow_ws();
            match self.peek() {
                None => return self.err("unterminated flow sequence".to_string()),
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                _ => {}
            }
            let item = match self.peek() {
                Some(b'{') | Some(b'[') => self.flow()?,
                Some(b'"') | Some(b'\'') => Y::S(self.quoted()?),
                _ => {
                    let tok = self.flow_token(&[b',', b']', b'}'])?;
                    infer(&tok)
                }
            };
            out.push(item);
            self.flow_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                    self.flow_ws();
                    if self.peek() == Some(b']') {
                        self.i += 1;
                        break; // trailing comma
                    }
                }
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                _ => return self.err("`, ` or `]` expected in a flow sequence".to_string()),
            }
        }
        Ok(Y::Seq(out))
    }

    /// A bare (or quoted) token inside a flow collection: stops at one of `stops`, at a newline
    /// and at a `#` comment preceded by whitespace; the result is trimmed (quotes removed).
    fn flow_token(&mut self, stops: &[u8]) -> Result<String, String> {
        if matches!(self.peek(), Some(b'"') | Some(b'\'')) {
            return Ok(self.quoted()?);
        }
        let start = self.i;
        while let Some(c) = self.peek() {
            if stops.contains(&c) || c == b'\n' || c == b'\r' {
                break;
            }
            if c == b'#' {
                let prev = self.b.get(self.i.wrapping_sub(1)).copied();
                if self.i == start || matches!(prev, Some(b' ') | Some(b'\t')) {
                    break;
                }
            }
            self.i += 1;
        }
        Ok(bytes_to_s(trim_ws(&self.b[start..self.i])))
    }

    /// A single- or double-quoted scalar on one line (`''` and the common `\"` `\\` `\n` `\t`
    /// escapes); multi-line quoted scalars are refused with a clear message.
    fn quoted(&mut self) -> Result<String, String> {
        let q = self.peek().unwrap_or(b'"');
        let l0 = self.line;
        self.i += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = match self.peek() {
                None => return self.err(format!("unterminated quoted string started on line {l0}")),
                Some(c) => c,
            };
            if c == b'\n' {
                return self.err(format!("multi-line quoted scalars are not supported (started on line {l0})"));
            }
            if q == b'"' && c == b'\\' {
                let e = self.ahead(1).unwrap_or(b'\\');
                match e {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'0' => out.push(0),
                    b'\\' | b'"' | b'/' => out.push(e),
                    other => return self.err(format!("unknown escape \\{}", other as char)),
                }
                self.i += 2;
                continue;
            }
            if c == q {
                if q == b'\'' && self.ahead(1) == Some(b'\'') {
                    out.push(b'\'');
                    self.i += 2;
                    continue;
                }
                self.i += 1;
                break;
            }
            out.push(c);
            self.i += 1;
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }
}

fn is_keychar(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-' | b'/' | b'$')
}

fn trim_ws(b: &[u8]) -> &[u8] {
    let mut a = 0;
    let mut z = b.len();
    while a < z && matches!(b[a], b' ' | b'\t') {
        a += 1;
    }
    while z > a && matches!(b[z - 1], b' ' | b'\t' | b'\r') {
        z -= 1;
    }
    &b[a..z]
}

fn bytes_to_s(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// A plain scalar's type, as PyYAML's `safe_load` resolves it: the true/false/yes/no/on/off word
/// families to bool, integers to i64, decimals to f64, `~`/`null`/empty to Null, else a string.
fn infer(s: &str) -> Y {
    match s {
        "" | "~" | "null" | "Null" | "NULL" => Y::Null,
        "true" | "True" | "TRUE" | "yes" | "Yes" | "YES" | "on" | "On" | "ON" => Y::B(true),
        "false" | "False" | "FALSE" | "no" | "No" | "NO" | "off" | "Off" | "OFF" => Y::B(false),
        _ => {
            if let Some(v) = parse_int(s) {
                return Y::I(v);
            }
            if looks_float(s) {
                if let Ok(v) = s.parse::<f64>() {
                    return Y::F(v);
                }
            }
            Y::S(s.to_string())
        }
    }
}

fn parse_int(t: &str) -> Option<i64> {
    let (neg, d) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let v: i64 = d.parse().ok()?;
    Some(if neg { -v } else { v })
}

fn looks_float(t: &str) -> bool {
    let bs = t.as_bytes();
    if bs.is_empty() || !matches!(bs[0], b'0'..=b'9' | b'+' | b'-' | b'.') {
        return false;
    }
    if !(t.contains('.') || t.contains('e') || t.contains('E')) {
        return false;
    }
    bs.iter()
        .all(|&c| c.is_ascii_digit() || matches!(c, b'.' | b'+' | b'-' | b'e' | b'E'))
}

//! jsonmini — a minimal JSON reader for the ArchSim request files (one object of strings,
//! booleans, nulls and arrays; numbers parsed for completeness). Zero dependencies, like the
//! rest of this crate; the response side of the protocol is plain text and needs no writer.

use crate::archsim::R;

#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Obj(Vec<(String, J)>),
    Arr(Vec<J>),
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Null,
}

impl J {
    /// The member `k` of an object (None elsewhere).
    pub fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(p) => p.iter().find(|(n, _)| n == k).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[J]> {
        match self {
            J::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            J::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, J::Null)
    }
}

/// Parse one JSON value document (leading/trailing whitespace allowed). Errors carry the byte
/// position, enough to find the spot in a generated request file.
pub fn parse(text: &str) -> R<J> {
    let b = text.as_bytes();
    let mut p = P { b, i: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != b.len() {
        return Err(format!("json: trailing content at byte {}", p.i));
    }
    Ok(v)
}

struct P<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn err<T>(&self, m: &str) -> R<T> {
        Err(format!("json: {m} at byte {}", self.i))
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn value(&mut self) -> R<J> {
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(J::Str(self.string()?)),
            Some(b't') => {
                self.word("true")?;
                Ok(J::Bool(true))
            }
            Some(b'f') => {
                self.word("false")?;
                Ok(J::Bool(false))
            }
            Some(b'n') => {
                self.word("null")?;
                Ok(J::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            _ => self.err("expected a value"),
        }
    }
    fn word(&mut self, w: &str) -> R<()> {
        if self.b[self.i..].starts_with(w.as_bytes()) {
            self.i += w.len();
            Ok(())
        } else {
            self.err("expected a literal")
        }
    }
    fn object(&mut self) -> R<J> {
        self.i += 1; // '{'
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(J::Obj(out));
        }
        loop {
            self.ws();
            if self.peek() != Some(b'"') {
                return self.err("expected a key");
            }
            let k = self.string()?;
            self.ws();
            if self.peek() != Some(b':') {
                return self.err("expected ':' after the key");
            }
            self.i += 1;
            self.ws();
            let v = self.value()?;
            out.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(J::Obj(out));
                }
                _ => return self.err("expected ',' or '}'"),
            }
        }
    }
    fn array(&mut self) -> R<J> {
        self.i += 1; // '['
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(J::Arr(out));
        }
        loop {
            self.ws();
            out.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(J::Arr(out));
                }
                _ => return self.err("expected ',' or ']'"),
            }
        }
    }
    fn string(&mut self) -> R<String> {
        self.i += 1; // '"'
        let mut raw: Vec<u8> = Vec::new();
        loop {
            let c = match self.peek() {
                None => return self.err("unterminated string"),
                Some(c) => c,
            };
            if c == b'"' {
                self.i += 1;
                break;
            }
            if c != b'\\' {
                raw.push(c); // UTF-8 sequence bytes pass through as-is
                self.i += 1;
                continue;
            }
            self.i += 1;
            let e = match self.peek() {
                None => return self.err("unterminated escape"),
                Some(e) => e,
            };
            self.i += 1;
            match e {
                b'"' => raw.push(b'"'),
                b'\\' => raw.push(b'\\'),
                b'/' => raw.push(b'/'),
                b'n' => raw.push(b'\n'),
                b't' => raw.push(b'\t'),
                b'r' => raw.push(b'\r'),
                b'b' => raw.push(8),
                b'f' => raw.push(12),
                b'u' => {
                    let cp = self.hex4()?;
                    if (0xD800..0xDC00).contains(&cp) {
                        // a high surrogate: it must pair with a following low one
                        if self.peek() == Some(b'\\') && self.b.get(self.i + 1) == Some(&b'u') {
                            let save = self.i;
                            self.i += 2;
                            let lo = self.hex4()?;
                            if (0xDC00..0xE000).contains(&lo) {
                                let c = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                if let Some(ch) = char::from_u32(c) {
                                    let mut buf = [0u8; 4];
                                    raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                    continue;
                                }
                            }
                            self.i = save;
                        }
                        return self.err("lone surrogate");
                    }
                    match char::from_u32(cp) {
                        Some(ch) => {
                            let mut buf = [0u8; 4];
                            raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        None => return self.err("bad code point"),
                    }
                }
                _ => return self.err("unknown escape"),
            }
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    fn hex4(&mut self) -> R<u32> {
        if self.i + 4 > self.b.len() {
            return self.err("short \\u escape");
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
        let v = u32::from_str_radix(s, 16).map_err(|_| "bad \\u escape".to_string())?;
        self.i += 4;
        Ok(v)
    }
    fn number(&mut self) -> R<J> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.i < self.b.len() && (self.b[self.i].is_ascii_digit() || matches!(self.b[self.i], b'.' | b'e' | b'E' | b'+' | b'-')) {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        if s.contains('.') || s.contains('e') || s.contains('E') {
            match s.parse::<f64>() {
                Ok(v) => Ok(J::Float(v)),
                Err(_) => self.err("bad number"),
            }
        } else {
            match s.parse::<i64>() {
                Ok(v) => Ok(J::Int(v)),
                Err(_) => self.err("bad number"),
            }
        }
    }
}

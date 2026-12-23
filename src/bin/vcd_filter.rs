//! vcd_filter: copy only the listed signals of a VCD into a small VCD, for the waveform viewer.
//!
//! verilogParse vcd_to_dat_files.py (`ensure`) converts only the displayed signals (designer, 2026-12-22): reading the
//! whole of TST_CMPLX_FLTR5's 1,782 MB VCD in Python takes many minutes and GB; this copies 16 of its signals in 5.5 s.
//!   - KEEP: full names, one per line (TB_X.X.DUT.A, without a bit range);
//!   - an instant (#time) is written only when a kept signal has a record there, and the last one always;
//!   - a scope is written only when it holds a kept signal.
//!
//! --siblings FILE: buses (full names) without a value of their own, whose bits may be recorded as one-bit signals: also
//! keeps what vcd_to_dat_files `_synthesize_dead_buses` looks at: every signal of the same name one level deeper, and the
//! one-bit signals NAME<digits> in the bus's own scope and in the scopes of those.
//! --top: also keeps every signal of the test bench's own scope (names with one dot): what the viewer shows when no
//! signal is ticked in Display.
//!
//! Usage: vcd_filter IN.vcd KEEP OUT.vcd [--siblings FILE] [--top]

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

const USAGE: &str = "usage: vcd_filter IN.vcd KEEP OUT.vcd [--siblings FILE] [--top]";

fn die(msg: &str) -> ! {
    eprintln!("vcd_filter: {msg}");
    std::process::exit(2);
}

fn names(path: &str) -> io::Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect())
}

/// (depth of the scope, the bus's last name) of --siblings, and the scopes in which its one-bit signals count.
struct Siblings {
    deeper: HashSet<(usize, String)>,
    bits: HashMap<String, HashSet<String>>, // scope -> bus names
}

/// Calls f(keyword, tokens up to $end) for every header section, up to $enddefinitions.
fn header(rd: &mut impl BufRead, mut f: impl FnMut(&str, &[String]) -> io::Result<()>) -> io::Result<()> {
    let mut sect: Vec<String> = Vec::new();
    let mut line = Vec::<u8>::new();
    loop {
        line.clear();
        if rd.read_until(b'\n', &mut line)? == 0 {
            die("no $enddefinitions: not a complete VCD header");
        }
        for t in String::from_utf8_lossy(&line).split_whitespace() {
            if t != "$end" {
                sect.push(t.to_string());
                continue;
            }
            if !sect.is_empty() {
                f(&sect[0], &sect[1..])?;
                if sect[0] == "$enddefinitions" {
                    return Ok(());
                }
            }
            sect.clear();
        }
    }
}

/// A $var's name without a bit range written onto it (A[3:0] -> A).
fn bare(reference: &str) -> &str {
    reference.split('[').next().unwrap_or(reference)
}

fn main() -> io::Result<()> {
    let mut pos: Vec<String> = Vec::new();
    let (mut sib_file, mut top) = (None, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--siblings" => sib_file = Some(args.next().unwrap_or_else(|| die("--siblings needs a file"))),
            "--top" => top = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => pos.push(a),
        }
    }
    if pos.len() != 3 {
        die(USAGE);
    }
    let open = || File::open(&pos[0]).unwrap_or_else(|e| die(&format!("{}: {e}", pos[0])));
    let keep: HashSet<String> = names(&pos[1])?.into_iter().collect();

    let mut sib = Siblings { deeper: HashSet::new(), bits: HashMap::new() };
    if let Some(p) = &sib_file {
        for n in names(p)? {
            if let Some((scope, last)) = n.rsplit_once('.') {
                sib.deeper.insert((scope.split('.').count() + 1, last.to_string()));
                sib.bits.entry(scope.to_string()).or_default().insert(last.to_string());
            }
        }
        // the scopes one level deeper that hold a signal of the same name: a pass over the header alone
        let mut scope: Vec<String> = Vec::new();
        header(&mut BufReader::with_capacity(1 << 20, open()), |kw, b| {
            match kw {
                "$scope" => scope.push(b.get(1).cloned().unwrap_or_default()),
                "$upscope" => {
                    scope.pop();
                }
                "$var" if b.len() > 3 => {
                    let key = (scope.len(), bare(&b[3]).to_string());
                    if sib.deeper.contains(&key) {
                        sib.bits.entry(scope.join(".")).or_default().insert(key.1);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
    }

    let mut rd = BufReader::with_capacity(1 << 22, open());
    let mut w = BufWriter::with_capacity(1 << 20, File::create(&pos[2])?);
    let mut ids: HashSet<Vec<u8>> = HashSet::new();
    let mut scope: Vec<(String, String)> = Vec::new(); // (type, name)
    let mut path: Vec<String> = Vec::new(); // the scope's full name at each level
    let mut written = 0usize; // how many of the open scopes are in the output
    let mut nkept = 0usize;
    header(&mut rd, |kw, b| {
        match kw {
            "$scope" => {
                let name = b.get(1).cloned().unwrap_or_default();
                path.push(path.last().map_or(name.clone(), |p| format!("{p}.{name}")));
                scope.push((b.first().cloned().unwrap_or_default(), name));
            }
            "$upscope" => {
                if written == scope.len() && written > 0 {
                    written -= 1;
                    writeln!(w, "$upscope $end")?;
                }
                scope.pop();
                path.pop();
            }
            "$var" => {
                if b.len() < 4 {
                    return Ok(());
                }
                let (here, last) = (path.last().map_or("", |p| p.as_str()), bare(&b[3]));
                let is_bit = |n: &String| {
                    last.strip_prefix(n.as_str()).is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()))
                };
                let k = keep.contains(&format!("{here}.{last}"))
                    || keep.contains(&format!("{here}.{}", b[3]))
                    || (top && scope.len() == 1)
                    || (!sib.bits.is_empty()
                        && (sib.deeper.contains(&(scope.len(), last.to_string()))
                            || (b[1] == "1" && sib.bits.get(here).is_some_and(|s| s.iter().any(is_bit)))));
                if k {
                    for (ty, name) in &scope[written..] {
                        writeln!(w, "$scope {ty} {name} $end")?;
                    }
                    written = scope.len();
                    writeln!(w, "$var {} $end", b.join(" "))?;
                    ids.insert(b[2].clone().into_bytes());
                    nkept += 1;
                }
            }
            "$comment" => {}
            _ => writeln!(w, "{kw} {} $end", b.join(" "))?,
        }
        Ok(())
    })?;

    let mut line = Vec::<u8>::new();
    let mut time = Vec::<u8>::new(); // the current instant's line, until it is written
    let mut in_comment = false;
    loop {
        line.clear();
        if rd.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        let l = line.trim_ascii();
        if in_comment {
            in_comment = !l.ends_with(b"$end");
            continue;
        }
        let keep_it = match l.first() {
            None => false,
            Some(b'#') => {
                time.clear();
                time.extend_from_slice(l);
                false
            }
            Some(b'$') => {
                let comment = l.starts_with(b"$comment");
                in_comment = comment && !l.ends_with(b"$end");
                !comment
            }
            Some(b'b' | b'B' | b'r' | b'R' | b's' | b'S') => {
                l.iter().rposition(|&c| c == b' ').is_some_and(|p| ids.contains(&l[p + 1..]))
            }
            Some(_) => ids.contains(&l[1..]),
        };
        if keep_it {
            if !time.is_empty() {
                w.write_all(&time)?;
                w.write_all(b"\n")?;
                time.clear();
            }
            w.write_all(l)?;
            w.write_all(b"\n")?;
        }
    }
    if !time.is_empty() {
        w.write_all(&time)?; // the end of the run
        w.write_all(b"\n")?;
    }
    w.flush()?;
    eprintln!("vcd_filter: {nkept} names, {} signals kept", ids.len());
    Ok(())
}

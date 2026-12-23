//! vcd_count: count the changes of every net bit of an iVerilog VCD, per frame of periods, without storing the changes.
//!
//! Plan ~/.claude/plans/i-would-like-to-sorted-cupcake-of-c4c27f9c-0de3-46c5-9434-990d7cc309c7.md (2026-12-17), step 1.
//! The VCD comes from a file or from a pipe (iVerilog writing into a FIFO), so the run's changes never reach the disk.
//! A change is counted exactly as SimLib run_sim_ui.py `_compute_digital_power_core` charges it from the change list
//! that verilogParse vcd2swift.py builds:
//!   - every record of a signal at one instant is one change: the bits flipped are (value just before the instant) xor
//!     (last value written at it);
//!   - a record with x or z (scalar, or any bit of a vector) is ignored: the signal keeps its last value;
//!   - the first instant at which a signal has a value is its starting value, not a change;
//!   - a vector shorter than its width is zero-extended (as Python's int(bits, 2)).
//! Time of an instant in periods: t_per = (tick as f64) * ps_per_tick / per_ps, as vcd2swift computes updTm.
//! Frame k holds the instants with start + k*frame <= t_per < start + (k+1)*frame; every instant before `start` goes to
//! frame -1.
//!
//! Output folder OUT: header.json (timescale, the $var list in file order, each signal's width and first bit number,
//! the frames), frame_ptr.u64 (nframes + 1 offsets), bit.u32 and count.u32 (per frame, the bits that changed and how
//! often; little-endian), sig_ptr.u64, sig.u32 and sigcount.u32 (per frame, the signals that changed and at how many
//! instants: run_sim_ui charges a multi-bit signal that is not a bus in the capacitance table once per such instant). With --keep FILE --keep-vcd PATH it also writes a VCD of only the listed scopes and signals
//! (one per line, e.g. TB_X.X.DUT.A: that scope or signal and everything below it), for the waveform viewer. It holds an
//! instant only when a listed signal has a record there, the first instant of each period, and the last one.
//!
//! --settled (2026-12-18, to compare with CarrySave's Arch Sim + Timing, which charges at most one transition per net
//! per half period): a bit is counted once per half period [k*PER/2, (k+1)*PER/2) whose end value differs from its
//! start value (glitches inside the half are not counted); a half is counted in the frame it lies in. Signals named
//! E_* (the power models' class toggles, one per classified input change) keep their counts per instant.
//!
//! Usage: vcd_count (VCD|-) OUT --per PS [--start PER] [--frame PER] [--keep FILE --keep-vcd PATH] [--settled]

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};

struct Sig {
    width: usize,
    word0: usize,    // first word of its value in `cur` / `bef`
    bit0: usize,     // its first bit number in the counts
    has_val: bool,   // a value was seen at an earlier instant
    touched: u64,    // instant number of its last record (0 = never)
    had_val_before: bool,
    keep: bool,
    raw: bool,       // --settled: counted per instant all the same (E_* class toggles)
    snap_valid: bool,
    in_since: bool,
}

fn die(msg: &str) -> ! {
    eprintln!("vcd_count: {msg}");
    std::process::exit(2);
}

fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn unit_to_ps(u: &str) -> f64 {
    match u {
        "fs" => 0.001,
        "ps" => 1.0,
        "ns" => 1_000.0,
        "us" => 1_000_000.0,
        "ms" => 1_000_000_000.0,
        "s" => 1e12,
        _ => 1.0,
    }
}

struct Counter {
    sigs: Vec<Sig>,
    cur: Vec<u64>,
    bef: Vec<u64>,
    cnt: Vec<u32>,        // the current frame's counts, by bit number
    dirty: Vec<u32>,      // bit numbers with cnt > 0 in the current frame
    scnt: Vec<u32>,       // the current frame's changes per signal (instants with any bit flipped)
    sdirty: Vec<u32>,     // signals with scnt > 0
    pending: Vec<u32>,    // signals with a record at the current instant
    instant: u64,
    frame: i64,
    frames: Vec<i64>,
    frame_ptr: Vec<u64>,
    sig_ptr: Vec<u64>,
    out_sig: BufWriter<File>,
    out_scnt: BufWriter<File>,
    nsout: u64,
    out_bit: BufWriter<File>,
    out_cnt: BufWriter<File>,
    nout: u64,
    settled: bool,
    snap: Vec<u64>,     // --settled: each signal's value at the last half-period boundary
    since: Vec<u32>,    // --settled: signals with a record since that boundary
}

impl Counter {
    fn bump(&mut self, s: usize, w0: usize, nw: usize, bit0: usize, against_snap: bool) {
        let mut any = false;
        for w in 0..nw {
            let other = if against_snap { self.snap[w0 + w] } else { self.bef[w0 + w] };
            let mut x = self.cur[w0 + w] ^ other;
            any |= x != 0;
            while x != 0 {
                let b = x.trailing_zeros() as usize;
                x &= x - 1;
                let k = bit0 + w * 64 + b;
                if self.cnt[k] == 0 {
                    self.dirty.push(k as u32);
                }
                self.cnt[k] += 1;
            }
        }
        if any {
            if self.scnt[s] == 0 {
                self.sdirty.push(s as u32);
            }
            self.scnt[s] += 1;
        }
    }

    /// --settled: a half-period boundary; every signal recorded since the last one is counted against its value there.
    fn sample(&mut self) {
        let since = std::mem::take(&mut self.since);
        for &s in &since {
            let s = s as usize;
            let (w0, nw, bit0, valid) = {
                let sg = &self.sigs[s];
                (sg.word0, sg.width.div_ceil(64), sg.bit0, sg.snap_valid)
            };
            if valid {
                self.bump(s, w0, nw, bit0, true);
            }
            self.snap[w0..w0 + nw].copy_from_slice(&self.cur[w0..w0 + nw]);
            let sg = &mut self.sigs[s];
            sg.snap_valid = true;
            sg.in_since = false;
        }
        self.since = since;
        self.since.clear();
    }

    fn end_instant(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        for &s in &pending {
            if self.settled && !self.sigs[s as usize].raw {
                let sg = &mut self.sigs[s as usize];
                if !sg.in_since {
                    sg.in_since = true;
                    self.since.push(s);
                }
                sg.has_val = true;
                continue;
            }
            let (hv, w0, nw, bit0) = {
                let sg = &self.sigs[s as usize];
                (sg.had_val_before, sg.word0, sg.width.div_ceil(64), sg.bit0)
            };
            if hv {
                self.bump(s as usize, w0, nw, bit0, false);
            }
            self.sigs[s as usize].has_val = true;
        }
        self.pending = pending;
        self.pending.clear();
    }

    fn flush_frame(&mut self) -> io::Result<()> {
        if self.dirty.is_empty() {
            return Ok(());
        }
        self.dirty.sort_unstable();
        for &k in &self.dirty {
            self.out_bit.write_all(&k.to_le_bytes())?;
            self.out_cnt.write_all(&self.cnt[k as usize].to_le_bytes())?;
            self.cnt[k as usize] = 0;
        }
        self.nout += self.dirty.len() as u64;
        self.dirty.clear();
        self.sdirty.sort_unstable();
        for &s in &self.sdirty {
            self.out_sig.write_all(&s.to_le_bytes())?;
            self.out_scnt.write_all(&self.scnt[s as usize].to_le_bytes())?;
            self.scnt[s as usize] = 0;
        }
        self.nsout += self.sdirty.len() as u64;
        self.sdirty.clear();
        self.sig_ptr.push(self.nsout);
        self.frames.push(self.frame);
        self.frame_ptr.push(self.nout);
        Ok(())
    }

    /// A record of signal s: `bits` most significant first ('0'/'1'; anything else = x or z, ignored).
    fn record(&mut self, s: usize, bits: &[u8]) {
        let (width, word0) = (self.sigs[s].width, self.sigs[s].word0);
        if bits.iter().any(|&c| c != b'0' && c != b'1') {
            return;
        }
        let sg = &mut self.sigs[s];
        if sg.touched != self.instant {
            sg.touched = self.instant;
            sg.had_val_before = sg.has_val;
            let nw = width.div_ceil(64);
            self.bef[word0..word0 + nw].copy_from_slice(&self.cur[word0..word0 + nw]);
            self.pending.push(s as u32);
        }
        let nw = width.div_ceil(64);
        for w in 0..nw {
            self.cur[word0 + w] = 0;
        }
        let n = bits.len();
        for (i, &c) in bits.iter().enumerate() {
            let b = n - 1 - i; // bit number from the lsb
            if b < width && c == b'1' {
                self.cur[word0 + b / 64] |= 1u64 << (b % 64);
            }
        }
    }
}

/// Write the instant to the kept VCD, once, before its first record.
fn kept_time(w: &mut impl Write, tick: &mut Option<u64>) -> io::Result<()> {
    match tick.take() {
        Some(t) => writeln!(w, "#{t}"),
        None => Ok(()),
    }
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut pos: Vec<String> = Vec::new();
    let (mut per_ps, mut start, mut frame_len) = (0.0f64, 0.0f64, 16.0f64);
    let (mut keep_file, mut keep_vcd): (Option<String>, Option<String>) = (None, None);
    let mut settled = false;
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        let mut val = || {
            i += 1;
            args.get(i).cloned().unwrap_or_else(|| die(&format!("{a} needs a value")))
        };
        match a.as_str() {
            "--per" => per_ps = val().parse().unwrap_or_else(|_| die("--per: a number of ps")),
            "--start" => start = val().parse().unwrap_or_else(|_| die("--start: a number of periods")),
            "--frame" => frame_len = val().parse().unwrap_or_else(|_| die("--frame: a number of periods")),
            "--keep" => keep_file = Some(val()),
            "--keep-vcd" => keep_vcd = Some(val()),
            "--settled" => settled = true,
            "-h" | "--help" => {
                println!("usage: vcd_count (VCD|-) OUT --per PS [--start PER] [--frame PER] [--keep FILE --keep-vcd PATH] [--settled]");
                return Ok(());
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }
    if pos.len() != 2 || per_ps <= 0.0 || frame_len <= 0.0 {
        die("usage: vcd_count (VCD|-) OUT --per PS [--start PER] [--frame PER] [--keep FILE --keep-vcd PATH] [--settled]");
    }
    if keep_file.is_some() != keep_vcd.is_some() {
        die("--keep and --keep-vcd go together");
    }
    let keeps: Vec<String> = match &keep_file {
        Some(p) => std::fs::read_to_string(p)?
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
        None => Vec::new(),
    };
    let input: Box<dyn Read> = if pos[0] == "-" {
        Box::new(io::stdin())
    } else {
        Box::new(File::open(&pos[0]).unwrap_or_else(|e| die(&format!("{}: {e}", pos[0]))))
    };
    let mut rd = BufReader::with_capacity(1 << 22, input);
    let out = std::path::PathBuf::from(&pos[1]);
    std::fs::create_dir_all(&out)?;
    let mut kv: Option<BufWriter<File>> = match &keep_vcd {
        Some(p) => Some(BufWriter::with_capacity(1 << 20, File::create(p)?)),
        None => None,
    };

    // ---- header: up to $enddefinitions ----
    let mut head = String::new();
    let mut line = Vec::<u8>::new();
    loop {
        line.clear();
        if rd.read_until(b'\n', &mut line)? == 0 {
            die("no $enddefinitions: not a complete VCD header");
        }
        let l = String::from_utf8_lossy(&line).into_owned();
        head.push_str(&l);
        if l.contains("$enddefinitions") {
            break;
        }
    }
    let toks: Vec<&str> = head.split_whitespace().collect();
    let mut ps_per_tick = 1.0f64;
    let mut scope: Vec<String> = Vec::new();
    let mut ids: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut sigs: Vec<Sig> = Vec::new();
    let mut codes: Vec<String> = Vec::new();
    let mut vars_json: Vec<String> = Vec::new();
    let (mut nwords, mut nbits) = (0usize, 0usize);
    let mut kept_head = String::new();
    let mut t = 0;
    while t < toks.len() {
        let kw = toks[t];
        let mut j = t + 1;
        while j < toks.len() && toks[j] != "$end" {
            j += 1;
        }
        let body = &toks[t + 1..j.min(toks.len())];
        let whole = toks[t..(j + 1).min(toks.len())].join(" ");
        match kw {
            "$timescale" => {
                let s: String = body.concat();
                let d: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
                let u: String = s.chars().skip_while(|c| c.is_ascii_digit()).collect();
                if let Ok(n) = d.parse::<i64>() {
                    ps_per_tick = n as f64 * unit_to_ps(&u);
                }
                kept_head.push_str(&whole);
                kept_head.push('\n');
            }
            "$scope" => {
                scope.push(body.get(1).unwrap_or(&"").to_string());
                kept_head.push_str(&whole);
                kept_head.push('\n');
            }
            "$upscope" => {
                scope.pop();
                kept_head.push_str(&whole);
                kept_head.push('\n');
            }
            "$var" => {
                // $var <type> <size> <id_code> <reference> [<bit index>] $end
                let size: usize = body.get(1).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
                let code = body.get(2).unwrap_or(&"").to_string();
                let reference = body.get(3).unwrap_or(&"").to_string();
                let s = match ids.get(code.as_bytes()) {
                    Some(&s) => s,
                    None => {
                        let s = sigs.len();
                        sigs.push(Sig {
                            width: size,
                            word0: nwords,
                            bit0: nbits,
                            has_val: false,
                            touched: 0,
                            had_val_before: false,
                            keep: false,
                            raw: false,
                            snap_valid: false,
                            in_since: false,
                        });
                        nwords += size.div_ceil(64);
                        nbits += size;
                        ids.insert(code.clone().into_bytes(), s);
                        codes.push(code.clone());
                        s
                    }
                };
                if reference.starts_with("E_") {
                    sigs[s].raw = true;
                }
                let full = format!("{}.{}", scope.join("."), reference);
                let keep = keeps.iter().any(|k| full == *k || full.starts_with(&format!("{k}.")) || full.starts_with(&format!("{k}[")));
                if keep {
                    sigs[s].keep = true;
                    kept_head.push_str(&whole);
                    kept_head.push('\n');
                }
                let sc: Vec<String> = scope.iter().map(|x| json_str(x)).collect();
                vars_json.push(format!("[[{}],{},{},{}]", sc.join(","), s, size, json_str(&reference)));
            }
            _ => {
                kept_head.push_str(&whole);
                kept_head.push('\n');
            }
        }
        t = j + 1;
    }
    if let Some(w) = kv.as_mut() {
        w.write_all(kept_head.as_bytes())?;
    }

    let nsig = sigs.len();
    let mut c = Counter {
        sigs,
        cur: vec![0; nwords],
        bef: vec![0; nwords],
        cnt: vec![0; nbits],
        dirty: Vec::new(),
        scnt: vec![0; nsig],
        sdirty: Vec::new(),
        sig_ptr: vec![0],
        out_sig: BufWriter::with_capacity(1 << 20, File::create(out.join("sig.u32"))?),
        out_scnt: BufWriter::with_capacity(1 << 20, File::create(out.join("sigcount.u32"))?),
        nsout: 0,
        pending: Vec::new(),
        instant: 1,
        frame: i64::MIN,
        frames: Vec::new(),
        frame_ptr: vec![0],
        out_bit: BufWriter::with_capacity(1 << 20, File::create(out.join("bit.u32"))?),
        out_cnt: BufWriter::with_capacity(1 << 20, File::create(out.join("count.u32"))?),
        nout: 0,
        settled,
        snap: vec![0; nwords],
        since: Vec::new(),
    };
    let frame_of_per = |t_per: f64| -> i64 {
        if t_per < start {
            return -1;
        }
        let mut k = ((t_per - start) / frame_len).floor() as i64;
        // the edges as start + k*frame, the sum a window test compares with
        while k > 0 && t_per < start + (k as f64) * frame_len {
            k -= 1;
        }
        while t_per >= start + ((k + 1) as f64) * frame_len {
            k += 1;
        }
        k
    };
    let frame_of = |tick: u64| -> i64 { frame_of_per((tick as f64) * ps_per_tick / per_ps) };
    c.frame = frame_of(0);
    let half_ps = per_ps / 2.0;
    let mut next_half: u64 = 1; // --settled: the next boundary is next_half * PER/2
    let (mut tick, mut nrec) = (0u64, 0u64);
    let mut in_comment = false;
    let mut kept_tick: Option<u64> = None; // --keep-vcd: the current instant, until it is written
    let mut kept_per = i64::MIN;
    loop {
        line.clear();
        if rd.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        let mut l: &[u8] = &line;
        while let Some((&last, rest)) = l.split_last() {
            if last == b'\n' || last == b'\r' || last == b' ' {
                l = rest;
            } else {
                break;
            }
        }
        if l.is_empty() {
            continue;
        }
        if in_comment {
            in_comment = !l.windows(4).any(|w| w == b"$end");
            continue;
        }
        match l[0] {
            b'#' => {
                c.end_instant();
                tick = std::str::from_utf8(&l[1..]).ok().and_then(|s| s.parse().ok()).unwrap_or(tick);
                c.instant += 1;
                if settled {
                    let t_ps = (tick as f64) * ps_per_tick;
                    while (next_half as f64) * half_ps <= t_ps {
                        // the half ending here lies in the frame of its middle
                        let fb = frame_of_per(((next_half as f64) - 0.5) * half_ps / per_ps);
                        if fb != c.frame {
                            c.flush_frame()?;
                            c.frame = fb;
                        }
                        c.sample();
                        next_half += 1;
                    }
                }
                let f = frame_of(tick);
                if f != c.frame {
                    c.flush_frame()?;
                    c.frame = f;
                }
                if let Some(w) = kv.as_mut() {
                    // written when a kept signal changes (kept_time); also once per period, flushed: SimLib
                    // lib/vcd_progress.py reads how far the run is from the end of this file
                    kept_tick = Some(tick);
                    let per = ((tick as f64) * ps_per_tick / per_ps).floor() as i64;
                    if per != kept_per {
                        kept_per = per;
                        kept_time(w, &mut kept_tick)?;
                        w.flush()?;
                    }
                }
            }
            b'0' | b'1' | b'x' | b'X' | b'z' | b'Z' => {
                if let Some(&s) = ids.get(&l[1..]) {
                    nrec += 1;
                    c.record(s, &l[..1]);
                    if c.sigs[s].keep {
                        if let Some(w) = kv.as_mut() {
                            kept_time(w, &mut kept_tick)?;
                            w.write_all(l)?;
                            w.write_all(b"\n")?;
                        }
                    }
                }
            }
            b'b' | b'B' => {
                if let Some(sp) = l.iter().position(|&x| x == b' ') {
                    let (bits, code) = (&l[1..sp], &l[sp + 1..]);
                    if let Some(&s) = ids.get(code) {
                        nrec += 1;
                        c.record(s, bits);
                        if c.sigs[s].keep {
                            if let Some(w) = kv.as_mut() {
                                kept_time(w, &mut kept_tick)?;
                                w.write_all(l)?;
                                w.write_all(b"\n")?;
                            }
                        }
                    }
                }
            }
            b'$' => {
                in_comment = l.starts_with(b"$comment") && !l.windows(4).any(|w| w == b"$end");
                if let Some(w) = kv.as_mut() {
                    if !l.starts_with(b"$comment") {
                        kept_time(w, &mut kept_tick)?;
                        w.write_all(l)?;
                        w.write_all(b"\n")?;
                    }
                }
            }
            _ => {} // real and string records (r.., s..): ignored, as vcd2swift
        }
    }
    c.end_instant();
    if settled {
        c.sample();
    }
    c.flush_frame()?;
    c.out_bit.flush()?;
    c.out_cnt.flush()?;
    c.out_sig.flush()?;
    c.out_scnt.flush()?;
    if let Some(w) = kv.as_mut() {
        kept_time(w, &mut kept_tick)?; // the end of the run
        w.flush()?;
    }
    let mut fp = BufWriter::new(File::create(out.join("frame_ptr.u64"))?);
    for p in &c.frame_ptr {
        fp.write_all(&p.to_le_bytes())?;
    }
    fp.flush()?;
    let mut sp = BufWriter::new(File::create(out.join("sig_ptr.u64"))?);
    for p in &c.sig_ptr {
        sp.write_all(&p.to_le_bytes())?;
    }
    sp.flush()?;
    let end_per = (tick as f64) * ps_per_tick / per_ps;
    let sig_json: Vec<String> = c
        .sigs
        .iter()
        .zip(codes.iter())
        .map(|(s, code)| format!("[{},{},{}]", json_str(code), s.width, s.bit0))
        .collect();
    let frames_json: Vec<String> = c.frames.iter().map(|f| f.to_string()).collect();
    let mut h = BufWriter::new(File::create(out.join("header.json"))?);
    write!(
        h,
        "{{\"format\":1,\"ps_per_tick\":{ps_per_tick:e},\"per_ps\":{per_ps:e},\"start_per\":{start:e},\"frame_per\":{frame_len:e},\
\"end_per\":{end_per:e},\"records\":{nrec},\"nbits\":{nbits},\"signals\":[{}],\"frames\":[{}],\"vars\":[{}]}}",
        sig_json.join(","),
        frames_json.join(","),
        vars_json.join(",")
    )?;
    h.flush()?;
    eprintln!(
        "vcd_count: {} signals, {} bits, {} records, {} frames, {} (bit, count) pairs, last time {:.3} periods",
        c.sigs.len(),
        nbits,
        nrec,
        c.frames.len(),
        c.nout,
        end_per
    );
    Ok(())
}

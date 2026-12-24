//! Generated code for archsim (the Rust counterpart of Swift's `ArchStructCodegen.swift`; plan
//! ~/.claude/plans/rust-archsim-codegen.md, designer 2026-12-11). For each cell, `evaluate` (one
//! evaluation pass of all instances: the registers' outputs from their stored values, the Moore
//! children, then every other instance in list order) is written out as straight-line Rust with
//! every arena word, shift and mask, pin role and width a constant, into `src/archsim/generated.rs`.
//! The model expressions are those of `models::run_model`, unchanged. Settling, clock edges,
//! sub-cell steps and the sub-cell result cache stay in the interpreter (`sim.rs`), reached
//! through `GenCtx`.
//!
//! Each generated cell carries the fingerprint of the compiled tables it was made from; the
//! interpreter uses it only when the fingerprint matches, otherwise it interprets (a stale
//! `generated.rs` is never wrong, only slower). `ARCH_NOGEN=1` forces the interpreter.
//! Regenerate: `cargo run --release --bin archsim_gen` (reads `archsim_gen.txt`), then rebuild.
//!
//! Written in Rust, not with Python's string.Template and YAML (the global rule for generated
//! text files): the content is the compiled tables that exist only inside this simulator; the
//! netlist content itself comes from the SimLib YAML files.

use super::models::{GOp, MKind, NO_PIN, PIdx};
use super::reader::{Dir, Runs};
use super::sim::Struct;
use std::collections::HashSet;
use std::fmt::Write;
use std::rc::Rc;

/// FNV-1a, fed through `fmt::Write` so the tables are hashed without building a string.
struct Fnv(u64);
impl Write for Fnv {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        for b in s.bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001b3);
        }
        Ok(())
    }
}

/// The fingerprint of everything the generated evaluate of `s` bakes in: the arena size, every
/// plan in order (flags, model, sequential rule, pin directions, runs, sub-cell wiring, state
/// slots), and the model/body choice (use_models).
pub fn fingerprint(s: &Struct) -> u64 {
    let mut h = Fnv(0xcbf29ce484222325);
    let _ = write!(h, "ARCHSIM-GEN-2|{}|{}|{}|", s.name, s.use_models, s.arena_words);
    let mut mc: Vec<u32> = s.mainclk.iter().copied().collect();
    let mut dc: Vec<u32> = s.midclk.iter().copied().collect();
    mc.sort_unstable();
    dc.sort_unstable();
    let _ = write!(h, "{mc:?}{dc:?}{:?}", s.metas());
    let l = s.lay();
    for (k, pl) in s.plans.iter().enumerate() {
        let c = &pl.cell;
        let _ = write!(
            h,
            "#{}|{}|{}{}{}|{}|{}{}{}|{:?}|{:?}|{}|{}|",
            pl.name, pl.n, pl.seq as u8, pl.moore as u8, pl.substep as u8, c.name,
            c.has_model as u8, c.has_file as u8, c.sub.is_some() as u8, c.mkind, c.seq_kind,
            l.seq_base[k], l.child_base[k]
        );
        for p in c.pins.iter() {
            let _ = write!(h, "{:?}", p.dir);
        }
        for pc in pl.conns.iter() {
            let _ = write!(h, "{:?}", pc.runs);
        }
        let _ = write!(h, "{:?}{:?}", pl.submaps, pl.clk);
    }
    h.0
}

fn hx(x: u64) -> String {
    format!("0x{x:x}")
}

fn mask(len: u32) -> u64 {
    if len >= 64 { u64::MAX } else { (1u64 << len) - 1 }
}

/// The Rust expression (u64) of a pin read through its runs from the arena `v` (Struct::gather).
fn gen_read(rs: &Runs) -> String {
    let mut terms: Vec<String> = Vec::new();
    if rs.ones_mask != 0 {
        terms.push(format!("{}u64", hx(rs.ones_mask)));
    }
    for r in rs.r.iter() {
        let (w, sh) = ((r.src >> 6) as usize, r.src & 63);
        let mut e = if sh == 0 { format!("v[{w}]") } else { format!("(v[{w}] >> {sh})") };
        if sh + r.len > 64 {
            e = format!("({e} | (v[{}] << {}))", w + 1, 64 - sh);
        }
        if r.len < 64 {
            e = format!("({e} & {})", hx(mask(r.len)));
        }
        if r.dst > 0 {
            e = format!("({e} << {})", r.dst);
        }
        terms.push(e);
    }
    if terms.is_empty() { "0u64".to_string() } else { terms.join(" | ") }
}

/// Statements writing the u64 variable `x` onto a pin's net bits (Struct::put_pin).
fn gen_write(rs: &Runs, x: &str, out: &mut Vec<String>) {
    for r in rs.w.iter() {
        let (w, sh) = ((r.src >> 6) as usize, r.src & 63);
        let m = mask(r.len);
        let bits = if r.dst >= 64 {
            "0u64".to_string()
        } else if r.dst > 0 {
            format!("(({x} >> {}) & {})", r.dst, hx(m))
        } else {
            format!("({x} & {})", hx(m))
        };
        out.push(format!("v[{w}] = (v[{w}] & {}) | ({bits} << {sh});", hx(!(m << sh))));
        if sh + r.len > 64 {
            let hi = 64 - sh;
            out.push(format!("v[{}] = (v[{}] & {}) | ({bits} >> {hi});", w + 1, w + 1, hx(!(m >> hi))));
        }
    }
}

/// The model of one instance chunk: its outputs (pin index -> expression over `p<pin>` locals)
/// as `run_model` computes them; statements for the locals it needs go to `pre`. Returns an
/// error text when the generator cannot express the model (the cell is then not generated).
fn gen_model(mk: &MKind, pre: &mut Vec<String>) -> Result<Vec<(PIdx, String)>, String> {
    let g = |i: PIdx| -> String { if i == NO_PIN { "0u64".into() } else { format!("p{i}") } };
    let mut o: Vec<(PIdx, String)> = Vec::new();
    let mut put = |i: PIdx, e: String| {
        if i != NO_PIN {
            o.retain(|(j, _)| *j != i);
            o.push((i, e));
        }
    };
    match mk {
        MKind::Gate { op, a, b, c, out } => {
            let (x, y, z) = (g(*a), g(*b), g(*c));
            put(*out, match op {
                GOp::Xor3 => format!("{x} ^ {y} ^ {z}"),
                GOp::Maj3 => format!("({x} & {y}) | ({x} & {z}) | ({y} & {z})"),
                GOp::Xor2 => format!("{x} ^ {y}"),
                GOp::Xnor2 => format!("!({x} ^ {y}) & 1"),
                GOp::Nand2 => format!("!({x} & {y}) & 1"),
                GOp::Nor2 => format!("!({x} | {y}) & 1"),
            });
        }
        MKind::Buf { inp, out } => put(*out, g(*inp)),
        MKind::Inv { inp, out } => put(*out, format!("!{} & 1", g(*inp))),
        MKind::Tilo { out } => put(*out, "0u64".into()),
        MKind::Tihi { out } => put(*out, "1u64".into()),
        MKind::MuxBus { sel, d, wo, out } => {
            pre.push(format!("let sh = ({} as u32).wrapping_mul({wo});", g(*sel)));
            put(*out, format!("if sh >= 64 {{ 0u64 }} else {{ ({} >> sh) & {} }}", g(*d), hx(mask(*wo))));
        }
        MKind::MuxEnt { sel, din, out } => {
            let n = din.len();
            let arms: Vec<String> = din.iter().enumerate().map(|(k, &i)| format!("{k} => {}", g(i))).collect();
            pre.push(format!("let s = {} as usize;", g(*sel)));
            put(*out, format!(
                "match s {{ {}, _ => return Err(format!(\"mux select {{s}} out of range ({n} entries)\")) }}",
                arms.join(", ")
            ));
        }
        MKind::Se2Diff { inp, enbl, outp, outn } => {
            let e = if *enbl == NO_PIN { "1u64".to_string() } else { g(*enbl) };
            pre.push(format!("let e = {e}; let iv = {};", g(*inp)));
            put(*outp, "if e != 0 { iv } else { 0 }".into());
            put(*outn, "if e != 0 { !iv & 1 } else { 1 }".into());
        }
        MKind::QpD { d, qp, qn } => {
            put(*qp, g(*d));
            if *qn != NO_PIN {
                put(*qn, format!("!{} & 1", g(*d)));
            }
        }
        MKind::QpIn { inp, qp, qn, qn_w } => {
            put(*qp, g(*inp));
            if *qn != NO_PIN {
                put(*qn, format!("!{} & {}", g(*inp), hx(mask(*qn_w))));
            }
        }
        MKind::ZeroOne { qp, qn } => {
            put(*qp, "0u64".into());
            put(*qn, "1u64".into());
        }
        MKind::Rec { bs, pins } => {
            for &i in pins {
                put(i, g(*bs));
            }
        }
        MKind::Dbuf { dp, dn, qp, qn } => {
            if *qp != NO_PIN {
                put(*qp, g(*dp));
            }
            if *qn != NO_PIN {
                put(*qn, g(*dn));
            }
        }
        MKind::DtctZero { d, zero } => put(*zero, format!("if {} == 0 {{ 1u64 }} else {{ 0u64 }}", g(*d))),
        MKind::Csa { a, b, c, enbl, inv, cin, sum, cry, n } => {
            if !(*n >= 1 && *n <= 63) {
                return Err(format!("csa width {n} outside 1..=63"));
            }
            let m = hx(mask(*n));
            pre.push(format!("let av = {}; let bv = {}; let mut cv = {};", g(*a), g(*b), g(*c)));
            if *enbl != NO_PIN {
                pre.push(format!("let e = {} != 0; cv = !(cv & if e {{ {m} }} else {{ 0 }}) & {m};", g(*enbl)));
            } else if *inv {
                pre.push(format!("cv = !cv & {m};"));
            }
            pre.push("let _ = &mut cv;".into());
            pre.push(format!("let s0 = av ^ bv ^ cv; let s1 = s0 | ((s0 >> {}) & 1) << {n};", n - 1));
            put(*sum, "s1".into());
            put(*cry, format!("((av & bv) | (av & cv) | (bv & cv)) << 1 | {cin}u64"));
        }
        MKind::Inc { a, ci, s, co, pn, n } => {
            let m = hx(mask(*n));
            pre.push(format!("let av = {}; let t = av.wrapping_add({});", g(*a), g(*ci)));
            put(*s, format!("t & {m}"));
            put(*co, format!("t >> {n}"));
            put(*pn, format!("if av != {m} {{ 1u64 }} else {{ 0u64 }}"));
        }
        MKind::Lut { ins, outs } => {
            let ix: Vec<String> = ins.iter().enumerate().map(|(j, i)| format!("({} << {j})", g(*i))).collect();
            pre.push(format!("let ix = {};", if ix.is_empty() { "0u64".to_string() } else { ix.join(" | ") }));
            for (o, t) in outs {
                put(*o, format!("({t}u64 >> ix) & 1"));
            }
        }
        MKind::Cla { a, b, ci, s, co, gt, pp, n } => {
            if !(*n >= 1 && *n <= 63) {
                return Err(format!("cla width {n} outside 1..=63"));
            }
            let m = hx(mask(*n));
            pre.push(format!(
                "let av = {}; let bv = {}; let t = av.wrapping_add(bv); let tt = t.wrapping_add({});",
                g(*a), g(*b), g(*ci)
            ));
            put(*s, format!("tt & {m}"));
            put(*co, format!("tt >> {n}"));
            put(*gt, format!("t >> {n}"));
            put(*pp, format!("if (av | bv) == {m} {{ 1u64 }} else {{ 0u64 }}"));
        }
    }
    Ok(o)
}

/// The statements of one instance chunk (plan `k`, index `i`) in the given phase:
/// 0 = register outputs, 1 = Moore child, 2 = the rest (model inline, or sub-cell / error).
fn gen_chunk(s: &Struct, k: usize, i: usize, phase: u8, out: &mut Vec<String>) -> Result<(), String> {
    let pl = &s.plans[k];
    let l = s.lay();
    match phase {
        0 => {
            let sk = pl.cell.seq_kind.as_ref().ok_or("a seq plan without its rule")?;
            let slot = l.seq_base[k] + i;
            let mut b = vec![format!("let q = cx.q({slot});")];
            let qp = sk.qp_pin();
            if qp != NO_PIN {
                gen_write(&pl.conns[qp as usize].runs[i], "q", &mut b);
            }
            let qp2 = sk.qp2_pin();
            if qp2 != NO_PIN {
                gen_write(&pl.conns[qp2 as usize].runs[i], "q", &mut b);
            }
            let qn = sk.qn_pin();
            if qn != NO_PIN {
                // SKind::qn_value: the regs banks mask to their width, the others to one bit
                let m = match sk {
                    super::models::SKind::Regs { qn_w, .. } => mask(*qn_w),
                    _ => 1,
                };
                b.push(format!("let qn = !q & {};", hx(m)));
                gen_write(&pl.conns[qn as usize].runs[i], "qn", &mut b);
            }
            out.push(format!("{{ // {}[{i}] register outputs\n        {}\n    }}", pl.name, b.join("\n        ")));
        }
        1 => out.push(format!("cx.moore(&mut v[..], {k}, {i})?; // {}[{i}]", pl.name)),
        _ => {
            let use_model = pl.cell.has_model && (s.use_models || !pl.cell.has_file);
            if use_model {
                let mk = pl.cell.mkind.as_ref().ok_or("a modelled cell without its program")?;
                let mut b: Vec<String> = Vec::new();
                for (pd, p) in pl.cell.pins.iter().enumerate() {
                    if p.dir == Dir::In {
                        b.push(format!("let p{pd}: u64 = {};", gen_read(&pl.conns[pd].runs[i])));
                    }
                }
                let mut pre = Vec::new();
                let outs = gen_model(mk, &mut pre)?;
                b.extend(pre);
                // every OUT pin is written (a model that does not set one writes 0, eval_plan_model)
                for (pd, p) in pl.cell.pins.iter().enumerate() {
                    if p.dir == Dir::Out {
                        let e = outs.iter().find(|(j, _)| *j as usize == pd).map_or("0u64".to_string(), |x| x.1.clone());
                        b.push(format!("let o{pd}: u64 = {e};"));
                    }
                }
                for (pd, p) in pl.cell.pins.iter().enumerate() {
                    if p.dir == Dir::Out {
                        gen_write(&pl.conns[pd].runs[i], &format!("o{pd}"), &mut b);
                    }
                }
                out.push(format!(
                    "#[allow(unused_variables, unused_mut)] {{ // {}[{i}] {}\n        {}\n    }}",
                    pl.name, pl.cell.name, b.join("\n        ")
                ));
            } else if pl.submaps.is_some() && pl.cell.sub.is_some() {
                out.push(format!("cx.sub(&mut v[..], {k}, {i})?; // {}[{i}] {}", pl.name, pl.cell.name));
            } else {
                out.push(format!(
                    "return Err(\"{}: {}: {} has neither a model nor a structural body\".to_string());",
                    s.name, pl.name, pl.cell.name
                ));
            }
        }
    }
    Ok(())
}

/// The generated source of one cell: `eval_<id>` and its parts of about `chunk` instance chunks.
fn gen_cell(s: &Struct, id: usize, chunk: usize) -> Result<String, String> {
    let mut blocks: Vec<String> = Vec::new();
    for (k, pl) in s.plans.iter().enumerate() {
        if pl.seq {
            for i in 0..pl.n {
                gen_chunk(s, k, i, 0, &mut blocks)?;
            }
        }
    }
    for (k, pl) in s.plans.iter().enumerate() {
        if pl.moore {
            for i in 0..pl.n {
                gen_chunk(s, k, i, 1, &mut blocks)?;
            }
        }
    }
    for (k, pl) in s.plans.iter().enumerate() {
        if !pl.seq && !pl.moore {
            for i in 0..pl.n {
                gen_chunk(s, k, i, 2, &mut blocks)?;
            }
        }
    }
    let nw = s.arena_words;
    let mut src = String::new();
    let mut parts = Vec::new();
    for (p, ch) in blocks.chunks(chunk.max(1)).enumerate() {
        let fname = format!("eval_{id}_{p}");
        let _ = write!(
            src,
            "#[inline(never)]\n#[allow(unused_mut)]\nfn {fname}(v: &mut [u64; {nw}], cx: &mut GenCtx) -> R<()> {{\n    {}\n    Ok(())\n}}\n\n",
            ch.join("\n    ")
        );
        parts.push(fname);
    }
    let _ = write!(
        src,
        "/// {}: {} instance chunks\nfn eval_{id}(v: &mut [u64], cx: &mut GenCtx) -> R<()> {{\n    let v: &mut [u64; {nw}] = v.try_into().expect(\"arena size\");\n{}    Ok(())\n}}\n\n",
        s.name,
        blocks.len(),
        parts.iter().map(|f| format!("    {f}(v, cx)?;\n")).collect::<String>()
    );
    Ok(src)
}

/// The settle checks of one cell (settle_half_impl's per-register pass) and its end-of-half
/// record, as `chk_<id>` / `rem_<id>` (split into parts of about `chunk` register chunks).
fn gen_settle(s: &Struct, id: usize, chunk: usize) -> String {
    let l = s.lay();
    let metas = s.metas();
    let mut chk: Vec<String> = Vec::new();
    let mut rem: Vec<String> = Vec::new();
    for (k, pl) in s.plans.iter().enumerate() {
        if !pl.seq {
            continue;
        }
        let m = &metas[k];
        for i in 0..pl.n {
            let slot = l.seq_base[k] + i;
            let rd = |pd: PIdx| gen_read(&pl.conns[pd as usize].runs[i]);
            let mut b: Vec<String> = Vec::new();
            if let Some(cp) = m.clr {
                b.push(format!("if ({}) != 0 && x.forced[{slot}] != Some(0) {{ x.forced[{slot}] = Some(0); ch = true; }}", rd(cp)));
            }
            if let Some((ip, vp)) = m.al {
                b.push(format!(
                    "{{ let iv = {}; if iv != 0 {{ let val = {}; if x.forced[{slot}] != Some(val) {{ x.forced[{slot}] = Some(val); ch = true; }} }} }}",
                    rd(ip), rd(vp)
                ));
            }
            if let (Some(nets), Some(cp)) = (&pl.clk, m.clkpd) {
                if let Some(netid) = nets.get(i).copied().flatten() {
                    if !s.mainclk.contains(&netid) && !s.midclk.contains(&netid) {
                        b.push(format!(
                            "if !x.loaded[{slot}] && x.cprev[{slot}] == Some(1) && ({}) == 0 {{ x.load({k}, {slot}); x.loaded[{slot}] = true; ch = true; }}",
                            rd(cp)
                        ));
                    }
                }
            }
            if !b.is_empty() {
                chk.push(format!("// {}[{i}]\n    {}", pl.name, b.join("\n    ")));
            }
            if let Some(cp) = m.clkpd {
                let vals: Vec<String> = pl.cell.pins.iter().enumerate()
                    .filter(|(_, p)| p.dir == Dir::In)
                    .map(|(pd, _)| format!("({pd}, {})", rd(pd as PIdx)))
                    .collect();
                rem.push(format!(
                    "// {}[{i}]\n    x.cprev[{slot}] = Some((({}) != 0) as i8);\n    x.dprev_put({slot}, {}, &[{}]);",
                    pl.name, rd(cp), pl.stride, vals.join(", ")
                ));
            }
        }
    }
    let nw = s.arena_words;
    let mut src = String::new();
    let mut cparts = Vec::new();
    for (p, ch) in chk.chunks(chunk.max(1)).enumerate() {
        let f = format!("chk_{id}_{p}");
        let _ = write!(src, "#[inline(never)]\nfn {f}(v: &[u64; {nw}], x: &mut SetCtx) -> bool {{\n    let mut ch = false;\n    {}\n    ch\n}}\n\n", ch.join("\n    "));
        cparts.push(f);
    }
    let mut rparts = Vec::new();
    for (p, ch) in rem.chunks(chunk.max(1)).enumerate() {
        let f = format!("rem_{id}_{p}");
        let _ = write!(src, "#[inline(never)]\nfn {f}(v: &[u64; {nw}], x: &mut SetCtx) {{\n    {}\n}}\n\n", ch.join("\n    "));
        rparts.push(f);
    }
    let _ = write!(
        src,
        "fn chk_{id}(v: &[u64], x: &mut SetCtx) -> bool {{\n    let v: &[u64; {nw}] = v.try_into().expect(\"arena size\");\n    let mut ch = false;\n{}    ch\n}}\n\n\
         #[allow(unused_variables)]\nfn rem_{id}(v: &[u64], x: &mut SetCtx) {{\n    let v: &[u64; {nw}] = v.try_into().expect(\"arena size\");\n{}}}\n\n",
        cparts.iter().map(|f| format!("    ch |= {f}(v, x);\n")).collect::<String>(),
        rparts.iter().map(|f| format!("    {f}(v, x);\n")).collect::<String>()
    );
    src
}

/// Every Struct reachable from these (each root first, then its bodies), one per (name, fingerprint).
pub fn all_structs(roots: &[Rc<Struct>]) -> Vec<Rc<Struct>> {
    let mut seen: HashSet<*const Struct> = HashSet::new();
    let mut out = Vec::new();
    fn walk(s: &Rc<Struct>, seen: &mut HashSet<*const Struct>, out: &mut Vec<Rc<Struct>>) {
        if !seen.insert(Rc::as_ptr(s)) {
            return;
        }
        out.push(s.clone());
        for pl in s.plans.iter() {
            if let Some(sub) = &pl.cell.sub {
                walk(sub, seen, out);
            }
        }
    }
    for r in roots {
        walk(r, &mut seen, &mut out);
    }
    out
}

/// The whole `generated.rs` for these roots and every body they use; returns (source, cells, skipped).
pub fn generate(roots: &[Rc<Struct>]) -> (String, usize, Vec<String>) {
    let mut table = Vec::new();
    let mut body = String::new();
    let mut skipped = Vec::new();
    let mut have: HashSet<(String, u64)> = HashSet::new();
    for s in all_structs(roots).iter() {
        let fp = fingerprint(s);
        if !have.insert((s.name.clone(), fp)) {
            continue;
        }
        let id = table.len();
        match gen_cell(s, id, 120) {
            Ok(src) => {
                body.push_str(&src);
                body.push_str(&gen_settle(s, id, 120));
                table.push(format!("    (\"{}\", {}, (eval_{id}, chk_{id}, rem_{id})),", s.name, hx(fp)));
            }
            Err(e) => skipped.push(format!("{}: {e}", s.name)),
        }
    }
    let n = table.len();
    let src = format!(
        "// GENERATED by archsim_gen (src/archsim/codegen.rs); do not edit.\n\
         // Regenerate: cargo run --release --bin archsim_gen (reads archsim_gen.txt), then rebuild.\n\
         #![allow(clippy::all, unused_parens, unused_variables, unused_mut)]\n\
         use super::sim::{{GenCtx, GenSet, SetCtx}};\n\
         use super::R;\n\n\
         /// (cell name, fingerprint of its compiled tables, generated evaluate)\n\
         pub(super) static TABLE: &[(&str, u64, GenSet)] = &[\n{}\n];\n\n{}",
        table.join("\n"),
        body
    );
    (src, n, skipped)
}

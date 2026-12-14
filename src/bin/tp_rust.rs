//! tp_rust — the timing/power driver of the Rust tpsim engine: the ArchTime interface,
//! REQUEST.json RESULT.json (CarrySave lib/tp_swift.py's export is the request;
//! docs/procedures/timing_power.md §3.1), the peer of Julia's archsim/tp_run.jl:
//!
//! ```text
//! tp_rust REQUEST.json RESULT.json [--summary SUM.yaml] [--netlist PATH] [--changes CHANGES.json]
//!
//! `--changes CHANGES.json` writes every net's power-up value and each net change (period, half,
//! net, ps), the format of CarrySave tools/tp_run.py `--net-changes` (tools/arch_run.py timed waveforms).
//! ```
//!
//! `--summary SUM.yaml` writes the compact YAML summary (mean energies by kind and mean power,
//! counts, worst setup/hold, latest output arrival). `--netlist PATH` checks F3 in-process
//! against this crate's own archsim — the functional reference in the same binary, the
//! advantage neither peer has: the request's f3 nets per period (clock nets are already
//! excluded from the export's f3 list, doc §2 rule 6); the power-up period's names print apart
//! (rule 6). Exits 1 on any difference. The engine never calls Python: a missing or stale
//! request errors with the Python export command that produces it.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use twoscmplt_lib::archsim::{hex_to_limbs, Struct};
use twoscmplt_lib::tpsim::sim::TpSim;
use twoscmplt_lib::tpsim::write::{write_changes, write_result, write_summary};
use twoscmplt_lib::tpsim::load_req;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: tp_rust REQUEST.json RESULT.json [--summary SUM.yaml] [--netlist PATH] [--changes CHANGES.json]");
        std::process::exit(2);
    }
    let mut summary_path: Option<String> = None;
    let mut netlist: Option<String> = None;
    let mut changes: Option<String> = None;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--summary" => {
                if i + 1 >= args.len() {
                    eprintln!("--summary needs a path");
                    std::process::exit(2);
                }
                summary_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--changes" => {
                if i + 1 >= args.len() {
                    eprintln!("--changes needs a path");
                    std::process::exit(2);
                }
                changes = Some(args[i + 1].clone());
                i += 2;
            }
            "--netlist" => {
                if i + 1 >= args.len() {
                    eprintln!("--netlist needs a path");
                    std::process::exit(2);
                }
                netlist = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                eprintln!("unknown option {other}");
                std::process::exit(2);
            }
        }
    }
    if let Err(e) = run(&args[1], &args[2], summary_path.as_deref(), netlist.as_deref(), changes.as_deref()) {
        eprintln!("tp_rust: {e}");
        std::process::exit(1);
    }
}

fn run(inp: &str, outp: &str, summary_path: Option<&str>, netlist: Option<&str>, changes: Option<&str>) -> Result<(), String> {
    let t_all = Instant::now();
    let req = load_req(Path::new(inp))?;
    let mut sim = TpSim::new(&req)?;
    sim.rec = changes.is_some();
    let load_secs = t_all.elapsed().as_secs_f64();
    let t1 = Instant::now();
    sim.run()?;
    let secs = t1.elapsed().as_secs_f64(); // the run loop only, as ArchTime's "seconds" times it
    write_result(Path::new(outp), &sim, secs).map_err(|e| format!("writing {outp}: {e}"))?;
    if let Some(cp) = changes {
        write_changes(Path::new(cp), &sim).map_err(|e| format!("writing {cp}: {e}"))?;
    }
    if let Some(sp) = summary_path {
        write_summary(Path::new(sp), &sim).map_err(|e| format!("writing {sp}: {e}"))?;
    }
    println!(
        "tp_rust: {} periods, outside {}, run {:.3} s, load+compile {:.3} s",
        req.periods.len(),
        sim.outside,
        secs,
        load_secs
    );
    if let Some(nl) = netlist {
        let nd = f3_check(&sim, nl)?;
        if nd != 0 {
            return Err(format!("F3: {nd} differences"));
        }
    }
    Ok(())
}

/// F3 in-process (as tp_run.jl's f3_check): this crate's archsim Struct as the functional
/// reference for the request's f3 nets; returns the difference count (the power-up period is
/// counted apart, rule 6). The stimulus per period is the request's half-B bus values, the
/// buses derived as tp_run.jl does: the input net names up to the last '[', deduped in order of
/// first appearance (the export's bus order, `buses = list(f.top.inputs)`).
fn f3_check(sim: &TpSim, netlist: &str) -> Result<i64, String> {
    let r = &sim.r;
    let s = Struct::new(netlist, true)?;
    let mut buses: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for &[net, ..] in &r.inputs {
        let nm = &r.net_names[net as usize];
        let b = nm[..nm.rfind('[').unwrap_or(nm.len())].to_string();
        if seen.insert(b.clone()) {
            buses.push(b);
        }
    }
    let saves: Vec<String> = r.f3.iter().map(|x| x.name.clone()).collect();
    let imap: HashMap<&str, usize> = s
        .inputs
        .iter()
        .enumerate()
        .map(|(i, nm)| (nm.as_str(), i))
        .collect();
    let mut seq: Vec<Vec<Vec<u64>>> = Vec::with_capacity(r.periods.len());
    for p in &r.periods {
        let mut vals: Vec<Vec<u64>> = vec![Vec::new(); s.inputs.len()];
        for (j, b) in buses.iter().enumerate() {
            let Some(&idx) = imap.get(b.as_str()) else {
                return Err(format!("{}: bus {b} is not an input", s.name));
            };
            vals[idx] = hex_to_limbs(&format!("{:x}", p.b[j]))?;
        }
        seq.push(vals);
    }
    let ref_rows = s.run_cycles(&seq, Some(&saves), None)?;
    let mut ndiff = 0i64;
    let mut pu: Vec<String> = Vec::new();
    for (k, row) in ref_rows.iter().enumerate() {
        for (xi, x) in r.f3.iter().enumerate() {
            let vtp = hex_to_limbs(&sim.f3[k][xi])?;
            let vref = hex_to_limbs(&row[xi])?;
            if vtp != vref {
                if k == 0 {
                    pu.push(x.name.clone());
                } else {
                    ndiff += 1;
                }
            }
        }
    }
    println!(
        "F3 (archsim in-process): {} differences{}",
        ndiff,
        if pu.is_empty() {
            String::new()
        } else {
            format!("; power-up period: {}", pu.join(", "))
        }
    );
    Ok(ndiff)
}
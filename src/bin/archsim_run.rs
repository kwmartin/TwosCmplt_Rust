//! archsim_run — the ArchSim-style CLI of the Rust port of CarrySave's `Struct`
//! (`lib/arch_netlist.py`), the peer of Swift's `Examples/ArchSim/main.swift` and Julia's
//! `archsim/run.jl`:
//!
//! ```text
//! archsim_run REQ.json OUT.txt   run one request: JSON in, net names + one hex line per period out
//! archsim_run --models           list the model names the port simulates
//! ```
//!
//! The request/response format follows ArchSimRun.swift exactly: `{"yml": path,
//! "use_models": bool, "mode": "cycles"|"steps", "save": [names]|null, "inputs": [{NET: hex},
//! ...]}` answered with line 1 the net names (sorted, or the requested ones) and then each
//! period's values as lowercase hex (Python `f"{x:x}"`, raw unsigned bit patterns). A future
//! CarrySave `lib/rust_struct.py` can compare Python against this binary the way
//! `swift_struct.py` / `julia_struct.py` compare their ports.

use std::collections::HashMap;
use std::io::Write;
use twoscmplt_lib::archsim::{hex_to_limbs, model_names, Struct};
use twoscmplt_lib::jsonmini::{self, J};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 2 && args[1] == "--models" {
        println!("{}", model_names().join(" "));
        return;
    }
    if args.len() != 3 {
        eprintln!("usage: archsim_run REQ.json OUT.txt   (or --models)");
        std::process::exit(2);
    }
    if let Err(e) = run(&args[1], &args[2]) {
        eprintln!("archsim_run: {e}");
        std::process::exit(1);
    }
}

fn io_err<E: std::fmt::Display>(what: &str, e: E) -> String {
    format!("{what}: {e}")
}

fn run(req_path: &str, out_path: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(req_path).map_err(|e| io_err(req_path, e))?;
    let j = jsonmini::parse(&text)?;
    let yml = j
        .get("yml")
        .and_then(|v| v.as_str())
        .ok_or("request without yml")?;
    let use_models = j.get("use_models").and_then(|v| v.as_bool()).unwrap_or(true);
    let steps = j.get("mode").and_then(|v| v.as_str()) == Some("steps");
    let s = Struct::new(yml, use_models)?;

    // The nets kept: `save` by name (an unknown net refused up front, as Swift's runRequest
    // does), or every net sorted by name when it is null — the response-header order.
    let nets: Vec<String> = match j.get("save") {
        None | Some(J::Null) => s.sorted_nets().into_iter().map(|(nm, _)| nm.to_string()).collect(),
        Some(J::Arr(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                let nm = it.as_str().ok_or("save entries must be strings")?;
                if s.width_of(nm).is_none() {
                    return Err(format!("{} has no net {nm}", s.name));
                }
                out.push(nm.to_string());
            }
            out
        }
        Some(_) => return Err("'save' must be a list of names or null".to_string()),
    };

    // The stimulus: one object per period, values hex of any width (deposited masked to each
    // net's width, negative values refused — exactly Swift's setInput)
    let periods = j
        .get("inputs")
        .and_then(|v| v.as_arr())
        .ok_or("request without inputs")?;
    let imap: HashMap<&str, usize> = s
        .inputs
        .iter()
        .enumerate()
        .map(|(i, nm)| (nm.as_str(), i))
        .collect();
    let mut seq: Vec<Vec<Vec<u64>>> = Vec::with_capacity(periods.len());
    for (k, per) in periods.iter().enumerate() {
        let pairs = match per {
            J::Obj(p) => p,
            _ => return Err(format!("period {k} is not an object")),
        };
        let mut vals: Vec<Vec<u64>> = vec![Vec::new(); s.inputs.len()];
        for (nm, hx) in pairs.iter() {
            let Some(&idx) = imap.get(nm.as_str()) else {
                return Err(format!("{}: {nm} is not an input", s.name));
            };
            let h = hx
                .as_str()
                .ok_or_else(|| format!("period {k}: input {nm} is not a string"))?;
            vals[idx] = hex_to_limbs(h).map_err(|e| format!("period {k}, input {nm}: {e}"))?;
        }
        seq.push(vals);
    }

    // Run and answer: the header line, then one row of hex values per period
    let rows = if steps {
        s.run_steps(&seq, Some(&nets))?
    } else {
        s.run_cycles(&seq, Some(&nets), None)?
    };
    let mut f = std::fs::File::create(out_path).map_err(|e| io_err(out_path, e))?;
    writeln!(f, "{}", nets.join(" "))
        .map_err(|e| io_err("writing the response", e))?;
    for row in rows.iter() {
        writeln!(f, "{}", row.join(" "))
            .map_err(|e| io_err("writing the response", e))?;
    }
    f.flush().map_err(|e| io_err("flushing the response", e))?;
    if std::env::var_os("ARCHSIM_STATS").is_some() {
        // the same line as Swift's ArchSim with ARCHSIM_STATS=1
        let (ne, ns, nh) = Struct::stats();
        eprintln!(
            "evaluations per period {:.1} (all levels), sub-cell steps {} of which {} from the result cache ({:.1} %)",
            ne as f64 / seq.len().max(1) as f64,
            ns,
            nh,
            100.0 * nh as f64 / ns.max(1) as f64
        );
    }
    Ok(())
}
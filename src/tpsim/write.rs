//! tpsim::write — the result writer and the compact YAML summary (TpJulia.jl `write_result`,
//! lines 866-897, and `write_summary`, lines 904-959). The result JSON carries exactly the keys
//! ArchTime's does, so lib/tp_swift.py's run() reconstruction and tools/tp_jl_check.py /
//! tools/tp_rs_check.py read it unchanged. Floats: NaN -> `NaN`, Infinity -> `Infinity`
//! literals (Python's json reads them); integer-valued floats print with a `.0`, as Julia's
//! `string(x)` does.

use super::sim::TpSim;
use std::path::Path;

fn num(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".to_string() } else { "-Infinity".to_string() };
    }
    let s = format!("{}", x);
    if s.contains('.') {
        s
    } else {
        format!("{s}.0")
    }
}

/// The result JSON (TpJulia.jl `write_result`): seconds (the run loop only), outside, the five
/// energy totals, the six counts, byCell (touched symbols, in first-appearance order), the
/// per-leaf 4-part energies (-1 for the bench-inputs node), the worst setup/hold per flop, the
/// latest output arrival per output, the per-period latest arrival, and the F3 hex rows (one
/// per period, INCLUDING the power-up row 0).
pub fn write_result(path: &Path, sim: &TpSim, secs: f64) -> std::io::Result<()> {
    let mut s = String::new();
    s.push_str(&format!("{{\"seconds\": {}, \"outside\": {},\n", num(secs), sim.outside));
    s.push_str(&format!(
        "\"e\": {{\"inputs\": {}, \"gates\": {}, \"flops\": {}, \"flop_nets\": {}, \"leakage\": {}}},\n",
        num(sim.e_inputs),
        num(sim.e_gates),
        num(sim.e_flops),
        num(sim.e_flop_nets),
        num(sim.e_leak)
    ));
    s.push_str(&format!(
        "\"n\": {{\"transitions\": {}, \"grouped\": {}, \"fallback\": {}, \"glitches\": {}, \"onehot_held\": {}, \"onehot_merged\": {}}},\n",
        sim.n_trans, sim.n_grouped, sim.n_fallback, sim.n_glitch, sim.n_held, sim.n_merged
    ));
    let cells: Vec<String> = sim
        .syms
        .iter()
        .enumerate()
        .filter(|(i, _)| sim.cell_touched[*i])
        .map(|(i, sym)| format!("\"{sym}\": {}", num(sim.by_cell[i])))
        .collect();
    s.push_str(&format!("\"byCell\": {{{}}},\n", cells.join(", ")));
    let rows: Vec<String> = (0..=sim.n_leaves)
        .filter(|&li| sim.leaf_touched[li])
        .map(|li| {
            let idx = if li == sim.n_leaves { -1 } else { li as i64 };
            let parts: Vec<String> = (0..4).map(|k| num(sim.leaf_e[4 * li + k])).collect();
            format!("[{idx}, [{}]]", parts.join(", "))
        })
        .collect();
    s.push_str(&format!("\"leaf\": [{}],\n", rows.join(",\n")));
    for (name, recs) in [("setup", &sim.setup), ("hold", &sim.hold)] {
        let items: Vec<String> = recs
            .iter()
            .enumerate()
            .filter_map(|(li, rec)| {
                rec.as_ref()
                    .map(|(slack, period, pin)| format!("[{li}, {}, {period}, {pin}]", num(*slack)))
            })
            .collect();
        s.push_str(&format!("\"{name}\": [{}],\n", items.join(", ")));
    }
    let late: Vec<String> = sim
        .r
        .outputs
        .iter()
        .enumerate()
        .map(|(j, &n)| format!("[{n}, {}, {}]", num(sim.late[j].0), sim.late[j].1))
        .collect();
    s.push_str(&format!("\"late\": [{}],\n", late.join(", ")));
    let t_rows: Vec<String> = sim.t_rows.iter().map(|&x| num(x)).collect();
    s.push_str(&format!("\"tRows\": [{}],\n", t_rows.join(", ")));
    let f3rows: Vec<String> = sim
        .f3
        .iter()
        .map(|row| {
            let cells: Vec<String> = row.iter().map(|hx| format!("\"{hx}\"")).collect();
            format!("[{}]", cells.join(", "))
        })
        .collect();
    s.push_str(&format!("\"f3\": [{}]", f3rows.join(",\n")));
    s.push('}');
    std::fs::write(path, s)
}

/// The compact YAML summary (TpJulia.jl `write_summary`): mean energies by kind and mean power
/// as tools/tp_run.py's power.yaml (uW = mean fJ / T_PER * 1e3), the counts, the worst
/// setup/hold slack and the latest output arrival. The critical path is NOT in it: the export
/// carries no via/path data (that stays in Python's tp_sta.path / timing.yaml). Hand-written
/// YAML, strings quoted (net names contain brackets).
pub fn write_summary(path: &Path, sim: &TpSim) -> std::io::Result<()> {
    let r = &sim.r;
    let m = r.periods.len() as f64 - 1.0; // periods charged (power-up not charged)
    let tot = sim.e_inputs + sim.e_gates + sim.e_flops + sim.e_flop_nets + sim.e_leak;
    let mut s = String::new();
    s.push_str(&format!("periods_charged: {}\n", r.periods.len() - 1));
    s.push_str(&format!("per_ps: {}\n", num(r.per)));
    s.push_str("mean_energy_fJ:\n");
    for (k, v) in [
        ("inputs", sim.e_inputs),
        ("gates", sim.e_gates),
        ("flops", sim.e_flops),
        ("flop_nets", sim.e_flop_nets),
        ("leakage", sim.e_leak),
        ("total", tot),
    ] {
        s.push_str(&format!("  {k}: {}\n", num(v / m)));
    }
    s.push_str(&format!("mean_power_uW: {}\n", num(tot / m / r.per * 1e3)));
    s.push_str(&format!("outside: {}\n", sim.outside));
    s.push_str("counts:\n");
    s.push_str(&format!("  transitions: {}\n", sim.n_trans));
    s.push_str(&format!("  grouped: {}\n", sim.n_grouped));
    s.push_str(&format!("  fallback: {}\n", sim.n_fallback));
    s.push_str(&format!("  glitches: {}\n", sim.n_glitch));
    s.push_str(&format!("  onehot_held: {}\n", sim.n_held));
    s.push_str(&format!("  onehot_merged: {}\n", sim.n_merged));
    for (which, recs) in [("worst_setup", &sim.setup), ("worst_hold", &sim.hold)] {
        let mut best: Option<(usize, (f64, i64, usize))> = None;
        for (i, rec) in recs.iter().enumerate() {
            if let Some(rec) = rec {
                if best.is_none() || rec.0 < best.unwrap().1 .0 {
                    best = Some((i, *rec));
                }
            }
        }
        match best {
            None => s.push_str(&format!("{which}: null\n")),
            Some((li, (slack, period, pin))) => {
                s.push_str(&format!("{which}:\n"));
                s.push_str(&format!("  flop: \"{}\"\n", r.leaves[li].name));
                s.push_str(&format!("  slack_ps: {}\n", num(slack)));
                s.push_str(&format!("  period: {period}\n"));
                s.push_str(&format!("  pin: \"{}\"\n", r.flops[r.leaves[li].tidx].data_names[pin]));
            }
        }
    }
    let mut jmax = 0usize;
    let mut tmax = f64::NEG_INFINITY;
    for j in 0..r.outputs.len() {
        if sim.late[j].1 >= 0 && sim.late[j].0 > tmax {
            tmax = sim.late[j].0;
            jmax = j;
        }
    }
    if jmax == 0 {
        s.push_str("latest_output: null\n");
    } else {
        s.push_str("latest_output:\n");
        s.push_str(&format!("  net: \"{}\"\n", r.net_names[r.outputs[jmax] as usize]));
        s.push_str(&format!("  ps: {}\n", num(tmax)));
        s.push_str(&format!("  period: {}\n", sim.late[jmax].1));
    }
    std::fs::write(path, s)
}
fn jstr(x: &str) -> String {
    let mut s = String::from("\"");
    for c in x.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s.push('"');
    s
}

/// `--changes`: every net's value after power-up and each net change, in the format of
/// CarrySave tools/tp_run.py `--net-changes` (python_loop): {per, init: {net: value},
/// events: [[period, half, net, ps in the period], ...]}, net by name.
pub fn write_changes(path: &Path, sim: &TpSim) -> std::io::Result<()> {
    let names: Vec<String> = sim.r.net_names.iter().map(|n| jstr(n)).collect();
    let mut s = format!("{{\"per\": {}, \"init\": {{", num(sim.per));
    let init: Vec<String> = sim.ch_init.iter().enumerate().map(|(n, v)| format!("{}: {}", names[n], v)).collect();
    s.push_str(&init.join(", "));
    s.push_str("},\n\"events\": [");
    let ev: Vec<String> = sim
        .ch_ev
        .iter()
        .map(|&(k, h, n, t)| format!("[{}, {}, {}, {}]", k, h, names[n as usize], num(t)))
        .collect();
    s.push_str(&ev.join(",\n"));
    s.push_str("]}\n");
    std::fs::write(path, s)
}

//! tpsim — the Rust timing and power simulation of the structural SimLib netlists: the peer of
//! Swift's ArchTime (`TwosCmplt Examples/ArchTime/main.swift`) and Julia's TpJulia
//! (`julia/TwosCmpltLib/archsim/src/TpJulia.jl`), a hand transliteration of CarrySave
//! `lib/tp_sim.py`'s `TimedSim.step` arithmetic in the same order (the discipline of
//! docs/procedures/timing_power.md §3.1/§3.3). Like its peers it is a simulation ENGINE ONLY:
//! Python builds the flat graph (`lib/tp_netlist.Flat`), the cell data (`lib/tp_cells`) and the
//! STA windows (`lib/tp_sta`) and exports them to `out/tp/<cell>/archtime_in.json` (the
//! ArchTime interface, `lib/tp_swift.py`'s export()); this module parses that request, runs the
//! periods and writes the result — it never calls Python and reads no netlist.
//!
//! A period is two halves, as `Struct.step` evaluates it: A after the falling CLK edge (t = 0),
//! B after the rising edge (PER/2). In each half the leaves are taken in topological order:
//! bench input changes cost ½VDD²·C_L; a gate takes its changed inputs in time order, changes
//! within tau forming one transition, the table's capacitance/energy at the output loads, each
//! switching output landing at the transition's first change + its delay; a flip-flop loads on
//! its clock's fall from the half before (an active clear / async load forcing at the edge),
//! setup and hold against the capture edge; leakage per state. Times in ps from the period's
//! start, energies in fJ. JSON null = NaN throughout (the export's `_nonan` convention); the
//! result JSON writes NaN and Infinity as literals, as ArchTime's does (Python's json reads
//! them). Data indices are 0-based as exported.
//!
//! The F3 check (`--netlist PATH`) runs against this crate's own `archsim` in-process — the
//! advantage neither peer has: the functional reference is in the same binary.
//!
//! ```text
//! tp_rust REQUEST.json RESULT.json [--summary SUM.yaml] [--netlist PATH] [--changes CHANGES.json]
//! ```

pub mod sim;
pub mod write;

use crate::archsim::R;
use crate::jsonmini::{self, J};
use std::path::Path;

/// One gate-table transition: the state key `old << nin | new`, the switching output indices,
/// the shared delay table (empty iff no output switches), the per-output delay tables (None =
/// use the shared one at the largest switching output's load) and the capacitance per load.
#[derive(Clone, Debug)]
pub struct GateTrans {
    pub key: i64,
    pub sw: Vec<u32>,
    pub dly: Vec<f64>,
    pub dly_out: Vec<Option<Vec<f64>>>,
    pub c: Vec<f64>,
}

/// A gate type: the truth table over every input state (bit i = input i in gate_table order,
/// -1 = undefined), leakage per state, the transitions, tau, the one-hot select pins and each
/// input's rank in name order (changes sort by (time, rank), as Python's tuples).
#[derive(Clone, Debug)]
pub struct GateType {
    pub name: String,
    pub nin: u32,
    pub nout: u32,
    pub loads: Vec<f64>,
    pub truth: Vec<i64>,
    pub leak: Vec<f64>,
    pub tau: f64,
    pub one_hot: Vec<u32>,
    pub rank: Vec<u32>,
    pub trans: Vec<GateTrans>,
}

/// A flip-flop type: the next-state kind (0 = d, 1 = toggle, 2 = load_enable, 3 = jk, 4 = load_toggle), the pin indices
/// (-1 = absent), the energies, hold, the data pins with their setup limits per edge.
#[derive(Clone, Debug)]
pub struct FFType {
    pub name: String,
    pub next: u8,
    pub p_d: i64,
    pub p_t: i64,
    pub p_l: i64,
    pub p_j: i64,
    pub p_k: i64,
    pub ck: i64,
    pub clr: i64,
    pub al_en: i64,
    pub al_val: i64,
    pub init_pin: i64,
    pub init_val: i64,
    pub gated: bool,
    pub c_state: f64,
    pub c_clkb: f64,
    pub leak: f64,
    pub hold: f64,
    pub data: Vec<u32>,
    pub data_names: Vec<String>,
    pub setup: Vec<[f64; 2]>, // per data pin: [rise, fall] ps
}

/// One leaf (a gate or a flip-flop instance of the flat graph): its type, input/output net ids,
/// the flop polarity (QP = 1), clock-to-Q per output and edge (NaN = none), the output loads
/// (flops: none) and the mean output load.
#[derive(Clone, Debug)]
pub struct Leaf {
    pub name: String,
    pub flop: bool,
    pub tidx: usize,
    pub ins: Vec<u32>,
    pub outs: Vec<u32>,
    pub pol: Vec<i64>,
    pub tcq: Vec<[f64; 2]>,
    pub cl: Vec<f64>,
    pub mean_cl: f64,
    pub sym: String,
}

/// One period: the half-A bus values (after `TimedSim._held`, as exported), the half-B bus
/// values, the change time per bus (NaN = none) and the STA window indices (-1 = none, as in
/// the power-up period).
#[derive(Clone, Debug)]
pub struct PeriodInput {
    pub a: Vec<Vec<u64>>, // per bus: 64-bit words, the lowest first (a bus may have any width)
    pub b: Vec<Vec<u64>>,
    pub t: Vec<f64>,
    pub sa: i64,
    pub sb: i64,
}

/// One STA window: the earliest and latest arrival per net (NaN = unconstrained).
#[derive(Clone, Debug)]
pub struct StaRow {
    pub early: Vec<f64>,
    pub late: Vec<f64>,
}

/// An F3 net: a bus-level name and its bit net ids (clock nets are already excluded by the
/// export, timing_power.md §2 rule 6).
#[derive(Clone, Debug)]
pub struct F3Net {
    pub name: String,
    pub nets: Vec<u32>,
}

/// The whole request (`archtime_in.json`).
#[derive(Clone, Debug)]
pub struct Req {
    pub per: f64,
    pub hv2: f64,
    pub n_nets: usize,
    pub net_names: Vec<String>,
    pub load: Vec<f64>,
    pub consts: Vec<(u32, i64)>,
    pub inputs: Vec<[u32; 4]>, // [net id, bus index, bit index, is clock]
    pub n_buses: usize,
    pub gates: Vec<GateType>,
    pub flops: Vec<FFType>,
    pub leaves: Vec<Leaf>,
    pub outputs: Vec<u32>,
    pub periods: Vec<PeriodInput>,
    pub sta: Vec<StaRow>,
    pub f3: Vec<F3Net>,
}

// ---- the loader ------------------------------------------------------------------------------

fn f64v(x: &J) -> f64 {
    match x {
        J::Null => f64::NAN,
        J::Float(v) => *v,
        J::Int(v) => *v as f64,
        J::Str(s) => s.parse().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

fn i64v(x: &J) -> i64 {
    match x {
        J::Int(v) => *v,
        J::Float(v) => *v as i64,
        J::Str(s) => s.parse().unwrap_or(0),
        _ => 0,
    }
}

/// The bus values (`periods[].a/.b`): hex text, one per bus.
fn hexvec(x: Option<&J>) -> R<Vec<Vec<u64>>> {
    x.and_then(|v| v.as_arr())
        .ok_or_else(|| "period: a or b is not a list".to_string())?
        .iter()
        .map(|v| match v {
            J::Str(s) => crate::archsim::hex_to_limbs(s),
            _ => Err("period: an input value is not hex text (made by an older lib/tp_swift.py)".to_string()),
        })
        .collect()
}

fn fvec(x: &J) -> Vec<f64> {
    x.as_arr().map(|a| a.iter().map(f64v).collect()).unwrap_or_default()
}

fn ivec(x: &J) -> Vec<u32> {
    x.as_arr().map(|a| a.iter().map(|v| i64v(v) as u32).collect()).unwrap_or_default()
}

fn load_gate(g: &J) -> R<GateType> {
    let get = |k: &str| g.get(k).ok_or_else(|| format!("a gate type without `{k}`"));
    let mut trans = Vec::new();
    for t in get("trans").and_then(|v| v.as_arr().ok_or_else(|| "trans is not a list".to_string()))? {
        let dly_out: Vec<Option<Vec<f64>>> = match t.get("dlyOut") {
            Some(J::Arr(xs)) => xs
                .iter()
                .map(|x| match x {
                    J::Null => Ok(None),
                    J::Arr(vals) => Ok(Some(fvec_vals(vals))),
                    _ => Err(format!("a dlyOut entry is neither null nor a list: {:?}", x)),
                })
                .collect::<R<Vec<_>>>()?,
            _ => Vec::new(),
        };
        trans.push(GateTrans {
            key: i64v(t.get("key").unwrap_or(&J::Null)),
            sw: ivec(t.get("sw").unwrap_or(&J::Null)),
            dly: fvec(t.get("dly").unwrap_or(&J::Null)),
            dly_out,
            c: fvec(t.get("c").unwrap_or(&J::Null)),
        });
    }
    Ok(GateType {
        name: get("name").and_then(|v| v.as_str().ok_or_else(|| "name is not a string".to_string()))?.to_string(),
        nin: i64v(get("nin")?) as u32,
        nout: i64v(get("nout")?) as u32,
        loads: fvec(get("loads")?),
        truth: get("truth")
            .and_then(|v| v.as_arr().ok_or_else(|| "truth is not a list".to_string()))?
            .iter()
            .map(i64v)
            .collect(),
        leak: fvec(get("leak")?),
        tau: f64v(get("tau")?),
        one_hot: ivec(get("oneHot")?),
        rank: ivec(get("rank")?),
        trans,
    })
}

fn fvec_vals(a: &[J]) -> Vec<f64> {
    a.iter().map(f64v).collect()
}

fn load_flop(f: &J) -> R<FFType> {
    let get = |k: &str| f.get(k).ok_or_else(|| format!("a flip-flop type without `{k}`"));
    let setup = get("setup")
        .and_then(|v| v.as_arr().ok_or_else(|| "setup is not a list".to_string()))?
        .iter()
        .map(|r| {
            let v = r.as_arr().ok_or_else(|| "a setup row is not a list".to_string())?;
            if v.len() != 2 {
                return Err("a setup row is not a pair".to_string());
            }
            Ok([f64v(&v[0]), f64v(&v[1])])
        })
        .collect::<R<Vec<[f64; 2]>>>()?;
    Ok(FFType {
        name: get("name").and_then(|v| v.as_str().ok_or_else(|| "name is not a string".to_string()))?.to_string(),
        next: i64v(get("next")?) as u8,
        p_d: i64v(get("pD")?),
        p_t: i64v(get("pT")?),
        p_l: i64v(get("pL")?),
        p_j: i64v(get("pJ")?),
        p_k: i64v(get("pK")?),
        ck: i64v(get("ck")?),
        clr: i64v(get("clr")?),
        al_en: i64v(get("alEn")?),
        al_val: i64v(get("alVal")?),
        init_pin: i64v(get("initPin")?),
        init_val: i64v(get("initVal")?),
        gated: get("gated").and_then(|v| v.as_bool().ok_or_else(|| "gated is not a bool".to_string()))?,
        c_state: f64v(get("cState")?),
        c_clkb: f64v(get("cClkb")?),
        leak: f64v(get("leak")?),
        hold: f64v(get("hold")?),
        data: ivec(get("data")?),
        data_names: get("dataNames")
            .and_then(|v| v.as_arr().ok_or_else(|| "dataNames is not a list".to_string()))?
            .iter()
            .filter_map(|x| x.as_str())
            .map(str::to_string)
            .collect(),
        setup,
    })
}

fn load_leaf(l: &J) -> R<Leaf> {
    let get = |k: &str| l.get(k).ok_or_else(|| format!("a leaf without `{k}`"));
    Ok(Leaf {
        name: get("name").and_then(|v| v.as_str().ok_or_else(|| "name is not a string".to_string()))?.to_string(),
        flop: get("flop").and_then(|v| v.as_bool().ok_or_else(|| "flop is not a bool".to_string()))?,
        tidx: i64v(get("type")?) as usize,
        ins: ivec(get("ins")?),
        outs: ivec(get("outs")?),
        pol: get("pol")
            .and_then(|v| v.as_arr().ok_or_else(|| "pol is not a list".to_string()))?
            .iter()
            .map(i64v)
            .collect(),
        tcq: get("tcq")
            .and_then(|v| v.as_arr().ok_or_else(|| "tcq is not a list".to_string()))?
            .iter()
            .map(|r| {
                let v = r.as_arr().ok_or_else(|| "a tcq row is not a list".to_string())?;
                if v.len() != 2 {
                    return Err("a tcq row is not a pair".to_string());
                }
                Ok([f64v(&v[0]), f64v(&v[1])])
            })
            .collect::<R<Vec<[f64; 2]>>>()?,
        cl: fvec(get("cl")?),
        mean_cl: f64v(get("meanCl")?),
        sym: get("sym").and_then(|v| v.as_str().ok_or_else(|| "sym is not a string".to_string()))?.to_string(),
    })
}

/// Load an `archtime_in.json` (the request ArchTime, TpJulia and now this engine read).
pub fn load_req(path: &Path) -> R<Req> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let d = jsonmini::parse(&text)?;
    let need = |k: &str| d.get(k).ok_or_else(|| format!("the request has no `{k}`"));
    let gates = need("gates")
        .and_then(|v| v.as_arr().ok_or_else(|| "gates is not a list".to_string()))?
        .iter()
        .map(load_gate)
        .collect::<R<Vec<_>>>()?;
    let flops = need("flops")
        .and_then(|v| v.as_arr().ok_or_else(|| "flops is not a list".to_string()))?
        .iter()
        .map(load_flop)
        .collect::<R<Vec<_>>>()?;
    let leaves = need("leaves")
        .and_then(|v| v.as_arr().ok_or_else(|| "leaves is not a list".to_string()))?
        .iter()
        .map(load_leaf)
        .collect::<R<Vec<_>>>()?;
    let periods = need("periods")
        .and_then(|v| v.as_arr().ok_or_else(|| "periods is not a list".to_string()))?
        .iter()
        .map(|p| {
            Ok(PeriodInput {
                a: hexvec(p.get("a"))?,
                b: hexvec(p.get("b"))?,
                t: p.get("t").map(fvec).unwrap_or_default(),
                sa: p.get("sa").map(i64v).unwrap_or(-1),
                sb: p.get("sb").map(i64v).unwrap_or(-1),
            })
        })
        .collect::<R<Vec<PeriodInput>>>()?;
    let sta = need("sta")
        .and_then(|v| v.as_arr().ok_or_else(|| "sta is not a list".to_string()))?
        .iter()
        .map(|r| {
            let v = r.as_arr().ok_or_else(|| "a sta row is not a pair".to_string())?;
            if v.len() != 2 {
                return Err("a sta row is not a pair".to_string());
            }
            Ok(StaRow { early: fvec(&v[0]), late: fvec(&v[1]) })
        })
        .collect::<R<Vec<StaRow>>>()?;
    let f3 = need("f3")
        .and_then(|v| v.as_arr().ok_or_else(|| "f3 is not a list".to_string()))?
        .iter()
        .map(|x| {
            Ok(F3Net {
                name: x.get("name").and_then(|v| v.as_str()).unwrap_or("?").to_string(),
                nets: x.get("nets").map(ivec).unwrap_or_default(),
            })
        })
        .collect::<R<Vec<F3Net>>>()?;
    Ok(Req {
        per: f64v(need("per")?),
        hv2: f64v(need("hv2")?),
        n_nets: i64v(need("nNets")?) as usize,
        net_names: need("netNames")
            .and_then(|v| v.as_arr().ok_or_else(|| "netNames is not a list".to_string()))?
            .iter()
            .filter_map(|x| x.as_str())
            .map(str::to_string)
            .collect(),
        load: fvec(need("load")?),
        consts: need("const")
            .and_then(|v| v.as_arr().ok_or_else(|| "const is not a list".to_string()))?
            .iter()
            .filter_map(|c| {
                let v = c.as_arr()?;
                if v.len() != 2 {
                    return None;
                }
                Some((i64v(&v[0]) as u32, i64v(&v[1])))
            })
            .collect(),
        inputs: need("inputs")
            .and_then(|v| v.as_arr().ok_or_else(|| "inputs is not a list".to_string()))?
            .iter()
            .filter_map(|x| {
                let v = x.as_arr()?;
                if v.len() != 4 {
                    return None;
                }
                Some([
                    i64v(&v[0]) as u32,
                    i64v(&v[1]) as u32,
                    i64v(&v[2]) as u32,
                    i64v(&v[3]) as u32,
                ])
            })
            .collect(),
        n_buses: i64v(need("nBuses")?) as usize,
        gates,
        flops,
        leaves,
        outputs: ivec(need("outputs")?),
        periods,
        sta,
        f3,
    })
}

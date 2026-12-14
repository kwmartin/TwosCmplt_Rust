//! tpsim::sim — the compiled gate table and the period loop: a hand transliteration of
//! TpJulia.jl's `GateC`/`compile_gate`/`atLoad` (lines 154-239) and `TpSim`/`half!`/`flopHalf!`/
//! `endHalf!`/`f3Row!`/`run!` (lines 241-850), which are themselves hand ports of CarrySave
//! `lib/tp_sim.py`'s `TimedSim` (the discipline of docs/procedures/timing_power.md §3.1/§3.3:
//! the same arithmetic, in the same order).
//!
//! Julia is 1-based, the data indices 0-based; this port is 0-based throughout. Every Julia
//! `sim.x[n+1]` reads Rust `self.x[n]`; Julia leaf li (1-based) is Rust leaf li-1; Julia's
//! `lInOff[li]` is Rust's `l_in_off[li-1] + 1`.
//!
//! Borrow discipline (the one place Rust differs structurally from the peers): `l_ins` is never
//! written after `TpSim::new`, but the borrow checker cannot know that, so each leaf's input net
//! list is copied into a local `[u32; 64]` array inside the methods that need it while mutating;
//! the shared helpers (`set_t`, `add_leaf`, `gate_out`, `set_flop_outs`, `put`, `state_of`) are
//! free functions taking the field slices they touch, and the whole-`self` reads
//! (`energy_parts`, `delay`, `flop_q`, `in_t`, `set_inputs`) stay methods. Mutations inside a
//! leaf's scope are disjoint field writes, never `&mut self` method calls while a borrow of
//! `self.gates[i]` is alive.

use super::{FFType, GateType, Req};
use crate::archsim::R;
use std::collections::HashMap;

/// Per-leaf energy parts: internal, switching (load nets), leakage, clock (flip-flop C_CLKB).
pub const IN: usize = 0;
pub const SW: usize = 1;
pub const LK: usize = 2;
pub const CK: usize = 3;

// ============================== compiled gate ==============================

/// A gate type compiled for the period loop (TpJulia.jl `GateC`, lines 156-173): the truth table
/// and leakage per state, the transitions indexed by `(old << nin) | new` (dense for nin <= 8,
/// sparse above), and the capacitance/delay tables flattened per transition x load.
#[derive(Clone, Debug)]
pub struct GateC {
    pub name: String,
    pub nin: u32,
    pub nout: u32,
    pub n_l: usize,
    pub tau: f64,
    pub oh_mask: u64,
    pub has_oh: bool,
    pub truth: Vec<i64>,
    pub leak: Vec<f64>,
    pub rank: Vec<u32>,
    pub loads: Vec<f64>,
    /// nin <= 8: transition index by `(old << nin) | new`, -1 = none.
    pub dense: Option<Vec<i64>>,
    /// nin > 8: the same.
    pub sparse: HashMap<u64, i64>,
    /// nT * nL capacitances, fF.
    pub c: Vec<f64>,
    /// nT * nL delays, ps (NaN where the transition has none — no switching output).
    pub dly: Vec<f64>,
    /// nT + 1 cumulative switching-output counts; transition k uses sw_f[sw_off[k]..sw_off[k+1]].
    pub sw_off: Vec<usize>,
    pub sw_f: Vec<u32>,
    /// nT * nout: `k * nout + o` -> start in own_f, or -1 = use the shared dly at the largest
    /// switching output's load (tp_cells.py's conservative rule).
    pub own_off: Vec<i64>,
    pub own_f: Vec<f64>,
}

/// TpJulia.jl `compile_gate` (lines 175-216): flatten the transitions into the dense/sparse
/// lookup and the per-transition x load tables, refusing a table that does not have one value
/// per load (MissingData, as the peers do).
pub fn compile_gate(g: &GateType) -> R<GateC> {
    let n_l = g.loads.len();
    let n_t = g.trans.len();
    let mut dense = if g.nin <= 8 {
        Some(vec![-1i64; 1usize << (2 * g.nin)])
    } else {
        None
    };
    let mut sparse: HashMap<u64, i64> = HashMap::new();
    let mut c = vec![f64::NAN; n_t * n_l];
    let mut dly = vec![f64::NAN; n_t * n_l];
    let mut sw_off = vec![0usize; n_t + 1];
    let mut sw_f: Vec<u32> = Vec::new();
    let mut own_off = vec![-1i64; n_t * g.nout as usize];
    let mut own_f: Vec<f64> = Vec::new();
    for (k, t) in g.trans.iter().enumerate() {
        let ki = k as i64;
        let key = t.key as u64;
        match &mut dense {
            Some(d) => {
                let idx = key as usize;
                if idx >= d.len() {
                    return Err(format!(
                        "MissingData: {}: transition key {key} out of the dense table (nin {})",
                        g.name, g.nin
                    ));
                }
                d[idx] = ki;
            }
            None => {
                sparse.insert(key, ki);
            }
        }
        if t.c.len() != n_l || (!t.dly.is_empty() && t.dly.len() != n_l) {
            return Err(format!(
                "MissingData: {}: a transition's c_fF or dly_ps does not have one value per load",
                g.name
            ));
        }
        for i in 0..n_l {
            c[k * n_l + i] = t.c[i];
            if i < t.dly.len() {
                dly[k * n_l + i] = t.dly[i];
            }
        }
        for &o in &t.sw {
            sw_f.push(o);
        }
        sw_off[k + 1] = sw_f.len();
        for (oi, x) in t.dly_out.iter().enumerate() {
            if let Some(vals) = x {
                if vals.is_empty() {
                    continue;
                }
                if vals.len() != n_l {
                    return Err(format!(
                        "MissingData: {}: a dly_out_ps does not have one value per load",
                        g.name
                    ));
                }
                own_off[k * g.nout as usize + oi] = own_f.len() as i64;
                own_f.extend_from_slice(vals);
            }
        }
    }
    let oh_mask = g.one_hot.iter().fold(0u64, |m, &i| m | (1u64 << i));
    let has_oh = !g.one_hot.is_empty();
    Ok(GateC {
        name: g.name.clone(),
        nin: g.nin,
        nout: g.nout,
        n_l,
        tau: g.tau,
        oh_mask,
        has_oh,
        truth: g.truth.clone(),
        leak: g.leak.clone(),
        rank: g.rank.clone(),
        loads: g.loads.clone(),
        dense,
        sparse,
        c,
        dly,
        sw_off,
        sw_f,
        own_off,
        own_f,
    })
}

/// The transition index for a state change (TpJulia.jl `lookup`, lines 218-221); -1 = the gate
/// table has none.
#[inline]
pub fn lookup(g: &GateC, old: u64, new: u64) -> i64 {
    let key = (old << g.nin) | new;
    match &g.dense {
        Some(d) => d[key as usize],
        None => *g.sparse.get(&key).unwrap_or(&-1),
    }
}

/// The error-message form of a state change (TpJulia.jl `keyText`, lines 223-226): the input
/// bits, LSB first, "1 0 1 -> 0 1 0".
pub fn key_text(g: &GateC, old: u64, new: u64) -> String {
    let f = |x: u64| -> String {
        let mut s = String::new();
        for i in 0..g.nin {
            if i > 0 {
                s.push(' ');
            }
            s.push(if (x >> i) & 1 == 1 { '1' } else { '0' });
        }
        s
    };
    format!("{} -> {}", f(old), f(new))
}

/// Straight lines between measured loads, the last segment's line beyond them (TpJulia.jl
/// `atLoad`, lines 230-239; SimLib `gate_table.at_load` via tp_cells — ArchTime's same
/// arithmetic). Julia's 1-based `for i in 1:(n-1)` with `loads[i+1]` becomes the 0-based loop
/// below, where `i + 1 == n - 1` is Julia's `i == n-1`, the last segment.
pub fn at_load(vals: &[f64], loads: &[f64], x: f64) -> f64 {
    let n = loads.len();
    for i in 0..n.saturating_sub(1) {
        if x <= loads[i + 1] || i + 1 == n - 1 {
            let a = loads[i];
            let b = loads[i + 1];
            return vals[i] + (vals[i + 1] - vals[i]) * (x - a) / (b - a);
        }
    }
    vals[0]
}

// ============================== the small helpers ==============================

/// The input state from values `a` (TpJulia.jl `state`, lines 347-354): bit i = input i's value.
#[inline]
fn state_of(a: &[u8], ins: &[u32]) -> u64 {
    let mut s = 0u64;
    for (j, &n) in ins.iter().enumerate() {
        s |= (a[n as usize] as u64) << j;
    }
    s
}

/// The halfId stamp (TpJulia.jl `setT!`, lines 363-369): t_stamp[n] == half_id marks "changed
/// in this half"; n is pushed to t_list once per net per half. The leaves n drives are marked
/// changed (d_stamp = half_id) at the same time (TpJulia d182283), so a gate none of whose inputs
/// changed is skipped in `half` without reading its inputs.
#[allow(clippy::too_many_arguments)]
fn set_t(t_stamp: &mut [i64], t_val: &mut [f64], t_list: &mut Vec<u32>, fo_off: &[usize], fo: &[u32],
         d_stamp: &mut [i64], half_id: i64, n: usize, x: f64) {
    if t_stamp[n] != half_id {
        t_stamp[n] = half_id;
        t_list.push(n as u32);
        for &li in &fo[fo_off[n]..fo_off[n + 1]] {
            d_stamp[li as usize] = half_id;
        }
    }
    t_val[n] = x;
}

/// One leaf's energy part (TpJulia.jl `addLeaf!`, lines 356-359).
fn add_leaf(leaf_touched: &mut [bool], leaf_e: &mut [f64], li: usize, k: usize, x: f64) {
    leaf_touched[li] = true;
    leaf_e[4 * li + k] += x;
}

/// A gate's outputs from its truth table (TpJulia.jl `gateOut!`, lines 415-424); a state the
/// table does not define is MissingData.
fn gate_out(v: &mut [u8], l_outs: &[u32], ob: usize, g: &GateC, s: u64, leaf_name: &str) -> R<()> {
    let bits = g.truth[s as usize];
    if bits < 0 {
        return Err(format!(
            "MissingData: {leaf_name} ({}): input state {s} not in the gate table",
            g.name
        ));
    }
    for k in 0..g.nout as usize {
        v[l_outs[ob + k] as usize] = ((bits >> k) & 1) as u8;
    }
    Ok(())
}

/// A flip-flop's outputs from its state and polarity (TpJulia.jl `setFlopOuts!`, lines 426-432).
fn set_flop_outs(v: &mut [u8], pol: &[i64], l_outs: &[u32], ob: usize, qq: u8) {
    for k in 0..pol.len() {
        v[l_outs[ob + k] as usize] = if pol[k] == 1 { qq } else { 1 - qq };
    }
}

/// The target state after pin p0 takes its new value (TpJulia.jl's `put`, line 595).
#[inline]
fn put(m: u64, v: &[u8], ins: &[u32], p0: usize) -> u64 {
    (m & !(1u64 << p0)) | ((v[ins[p0] as usize] as u64) << p0)
}

// ============================== the simulation ==============================

/// The timing/power simulation state (TpJulia.jl `TpSim`, lines 245-303), 0-based throughout.
pub struct TpSim {
    pub r: Req,
    pub gates: Vec<GateC>,
    pub per: f64,
    pub hv2: f64,
    pub n_leaves: usize,
    pub n_nets: usize,
    pub l_flop: Vec<bool>,
    pub l_type: Vec<usize>,
    pub l_mean: Vec<f64>,
    /// Leaf li's inputs are l_ins[l_in_off[li]..l_in_off[li+1]].
    pub l_in_off: Vec<usize>,
    pub l_ins: Vec<u32>,
    pub l_out_off: Vec<usize>,
    pub l_outs: Vec<u32>,
    /// Output loads, fF (flops: zeros, as in ArchTime).
    pub l_cl: Vec<f64>,
    /// C_L per net, fF.
    pub load: Vec<f64>,
    pub v: Vec<u8>,
    pub old: Vec<u8>,
    /// Flip-flop states, per leaf.
    pub q: Vec<u8>,
    pub q_init: Vec<bool>,
    /// Per leaf: -1, or the input state held while one-hot inputs are not one-hot (output held).
    pub pend: Vec<i64>,
    pub t_stamp: Vec<i64>,
    pub t_val: Vec<f64>,
    pub t_list: Vec<u32>,
    pub half_id: i64,
    /// `--changes` (CarrySave tools/arch_run.py timed waveforms): record every net's value after
    /// power-up (`ch_init`) and each net change (period, half, net, ps in the period), as
    /// tools/tp_run.py python_loop's net_changes.
    pub rec: bool,
    pub ch_init: Vec<u8>,
    pub ch_ev: Vec<(i64, u8, u32, f64)>,
    /// Per gate leaf: leakage of one half in its current input state (NaN = not known).
    pub lk_half: Vec<f64>,
    /// Fan-out: net n drives leaves fo[fo_off[n]..fo_off[n + 1]] (a leaf on two pins is listed twice).
    pub fo_off: Vec<usize>,
    pub fo: Vec<u32>,
    /// Per leaf: == half_id when one of its inputs has changed in this half.
    pub d_stamp: Vec<i64>,
    /// Net -> time of its last change on the run's time axis (ps from the run's start).
    pub last: Vec<f64>,
    pub t0: f64,
    pub period: i64,
    /// Scratch: one gate's changes (time, input index), sorted by (time, rank).
    pub ch_t: Vec<f64>,
    pub ch_p: Vec<u32>,
    /// Scratch: the steps of one grouped change (time, target state).
    pub st_t: Vec<f64>,
    pub st_s: Vec<u64>,
    /// Scratch: output switch times of one gate (NaN = none).
    pub out_t: Vec<f64>,
    pub e_inputs: f64,
    pub e_gates: f64,
    pub e_flops: f64,
    pub e_flop_nets: f64,
    pub e_leak: f64,
    pub n_trans: i64,
    pub n_grouped: i64,
    pub n_fallback: i64,
    pub n_glitch: i64,
    pub n_held: i64,
    pub n_merged: i64,
    /// 4 parts per leaf; leaf li at 4*li+k, the bench-inputs node at n_leaves.
    pub leaf_e: Vec<f64>,
    pub leaf_touched: Vec<bool>,
    pub sym_idx: HashMap<String, usize>,
    pub syms: Vec<String>,
    pub by_cell: Vec<f64>,
    pub cell_touched: Vec<bool>,
    pub leaf_sym: Vec<usize>,
    /// (slack, period, data-pin index) of the worst setup/hold per flop, None = none seen.
    pub setup: Vec<Option<(f64, i64, usize)>>,
    pub hold: Vec<Option<(f64, i64, usize)>>,
    /// Per output: (latest arrival, period), (-1.0, -1) = never.
    pub late: Vec<(f64, i64)>,
    /// Per charged period: the latest output arrival (NaN = none).
    pub t_rows: Vec<f64>,
    pub outside: i64,
    /// Per period (including the power-up row 0): hex strings of the F3 nets.
    pub f3: Vec<Vec<String>>,
    /// The outputs' half-A arrival times of the current period.
    pub out_ta: Vec<f64>,
}

impl TpSim {
    /// TpJulia.jl's `TpSim(r)` constructor (lines 305-343): compile the gate types, flatten the
    /// leaves' inputs/outputs/loads, index the cell symbols in first-appearance order.
    pub fn new(r: &Req) -> R<TpSim> {
        let gates = r.gates.iter().map(compile_gate).collect::<R<Vec<_>>>()?;
        if let Some(g) = gates.iter().find(|g| g.nin > 64) {
            return Err(format!("gate type {} has {} inputs (> 64)", g.name, g.nin));
        }
        if let Some(lf) = r.leaves.iter().find(|lf| lf.ins.len() > 64) {
            return Err(format!("leaf {} has {} inputs (> 64)", lf.name, lf.ins.len()));
        }
        let n_leaves = r.leaves.len();
        let n_nets = r.n_nets;
        let cap_in: usize = r.leaves.iter().map(|l| l.ins.len()).sum();
        let cap_out: usize = r.leaves.iter().map(|l| l.outs.len()).sum();
        let mut l_ins: Vec<u32> = Vec::with_capacity(cap_in);
        let mut l_outs: Vec<u32> = Vec::with_capacity(cap_out);
        let mut l_cl: Vec<f64> = Vec::with_capacity(cap_out);
        let mut l_in_off = vec![0usize];
        let mut l_out_off = vec![0usize];
        let mut sym_idx: HashMap<String, usize> = HashMap::new();
        let mut syms: Vec<String> = Vec::new();
        let mut leaf_sym: Vec<usize> = Vec::with_capacity(n_leaves);
        for lf in &r.leaves {
            l_in_off.push(l_in_off[l_in_off.len() - 1] + lf.ins.len());
            l_out_off.push(l_out_off[l_out_off.len() - 1] + lf.outs.len());
            l_ins.extend_from_slice(&lf.ins);
            l_outs.extend_from_slice(&lf.outs);
            if lf.flop {
                l_cl.extend(std::iter::repeat(0.0).take(lf.outs.len()));
            } else {
                l_cl.extend_from_slice(&lf.cl);
            }
            let entry = *sym_idx.entry(lf.sym.clone()).or_insert_with(|| {
                syms.push(lf.sym.clone());
                syms.len() - 1
            });
            leaf_sym.push(entry);
        }
        let mi = gates.iter().map(|g| g.nin as usize).max().unwrap_or(1);
        let mo = gates.iter().map(|g| g.nout as usize).max().unwrap_or(1);
        let n_syms = syms.len();
        let mut fo_off = vec![0usize; n_nets + 1];
        for &n in &l_ins {
            fo_off[n as usize + 1] += 1;
        }
        for n in 0..n_nets {
            fo_off[n + 1] += fo_off[n];
        }
        let mut fo = vec![0u32; l_ins.len()];
        let mut pos = fo_off.clone();
        for li in 0..n_leaves {
            for &n in &l_ins[l_in_off[li]..l_in_off[li + 1]] {
                fo[pos[n as usize]] = li as u32;
                pos[n as usize] += 1;
            }
        }
        Ok(TpSim {
            r: r.clone(),
            gates,
            per: r.per,
            hv2: r.hv2,
            n_leaves,
            n_nets,
            l_flop: r.leaves.iter().map(|lf| lf.flop).collect(),
            l_type: r.leaves.iter().map(|lf| lf.tidx).collect(),
            l_mean: r.leaves.iter().map(|lf| lf.mean_cl).collect(),
            l_in_off,
            l_ins,
            l_out_off,
            l_outs,
            l_cl,
            load: r.load.clone(),
            v: vec![0u8; n_nets],
            old: vec![0u8; n_nets],
            q: vec![0u8; n_leaves],
            q_init: vec![false; n_leaves],
            pend: vec![-1i64; n_leaves],
            t_stamp: vec![0i64; n_nets],
            t_val: vec![0.0; n_nets],
            t_list: Vec::new(),
            half_id: 0,
            rec: false,
            ch_init: Vec::new(),
            ch_ev: Vec::new(),
            lk_half: vec![f64::NAN; n_leaves],
            fo_off,
            fo,
            d_stamp: vec![0i64; n_leaves],
            last: vec![f64::NEG_INFINITY; n_nets],
            t0: 0.0,
            period: 0,
            ch_t: vec![0.0; mi],
            ch_p: vec![0u32; mi],
            st_t: vec![0.0; mi + 2],
            st_s: vec![0u64; mi + 2],
            out_t: vec![f64::NAN; mo],
            e_inputs: 0.0,
            e_gates: 0.0,
            e_flops: 0.0,
            e_flop_nets: 0.0,
            e_leak: 0.0,
            n_trans: 0,
            n_grouped: 0,
            n_fallback: 0,
            n_glitch: 0,
            n_held: 0,
            n_merged: 0,
            leaf_e: vec![0.0; 4 * (n_leaves + 1)],
            leaf_touched: vec![false; n_leaves + 1],
            sym_idx,
            syms,
            by_cell: vec![0.0; n_syms],
            cell_touched: vec![false; n_syms],
            leaf_sym,
            setup: vec![None; n_leaves],
            hold: vec![None; n_leaves],
            late: vec![(-1.0, -1); r.outputs.len()],
            t_rows: Vec::new(),
            outside: 0,
            f3: Vec::new(),
            out_ta: vec![f64::NAN; r.outputs.len()],
        })
    }

    /// TpJulia.jl `setInputs!` (lines 371-379): the constants, then the bench inputs — a clock
    /// input takes the half index h, the others bit `bit` of bus `bus`'s value. A bit index at
    /// or above 64 is refused loudly (the u64 shift limit; it never fires in the set, the top
    /// inputs being <= 24 bits).
    fn set_inputs(&mut self, vals: &[i64], h: u8) -> R<()> {
        for x in self.v.iter_mut() {
            *x = 0;
        }
        for &(net, val) in &self.r.consts {
            self.v[net as usize] = val as u8;
        }
        for &[net, bus, bit, isclk] in &self.r.inputs {
            let n = net as usize;
            if isclk == 1 {
                self.v[n] = h;
            } else {
                if bit >= 64 {
                    return Err(format!(
                        "input bit index {bit} of net {} is >= 64 (the u64 shift limit)",
                        self.r.net_names[n]
                    ));
                }
                let bus = bus as usize;
                if bus >= vals.len() {
                    return Err(format!(
                        "input bus index {bus} of net {} is out of range",
                        self.r.net_names[n]
                    ));
                }
                self.v[n] = (((vals[bus] as u64) >> bit) & 1) as u8;
            }
        }
        Ok(())
    }

    #[inline]
    fn in_t(&self, n: usize) -> bool {
        self.t_stamp[n] == self.half_id
    }

    /// TimedSim._flop_q (tp_sim.py lines 63-83; TpJulia.jl `flopQ`, lines 383-413): the new
    /// state on the clock's fall (from prev, the half before), unless a clear or async load is
    /// active at that edge — a pin changing AFTER the clock in the same half contributes its OLD
    /// value (the `at_edge` rule); then forced by an active clear / async load (from v, this
    /// half).
    fn flop_q(&self, li: usize, ft: &FFType, prev: Option<&[u8]>, timed: bool) -> (u8, bool) {
        let mut qq = self.q[li];
        let mut loaded = false;
        let b = self.l_in_off[li];
        let e = self.l_in_off[li + 1];
        let mut ins = [0u32; 64];
        ins[..e - b].copy_from_slice(&self.l_ins[b..e]);
        let pin = |i: i64| -> usize { ins[i as usize] as usize };
        let ck = if ft.ck >= 0 { Some(pin(ft.ck)) } else { None };
        if let (Some(ck), Some(prev)) = (ck, prev) {
            if prev[ck] == 1 && self.v[ck] == 0 {
                let tck = if timed && self.in_t(ck) { self.t_val[ck] } else { 0.0 };
                let at_edge = |n: usize| -> u8 {
                    if timed && self.in_t(n) && self.t_val[n] > tck {
                        prev[n]
                    } else {
                        self.v[n]
                    }
                };
                match ft.next {
                    0 => qq = prev[pin(ft.p_d)],
                    1 => qq ^= prev[pin(ft.p_t)],
                    2 => qq = if prev[pin(ft.p_l)] != 0 { prev[pin(ft.p_d)] } else { qq },
                    // jk: Q ? ~K : J (lib/tp_sim.py NEXT)
                    _ => qq = if qq != 0 { prev[pin(ft.p_k)] ^ 1 } else { prev[pin(ft.p_j)] },
                }
                if ft.clr >= 0 && at_edge(pin(ft.clr)) != 0 {
                    qq = 0;
                }
                if ft.al_en >= 0 && at_edge(pin(ft.al_en)) != 0 {
                    qq = at_edge(pin(ft.al_val));
                }
                loaded = true;
            }
        }
        if ft.clr >= 0 && self.v[pin(ft.clr)] != 0 {
            qq = 0;
        }
        if ft.al_en >= 0 && self.v[pin(ft.al_en)] != 0 {
            qq = self.v[pin(ft.al_val)];
        }
        (qq, loaded)
    }

    /// (internal, switching) energy of transition k at leaf li (TpJulia.jl `energyParts`, lines
    /// 468-483; tp_cells.Gate.energy_parts_fJ): with no switching output, the non-switching
    /// entry's C at the mean output load; otherwise C(0) plus the per-output (C(L_o) - C(0))
    /// averaged over the switching outputs.
    fn energy_parts(&self, g: &GateC, k: usize, li: usize) -> (f64, f64) {
        let cs = k * g.n_l;
        let nsw = g.sw_off[k + 1] - g.sw_off[k];
        if nsw == 0 {
            return (self.hv2 * at_load(&g.c[cs..cs + g.n_l], &g.loads, self.l_mean[li]), 0.0);
        }
        let c0 = g.c[cs];
        let mut ssum = 0.0;
        for y in g.sw_off[k]..g.sw_off[k + 1] {
            let o = g.sw_f[y] as usize;
            ssum += at_load(&g.c[cs..cs + g.n_l], &g.loads, self.l_cl[self.l_out_off[li] + o]) - c0;
        }
        let e = self.hv2 * (c0 + ssum / nsw as f64);
        let ei = self.hv2 * c0;
        (ei, e - ei)
    }

    /// Delay of transition k at leaf li to output o (TpJulia.jl `delay`, lines 486-500;
    /// tp_cells.Gate.delay_ps): the output's own delay table at its load when it has one, else
    /// the shared table at the largest switching output's load.
    fn delay(&self, g: &GateC, k: usize, li: usize, o: usize) -> f64 {
        let own = g.own_off[k * g.nout as usize + o];
        if own >= 0 {
            let st = own as usize;
            return at_load(&g.own_f[st..st + g.n_l], &g.loads, self.l_cl[self.l_out_off[li] + o]);
        }
        let mut mx = f64::NEG_INFINITY;
        for y in g.sw_off[k]..g.sw_off[k + 1] {
            let cl = self.l_cl[self.l_out_off[li] + g.sw_f[y] as usize];
            if cl > mx {
                mx = cl;
            }
        }
        let cs = k * g.n_l;
        at_load(&g.dly[cs..cs + g.n_l], &g.loads, mx)
    }

    /// TimedSim.power_up (tp_sim.py lines 88-108; TpJulia.jl `powerUp!`, lines 439-465): the
    /// start state (init pins, else 0) and the settled values of half B of period 0 — two
    /// untimed halves, the second seeing the first's settled values as `old`.
    fn power_up(&mut self, vals: &[i64]) -> R<()> {
        for h in 0u8..2 {
            self.set_inputs(vals, h)?;
            for li in 0..self.n_leaves {
                if self.l_flop[li] {
                    let ft = &self.r.flops[self.l_type[li]];
                    if !self.q_init[li] {
                        let b = self.l_in_off[li];
                        let e = self.l_in_off[li + 1];
                        let mut ins = [0u32; 64];
                        ins[..e - b].copy_from_slice(&self.l_ins[b..e]);
                        self.q[li] = if ft.init_pin >= 0 {
                            self.v[ins[ft.init_pin as usize] as usize]
                        } else {
                            ft.init_val as u8
                        };
                        self.q_init[li] = true;
                    }
                    let prev = if h == 0 { None } else { Some(&self.old[..]) };
                    let (qq, _) = self.flop_q(li, ft, prev, false);
                    self.q[li] = qq;
                    let lf = &self.r.leaves[li];
                    set_flop_outs(&mut self.v, &lf.pol, &self.l_outs, self.l_out_off[li], self.q[li]);
                } else {
                    let g = &self.gates[self.l_type[li]];
                    let b = self.l_in_off[li];
                    let e = self.l_in_off[li + 1];
                    let mut ins = [0u32; 64];
                    ins[..e - b].copy_from_slice(&self.l_ins[b..e]);
                    let s = state_of(&self.v, &ins[..e - b]);
                    if g.has_oh && (s & g.oh_mask).count_ones() != 1 {
                        return Err(format!(
                            "MissingData: {} ({}): selects not one-hot at power-up; no start value for its output",
                            self.r.leaves[li].name, g.name
                        ));
                    }
                    gate_out(&mut self.v, &self.l_outs, self.l_out_off[li], g, s, &self.r.leaves[li].name)?;
                    self.lk_half[li] = g.leak[s as usize] * self.per / 2.0 * 1e-6;
                }
            }
            std::mem::swap(&mut self.v, &mut self.old);
        }
        self.period = 0;
        Ok(())
    }

    /// TimedSim.half (tp_sim.py lines 111-221; TpJulia.jl `half!`, lines 503-708): one timed
    /// half — values, times (period ps), energies and register checks.
    fn half(&mut self, vals: &[i64], tin: &[f64], h: u8) -> R<()> {
        let t_start = if h == 0 { 0.0 } else { self.per / 2.0 };
        self.set_inputs(vals, h)?;
        self.half_id += 1;
        self.t_list.clear();
        for &[net, bus, _bit, isclk] in &self.r.inputs {
            let n = net as usize;
            if self.old[n] != self.v[n] {
                if isclk == 1 {
                    set_t(&mut self.t_stamp, &mut self.t_val, &mut self.t_list, &self.fo_off, &self.fo, &mut self.d_stamp, self.half_id, n, t_start);
                } else {
                    let tt = tin[bus as usize];
                    if tt.is_nan() {
                        return Err(format!("MissingData: input {}: no change time", self.r.net_names[n]));
                    }
                    set_t(&mut self.t_stamp, &mut self.t_val, &mut self.t_list, &self.fo_off, &self.fo, &mut self.d_stamp, self.half_id, n, tt);
                }
                self.e_inputs += self.hv2 * self.load[n];
                add_leaf(&mut self.leaf_touched, &mut self.leaf_e, self.n_leaves, SW, self.hv2 * self.load[n]);
            }
        }
        for li in 0..self.n_leaves {
            if self.l_flop[li] {
                self.flop_half(li, h)?;
                continue;
            }
            let g = &self.gates[self.l_type[li]];
            let base = self.pend[li];
            if base < 0 && self.d_stamp[li] != self.half_id && !self.lk_half[li].is_nan() {
                // no input changed this half: outputs and leakage as before (TpJulia d182283)
                let el = self.lk_half[li];
                for k in self.l_out_off[li]..self.l_out_off[li + 1] {
                    let n = self.l_outs[k] as usize;
                    self.v[n] = self.old[n];
                }
                self.e_leak += el;
                add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, LK, el);
                continue;
            }
            let b = self.l_in_off[li];
            let e = self.l_in_off[li + 1];
            let mut ins = [0u32; 64];
            ins[..e - b].copy_from_slice(&self.l_ins[b..e]);
            let s = state_of(&self.v, &ins[..e - b]);
            if g.has_oh && (s & g.oh_mask).count_ones() != 1 {
                // no select (or two) on: the output floats and keeps its value; the input changes wait
                if base < 0 {
                    self.pend[li] = state_of(&self.old, &ins[..e - b]) as i64;
                }
                for k in self.l_out_off[li]..self.l_out_off[li + 1] {
                    let n = self.l_outs[k] as usize;
                    self.v[n] = self.old[n];
                }
                let held = self.pend[li] as usize;
                let el = g.leak[held] * self.per / 2.0 * 1e-6;
                if el.is_nan() {
                    return Err(format!(
                        "MissingData: {} ({}): no leakage for state {}",
                        self.r.leaves[li].name, g.name, self.pend[li]
                    ));
                }
                self.e_leak += el;
                add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, LK, el);
                self.n_held += 1;
                continue;
            }
            gate_out(&mut self.v, &self.l_outs, self.l_out_off[li], g, s, &self.r.leaves[li].name)?;
            let el = g.leak[s as usize] * self.per / 2.0 * 1e-6;
            if el.is_nan() {
                return Err(format!(
                    "MissingData: {} ({}): no leakage for state {s}",
                    self.r.leaves[li].name, g.name
                ));
            }
            self.e_leak += el;
            add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, LK, el);
            self.lk_half[li] = el;
            let mut cur;
            let mut nc = 0usize;
            if base >= 0 {
                // released: changes from the last valid state; earlier-half changes count from
                // this half's start
                self.pend[li] = -1;
                cur = base as u64;
                for i in 0..e - b {
                    let ii = ins[i] as usize;
                    if ((s >> i) & 1) != ((base as u64 >> i) & 1) {
                        self.ch_t[nc] = if self.in_t(ii) { self.t_val[ii] } else { t_start };
                        self.ch_p[nc] = i as u32;
                        nc += 1;
                    }
                }
            } else {
                cur = state_of(&self.old, &ins[..e - b]);
                for i in 0..e - b {
                    let ii = ins[i] as usize;
                    if self.in_t(ii) {
                        self.ch_t[nc] = self.t_val[ii];
                        self.ch_p[nc] = i as u32;
                        nc += 1;
                    }
                }
            }
            if nc == 0 {
                continue;
            }
            if nc > 1 {
                // sorted by (time, pin rank), as Python's tuples
                for k in 1..nc {
                    let (t, p) = (self.ch_t[k], self.ch_p[k]);
                    let mut j = k;
                    while j > 0
                        && (self.ch_t[j - 1] > t
                            || (self.ch_t[j - 1] == t && g.rank[self.ch_p[j - 1] as usize] > g.rank[p as usize]))
                    {
                        self.ch_t[j] = self.ch_t[j - 1];
                        self.ch_p[j] = self.ch_p[j - 1];
                        j -= 1;
                    }
                    self.ch_t[j] = t;
                    self.ch_p[j] = p;
                }
            }
            for o in 0..g.nout as usize {
                self.out_t[o] = f64::NAN;
            }
            let mut e_sum = 0.0;
            let mut i = 0usize;
            while i < nc {
                let mut gn = 1usize;
                while i + gn < nc && self.ch_t[i + gn] <= self.ch_t[i] + g.tau {
                    gn += 1;
                }
                let mut tgt = cur;
                for k in i..i + gn {
                    tgt = put(tgt, &self.v, &ins, self.ch_p[k] as usize);
                }
                let mut t_ref = self.ch_t[i];
                // one-hot: merge changes until the state is valid again, timed from the change
                // that makes it valid (break-before-make)
                while g.has_oh && (tgt & g.oh_mask).count_ones() != 1 && i + gn < nc {
                    let kpos = i + gn;
                    gn += 1;
                    tgt = put(tgt, &self.v, &ins, self.ch_p[kpos] as usize);
                    t_ref = self.ch_t[kpos];
                    self.n_merged += 1;
                }
                let lo = i;
                let hi = i + gn;
                i += gn;
                let mut ns = 1usize;
                self.st_t[0] = t_ref;
                self.st_s[0] = tgt;
                if gn > 1 {
                    if lookup(g, cur, tgt) >= 0 {
                        self.n_grouped += 1;
                    } else {
                        // D3 fallback: single changes, in time order
                        self.n_fallback += 1;
                        ns = 0;
                        let mut mid = cur;
                        if g.has_oh {
                            // a multiplexer: data before the selects move, the selects together
                            // when the new one turns on, data after
                            let mut t_oh = f64::NEG_INFINITY;
                            let mut min_oh = f64::INFINITY;
                            let mut any_oh = false;
                            for k in lo..hi {
                                if (g.oh_mask >> self.ch_p[k]) & 1 == 1 {
                                    any_oh = true;
                                    t_oh = t_oh.max(self.ch_t[k]);
                                    min_oh = min_oh.min(self.ch_t[k]);
                                }
                            }
                            for k in lo..hi {
                                if (g.oh_mask >> self.ch_p[k]) & 1 == 0 && (!any_oh || self.ch_t[k] < min_oh) {
                                    mid = put(mid, &self.v, &ins, self.ch_p[k] as usize);
                                    self.st_t[ns] = self.ch_t[k];
                                    self.st_s[ns] = mid;
                                    ns += 1;
                                }
                            }
                            if any_oh {
                                for k in lo..hi {
                                    if (g.oh_mask >> self.ch_p[k]) & 1 == 1 {
                                        mid = put(mid, &self.v, &ins, self.ch_p[k] as usize);
                                    }
                                }
                                self.st_t[ns] = t_oh;
                                self.st_s[ns] = mid;
                                ns += 1;
                                for k in lo..hi {
                                    if (g.oh_mask >> self.ch_p[k]) & 1 == 0 && self.ch_t[k] >= min_oh {
                                        mid = put(mid, &self.v, &ins, self.ch_p[k] as usize);
                                        let tp = self.ch_t[k];
                                        self.st_t[ns] = if tp >= t_oh { tp.max(t_oh) } else { tp };
                                        self.st_s[ns] = mid;
                                        ns += 1;
                                    }
                                }
                            }
                        } else {
                            for k in lo..hi {
                                mid = put(mid, &self.v, &ins, self.ch_p[k] as usize);
                                self.st_t[ns] = self.ch_t[k];
                                self.st_s[ns] = mid;
                                ns += 1;
                            }
                        }
                    }
                }
                for x in 0..ns {
                    let ts = self.st_t[x];
                    let nxt = self.st_s[x];
                    if nxt == cur {
                        continue;
                    }
                    let k1 = lookup(g, cur, nxt);
                    if k1 < 0 {
                        return Err(format!(
                            "MissingData: {}: transition {} not in gate_table.yml",
                            g.name,
                            key_text(g, cur, nxt)
                        ));
                    }
                    let k1 = k1 as usize;
                    cur = nxt;
                    self.n_trans += 1;
                    let (ei, es) = self.energy_parts(g, k1, li);
                    e_sum += ei + es;
                    add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, IN, ei);
                    add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, SW, es);
                    for y in g.sw_off[k1]..g.sw_off[k1 + 1] {
                        let o = g.sw_f[y] as usize;
                        self.out_t[o] = ts + self.delay(g, k1, li, o);
                    }
                }
            }
            self.e_gates += e_sum;
            let sym = self.leaf_sym[li];
            self.by_cell[sym] += e_sum;
            self.cell_touched[sym] = true;
            for k in 0..g.nout as usize {
                let n = self.l_outs[self.l_out_off[li] + k] as usize;
                if self.v[n] != self.old[n] {
                    if self.out_t[k].is_nan() {
                        return Err(format!(
                            "ModelTableMismatch: {} ({}): model switches output {k}, the gate table does not",
                            self.r.leaves[li].name, g.name
                        ));
                    }
                    set_t(&mut self.t_stamp, &mut self.t_val, &mut self.t_list, &self.fo_off, &self.fo, &mut self.d_stamp, self.half_id, n, self.out_t[k]);
                } else if !self.out_t[k].is_nan() {
                    self.n_glitch += 1;
                }
            }
        }
        Ok(())
    }

    /// TimedSim._flop_half (tp_sim.py lines 223-272; TpJulia.jl `flopHalf!`, lines 711-775): one
    /// timed half's flip-flop, with setup/hold and its energies.
    fn flop_half(&mut self, li: usize, h: u8) -> R<()> {
        let lf = &self.r.leaves[li];
        let ft = &self.r.flops[lf.tidx];
        let q0 = self.q[li];
        let (qq, loaded) = self.flop_q(li, ft, Some(&self.old[..]), true);
        self.q[li] = qq;
        let el = ft.leak * self.per / 2.0 * 1e-6;
        self.e_leak += el;
        add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, LK, el);
        let b = self.l_in_off[li];
        let e = self.l_in_off[li + 1];
        let mut ins = [0u32; 64];
        ins[..e - b].copy_from_slice(&self.l_ins[b..e]);
        let ck = if ft.ck >= 0 { Some(ins[ft.ck as usize] as usize) } else { None };
        if let Some(ck) = ck {
            if self.in_t(ck) && !ft.gated {
                self.e_flops += self.hv2 * ft.c_clkb;
                add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, CK, self.hv2 * ft.c_clkb);
            }
        }
        let mut tq: Option<f64> = None;
        if loaded {
            let ck = ck.unwrap();
            let tc = self.t_val[ck];
            tq = Some(tc);
            let cap = self.t0 + tc; // the capture edge on the run's time axis
            let lim = self.t0 + (if h == 0 { 0.0 } else { self.per / 2.0 }) - self.per;
            for (j, &pi) in ft.data.iter().enumerate() {
                let n = ins[pi as usize] as usize;
                if self.last[n] > lim {
                    // only changes within the previous period count
                    let slack = cap + ft.setup[j][if self.old[n] != 0 { 0 } else { 1 }] - self.last[n];
                    if self.setup[li].is_none() || slack < self.setup[li].unwrap().0 {
                        self.setup[li] = Some((slack, self.period, j));
                    }
                }
                if self.in_t(n) {
                    // a data pin changing in the capture half
                    let hs = self.t_val[n] - (tc + ft.hold);
                    if self.hold[li].is_none() || hs < self.hold[li].unwrap().0 {
                        self.hold[li] = Some((hs, self.period, j));
                    }
                }
            }
        }
        for pin in [ft.clr, ft.al_en] {
            if pin >= 0 {
                let n = ins[pin as usize] as usize;
                if self.v[n] != 0 && self.in_t(n) {
                    tq = match tq {
                        None => Some(self.t_val[n]),
                        Some(m) => Some(m.max(self.t_val[n])),
                    };
                }
            }
        }
        set_flop_outs(&mut self.v, &lf.pol, &self.l_outs, self.l_out_off[li], qq);
        if qq != q0 {
            let tq = match tq {
                Some(t) => t,
                None => {
                    return Err(format!(
                        "MissingData: {} ({}): Q changed with no clock, clear or load change in this half",
                        lf.name, lf.sym
                    ))
                }
            };
            let gated_ck = if ft.gated { 2.0 * self.hv2 * ft.c_clkb } else { 0.0 };
            self.e_flops += self.hv2 * ft.c_state + gated_ck;
            add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, IN, self.hv2 * ft.c_state);
            add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, CK, gated_ck);
            let sym = self.leaf_sym[li];
            self.by_cell[sym] += self.hv2 * ft.c_state;
            self.cell_touched[sym] = true;
            for k in 0..lf.outs.len() {
                let n = lf.outs[k] as usize;
                let d = lf.tcq[k][if self.v[n] != 0 { 0 } else { 1 }];
                if d.is_nan() {
                    return Err(format!(
                        "MissingData: {} ({}): no clock-to-Q for output {k}",
                        lf.name, lf.sym
                    ));
                }
                set_t(&mut self.t_stamp, &mut self.t_val, &mut self.t_list, &self.fo_off, &self.fo, &mut self.d_stamp, self.half_id, n, tq + d);
                self.e_flop_nets += self.hv2 * self.load[n];
                add_leaf(&mut self.leaf_touched, &mut self.leaf_e, li, SW, self.hv2 * self.load[n]);
            }
        }
        Ok(())
    }

    /// End of a half (TpJulia.jl `endHalf!`, lines 778-793): last-change times on the run's time
    /// axis, the STA-window check (`outside`), and the values settle (v <-> old swap).
    fn end_half(&mut self, key: i64) {
        let t0 = self.t0;
        for &n in &self.t_list {
            let n = n as usize;
            self.last[n] = t0 + self.t_val[n];
        }
        if key >= 0 {
            let row = &self.r.sta[key as usize];
            for &n in &self.t_list {
                let n = n as usize;
                let tv = self.t_val[n];
                let ee = row.early[n];
                let ll = row.late[n];
                if ee.is_nan() || ll.is_nan() || !(ee - 1e-9 <= tv && tv <= ll + 1e-9) {
                    self.outside += 1;
                }
            }
        }
        std::mem::swap(&mut self.v, &mut self.old);
    }

    /// An F3 row (TpJulia.jl `f3Row!`, lines 796-815): the settled values of the F3 nets,
    /// hex-packed, 4 bits per character, most significant nibble first.
    fn f3_row(&mut self) {
        let mut row: Vec<String> = Vec::with_capacity(self.r.f3.len());
        for x in &self.r.f3 {
            let w = x.nets.len();
            let mut k = ((w as i64 + 3) / 4) * 4 - 4;
            let mut s = String::new();
            while k >= 0 {
                let mut nib = 0u32;
                for b in 0..4 {
                    let idx = k + b as i64;
                    if idx < w as i64 {
                        nib |= (self.old[x.nets[idx as usize] as usize] as u32) << b;
                    }
                }
                s.push_str(&format!("{:x}", nib));
                k -= 4;
            }
            if s.is_empty() {
                s.push('0');
            }
            row.push(s);
        }
        self.f3.push(row);
    }

    /// TimedSim.step's period loop (TpJulia.jl `run!`, lines 818-850): power-up on period 0
    /// (from its half-B values), then each later period runs half A (`a`, window `sa`) and half
    /// B (`b`, window `sb`); `period` counts only charged periods, `t0 = period * per`.
    pub fn run(&mut self) -> R<()> {
        // the periods are copied out: the loop must not hold a borrow of self.r across the
        // &mut self calls (power_up, half, end_half, f3_row)
        let periods = self.r.periods.clone();
        for (i, p) in periods.iter().enumerate() {
            if i == 0 {
                self.power_up(&p.b)?;
                self.f3_row();
                if self.rec {
                    self.ch_init = self.old.clone();
                }
                continue;
            }
            self.period = i as i64;
            self.t0 = i as f64 * self.per;
            self.half(&p.a, &p.t, 0)?;
            if self.rec {
                for &n in &self.t_list {
                    self.ch_ev.push((i as i64, 0, n, self.t_val[n as usize]));
                }
            }
            for j in 0..self.r.outputs.len() {
                let n = self.r.outputs[j] as usize;
                self.out_ta[j] = if self.in_t(n) { self.t_val[n] } else { f64::NAN };
            }
            self.end_half(p.sa);
            self.half(&p.b, &p.t, 1)?;
            if self.rec {
                for &n in &self.t_list {
                    self.ch_ev.push((i as i64, 1, n, self.t_val[n as usize]));
                }
            }
            let mut mx = f64::NAN;
            for j in 0..self.r.outputs.len() {
                let n = self.r.outputs[j] as usize;
                let tt = if self.in_t(n) { self.t_val[n] } else { self.out_ta[j] };
                if tt.is_nan() {
                    continue;
                }
                if tt > self.late[j].0 {
                    self.late[j] = (tt, i as i64);
                }
                if mx.is_nan() || tt > mx {
                    mx = tt;
                }
            }
            self.t_rows.push(mx);
            self.end_half(p.sb);
            self.f3_row();
        }
        Ok(())
    }
}
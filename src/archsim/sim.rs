//! The simulation core: Python `Struct.run` (the combinational single pass), `Struct.step`
//! (one clock period: logic from the inputs and register outputs, then the registers load at
//! the falling edge of CLK) and `Struct.run_cycles` / `step_many`, with the settle loop, the
//! clear/load priorities, the derived-clock rule and the two-phase Moore handling copied from
//! `lib/arch_netlist.py` line for line.
//!
//! Representation (the speed choices summarised in `super`'s docs): all net values live in one
//! flat `u64`-limb arena per evaluation; every bit reference was resolved to an absolute arena
//! bit at load time; pin values handed to models and to register rules are plain `u64`s (any
//! pin wider than 64 bits on a modelled or sequential cell is refused at load time — the
//! widest model pin in the netlist set is 32 bits); values crossing a structural-body boundary
//! (which reach 384 bits, e.g. `RC[15:0][23:0]`) are copied bit by bit straight between arenas,
//! never materialised as an integer. Scratch buffers are allocated once per top-level call and
//! reused across periods; the only per-period allocation is the returned row text.

use super::models::{run_model, NO_PIN, PIdx};
use super::reader::{Feed, InstPlan, Take};
use crate::archsim::{get_bit, set_bit, CONST_NET, R};
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// A compiled structural cell — immutable after `Struct::new` returns. Built by
/// `super::reader`; the fields are internal, the accessors below are the public face.
pub struct Struct {
    pub path: PathBuf,
    pub name: String,
    pub use_models: bool,
    pub(crate) order: Vec<String>,      // net names, intern order = id order
    pub(crate) widths: HashMap<String, u32>,
    pub(crate) net_id: HashMap<String, u32>,
    pub(crate) dims: HashMap<String, (u32, u32)>,
    pub(crate) offs: Vec<u32>,          // per net id: absolute bit offset in the arena
    pub(crate) total_bits: u32,
    pub(crate) arena_words: usize,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub(crate) plans: Vec<InstPlan>,
    pub(crate) mainclk: HashSet<u32>,
    pub(crate) midclk: HashSet<u32>,
    pub(crate) pinvals_len: usize,
    /// Run-time memory, filled on first use (the plan list is fixed once loaded): the state
    /// layout and register metadata (were recomputed on every step), one spare scratch buffer,
    /// and the sub-cell result cache (`SubCache`, as Swift's callSub).
    pub(crate) rt: Runtime,
}

/// See `Struct::rt`.
#[derive(Default)]
pub(crate) struct Runtime {
    lay: OnceCell<Layout>,
    metas: OnceCell<Vec<SeqMeta>>,
    spare: RefCell<Option<Bufs>>,
    cache: RefCell<Vec<[SubSlot; 4]>>,
    tick: Cell<u64>,
    /// per input (in `inputs` order): (arena bit offset, width) — no name lookups per deposit
    in_bits: OnceCell<Vec<(usize, usize)>>,
    /// per input: (first word, words) in a flat input buffer, and the total words
    in_words: OnceCell<(Vec<(usize, usize)>, usize)>,
    /// the flat buffer this cell feeds its sub-cells' inputs through (no allocation per call)
    feed: RefCell<Vec<u64>>,
    /// this cell's generated evaluate (src/archsim/generated.rs), when its fingerprint matches
    gen_f: OnceCell<Option<GenSet>>,
}

/// A generated evaluate (codegen.rs): the arena and the interpreter's context.
pub(crate) type GenFn = fn(&mut [u64], &mut GenCtx) -> R<()>;
/// Generated settle checks: one pass of the register checks (true when anything changed), and
/// the end-of-half record of clock and input values.
pub(crate) type ChkFn = fn(&[u64], &mut SetCtx) -> bool;
pub(crate) type RemFn = fn(&[u64], &mut SetCtx);
/// One generated cell: (eval, settle checks, end-of-half record).
pub(crate) type GenSet = (GenFn, ChkFn, RemFn);

/// What generated settle code changes: register values, forced values, the clock and input
/// record, and the loaded flags of this half.
pub(crate) struct SetCtx<'a> {
    s: &'a Struct,
    pub(crate) st: &'a mut [u64],
    pub(crate) forced: &'a mut [Option<u64>],
    pub(crate) cprev: &'a mut [Option<i8>],
    dprev: &'a mut [Option<Vec<u64>>],
    pub(crate) loaded: &'a mut [bool],
}

impl SetCtx<'_> {
    /// a derived-clock register loads (its input from the remembered previous period)
    pub(crate) fn load(&mut self, k: usize, slot: usize) {
        let sk = self.s.plans[k].seq_kind_ref();
        let empty: &[u64] = &[];
        let dp = self.dprev[slot].as_ref().map_or(empty, |v| v.as_slice());
        self.st[slot] = sk.next(dp, self.st[slot]);
    }
    /// remember a register's input pins (gather_ins), reusing the slot's buffer
    pub(crate) fn dprev_put(&mut self, slot: usize, stride: usize, vals: &[(usize, u64)]) {
        match &mut self.dprev[slot] {
            Some(d) if d.len() == stride => d.fill(0),
            d => *d = Some(vec![0; stride]),
        }
        let d = self.dprev[slot].as_mut().expect("just set");
        for &(pd, v) in vals {
            d[pd] = v;
        }
    }
}

/// What a generated evaluate needs from the interpreter: the registers' values, and the Moore
/// children and sub-cell bodies, which stay interpreted (their steps and their result cache).
pub(crate) struct GenCtx<'a> {
    s: &'a Struct,
    l: &'a Layout,
    st: &'a [u64],
    forced: &'a [Option<u64>],
    child_orig: &'a [Option<Rc<State>>],
    moore_out: &'a mut Vec<Option<Rc<Vec<u64>>>>,
    subst: &'a mut Vec<Option<Rc<State>>>,
}

impl GenCtx<'_> {
    /// a register slot's value: the forced one (an active clear or load) or the stored one
    #[inline(always)]
    pub(crate) fn q(&self, slot: usize) -> u64 {
        self.forced[slot].unwrap_or(self.st[slot])
    }
    /// a Moore child's outputs from its state (evaluate's step 2)
    pub(crate) fn moore(&mut self, v: &mut [u64], k: usize, i: usize) -> R<()> {
        let s = self.s;
        let pl = &s.plans[k];
        let sm = pl.submaps.as_ref().expect("a Moore child resolves its wiring");
        let cs = self.l.child_base[k] + i;
        if self.moore_out[cs].is_none() {
            let (ca, _next_discarded) = s.child_period(pl, i, cs, None, self.child_orig[cs].as_ref())?;
            self.moore_out[cs] = Some(ca);
        }
        let ca = self.moore_out[cs].clone().expect("just filled");
        s.take_child(sm, &ca, v, pl, i);
        Ok(())
    }
    /// a sub-cell body stepped from its inputs and state (evaluate's step 3)
    pub(crate) fn sub(&mut self, v: &mut [u64], k: usize, i: usize) -> R<()> {
        let s = self.s;
        let pl = &s.plans[k];
        let cs = self.l.child_base[k] + i;
        let (ca, cnext) = s.child_period(pl, i, cs, Some(&*v), self.child_orig[cs].as_ref())?;
        s.take_child(pl.submaps.as_ref().unwrap(), &ca, v, pl, i);
        self.subst[cs] = Some(cnext);
        Ok(())
    }
}

fn gen_on() -> bool {
    static G: OnceLock<bool> = OnceLock::new();
    *G.get_or_init(|| std::env::var_os("ARCH_NOGEN").is_none())
}

/// Work counters over all cells and levels (printed by archsim_run with ARCHSIM_STATS=1, the
/// line Swift's ArchSim prints): evaluation passes, sub-cell calls, sub-cell calls answered
/// from the result cache.
static N_EVAL: AtomicU64 = AtomicU64::new(0);
static N_SUB: AtomicU64 = AtomicU64::new(0);
static N_HIT: AtomicU64 = AtomicU64::new(0);

/// The `len` bits (1..=64) of `a` from bit `pos`, whole words at a time.
#[inline]
fn extract(a: &[u64], pos: usize, len: usize) -> u64 {
    let (w, sh) = (pos >> 6, pos & 63);
    let mut x = a[w] >> sh;
    if sh + len > 64 {
        x |= a[w + 1] << (64 - sh);
    }
    if len >= 64 { x } else { x & ((1u64 << len) - 1) }
}

/// Write the low `len` bits (1..=64) of `bits` at bit `pos` of `a`, whole words at a time.
#[inline]
fn put_bits(a: &mut [u64], pos: usize, len: usize, bits: u64) {
    let (w, sh) = (pos >> 6, pos & 63);
    let m = if len >= 64 { !0u64 } else { (1u64 << len) - 1 };
    let b = bits & m;
    a[w] = (a[w] & !(m << sh)) | (b << sh);
    if sh + len > 64 {
        let hi = 64 - sh;
        a[w + 1] = (a[w + 1] & !(m >> hi)) | (b >> hi);
    }
}

/// One remembered call of a sub-cell (one child-state slot of the parent): a sub-cell's period
/// depends only on its inputs and its incoming state, so the same inputs and the same state
/// object give the same arena and next state. The state is matched by identity (`Rc::ptr_eq`):
/// a next state equal to the incoming one is the incoming object itself (`child_period`), so
/// repeated states keep one object, as Swift's `same`/recycle does.
#[derive(Default)]
struct SubSlot {
    valid: bool,
    used: u64,
    ins: Vec<u64>,
    state: Option<Rc<State>>,
    arena: Option<Rc<Vec<u64>>>,
    next: Option<Rc<State>>,
}

/// ARCHSIM_TRACE (trace lines on stderr) and ARCH_NOCACHE (the sub-cell cache off, to measure
/// it), read once.
fn trace_on() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| std::env::var_os("ARCHSIM_TRACE").is_some())
}
fn cache_on() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| std::env::var_os("ARCH_NOCACHE").is_none())
}

impl Struct {
    /// Load and compile one structural cell file — Python's `Struct(ymlfile, use_models=True)`.
    pub fn new(path: impl AsRef<Path>, use_models: bool) -> R<Rc<Struct>> {
        Self::with_std28(path, use_models, None)
    }

    /// As `new`, with an explicit std28_lib root; `None` falls back to the environment variable
    /// `TWOSCMLTPLIB_STD28`, then to `super::STD28_DEF`.
    pub fn with_std28(
        path: impl AsRef<Path>,
        use_models: bool,
        std28: Option<&str>,
    ) -> R<Rc<Struct>> {
        let root: PathBuf = match std28 {
            Some(r) => r.into(),
            None => std::env::var("TWOSCMLTPLIB_STD28")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from(super::STD28_DEF)),
        };
        let mut cache: HashMap<PathBuf, Rc<Struct>> = HashMap::new();
        super::reader::load_cached(&root, &mut cache, path.as_ref(), use_models)
    }

    // ---- accessors ---------------------------------------------------------------------------

    pub(crate) fn net_id_of(&self, nm: &str) -> Option<u32> {
        self.net_id.get(nm).copied()
    }
    pub(crate) fn off_of(&self, id: u32) -> u32 {
        self.offs[id as usize]
    }
    pub(crate) fn width_of_id(&self, id: u32) -> u32 {
        self.widths[&self.order[id as usize]]
    }
    pub fn input_names(&self) -> &[String] {
        &self.inputs
    }
    pub fn output_names(&self) -> &[String] {
        &self.outputs
    }
    /// The pin table a parent builds for this cell when it is used as a structural body
    /// (Python `cellPins`' file branch): inputs then outputs, (name, width).
    pub fn in_pins(&self) -> Vec<(String, u32)> {
        self.inputs
            .iter()
            .map(|nm| (nm.clone(), self.widths[nm]))
            .collect()
    }
    pub fn out_pins(&self) -> Vec<(String, u32)> {
        self.outputs
            .iter()
            .map(|nm| (nm.clone(), self.widths[nm]))
            .collect()
    }
    pub fn width_of(&self, nm: &str) -> Option<u32> {
        self.widths.get(nm).copied()
    }
    /// Debugging aid: every net as (name, width, absolute bit offset) in intern order —
    /// the offsets must strictly increase by each width with no overlap.
    pub fn net_layout(&self) -> Vec<(String, u32, u32)> {
        self.order
            .iter()
            .enumerate()
            .map(|(i, nm)| (nm.clone(), self.widths[nm], self.offs[i]))
            .collect()
    }

    /// The declared 2-D shape of a bus net (`width: [a, b]`), when it has one.
    pub fn dims_of(&self, nm: &str) -> Option<(u32, u32)> {
        self.dims.get(nm).copied()
    }
    /// Every net bit the arena holds (for diagnostics and buffer sizing).
    pub fn total_bits(&self) -> u32 {
        self.total_bits
    }
    /// Every net, sorted by name with its width — the response-header order of the wire
    /// protocol (Swift's `runRequest` lists `s.width.keys.sorted()`).
    pub fn sorted_nets(&self) -> Vec<(&str, u32)> {
        let mut v: Vec<(&str, u32)> = self
            .order
            .iter()
            .map(|nm| (nm.as_str(), self.widths[nm]))
            .collect();
        v.sort_unstable_by_key(|(nm, _)| *nm);
        v
    }
    /// `Struct.signed(r, net)`: a net's raw pattern as a two's-complement number (i128, so up
    /// to 127 bits; the recorders pack 24-bit words instead of using this for wide buses).
    pub fn signed_name(&self, limbs: &[u64], nm: &str) -> R<i128> {
        let w = self
            .width_of(nm)
            .ok_or_else(|| format!("{}: no net {nm}", self.name))?;
        Ok(super::signed_of(limbs, w))
    }
    /// A net's value inside an arena snapshot, as fresh limbs carrying exactly its `width`
    /// bits (the arena limbs are shared between neighbouring nets, so the slice must be
    /// masked — the hex rows are the raw unsigned patterns Python returns).
    pub fn net_limbs(&self, arena: &[u64], nm: &str) -> R<Vec<u64>> {
        let id = self
            .net_id_of(nm)
            .ok_or_else(|| format!("{}: no net {nm}", self.name))?;
        let off = self.offs[id as usize];
        let w = self.widths[nm];
        let mut out = vec![0u64; (w as usize + 63) / 64];
        for k in 0..w {
            set_bit(&mut out, k as usize, get_bit(arena, (off + k) as usize));
        }
        Ok(out)
    }
}

/// The chained state between periods: one value per sequential-register chunk (slot, numbered
/// in plan order), each slot's remembered clock value and input slice for the derived-clock
/// loads, and the Moore children's own states (flattened over the moore chunks).
#[derive(Clone, Default, PartialEq, Eq)]
pub struct State {
    pub(crate) regs: Vec<u64>,
    pub(crate) cprev: Vec<Option<i8>>,
    pub(crate) dprev: Vec<Option<Vec<u64>>>,
    pub(crate) subs: Vec<Option<Rc<State>>>,
}

/// Where each plan's state lives inside a `State` (computed from the plan list; the plan order
/// fixes the slot numbering, as Python's dict keys `(instance, i)` do implicitly).
pub(crate) struct Layout {
    pub(crate) seq_base: Vec<usize>,   // per plan: first register slot, usize::MAX when not sequential
    pub(crate) child_base: Vec<usize>, // per plan: first child-state slot when the plan owns one
                            // (a Moore child or a plain sub-step body), usize::MAX otherwise
    n_seq: usize,
    n_subs: usize,
}

impl Struct {
    pub(crate) fn lay(&self) -> &Layout {
        self.rt.lay.get_or_init(|| layout(self))
    }
    pub(crate) fn metas(&self) -> &[SeqMeta] {
        self.rt.metas.get_or_init(|| seq_metas(self))
    }
}

fn layout(s: &Struct) -> Layout {
    let mut seq_base = Vec::with_capacity(s.plans.len());
    let mut child_base = Vec::with_capacity(s.plans.len());
    let (mut ns, mut nu) = (0usize, 0usize);
    for pl in s.plans.iter() {
        if pl.seq {
            seq_base.push(ns);
            ns += pl.n;
        } else {
            seq_base.push(usize::MAX);
        }
        if pl.moore || pl.substep {
            child_base.push(nu);
            nu += pl.n;
        } else {
            child_base.push(usize::MAX);
        }
    }
    Layout { seq_base, child_base, n_seq: ns, n_subs: nu }
}


// ---- the simulation primitives -----------------------------------------------------------------

/// One evaluation's scratch: the arena (every net's bits) and the pin values (every instance
/// chunk's pin table). Allocated once per top-level call and reused across periods.
struct Bufs {
    arena: Vec<u64>,
    pinvals: Vec<u64>,
    /// this period's inputs alone (deposited once per period; every evaluation pass starts
    /// from a copy of it)
    inimg: Vec<u64>,
}

use super::reader::{Dir, Runs, SubMaps};

impl Struct {
    fn bufs(&self) -> Bufs {
        Bufs {
            arena: vec![0; self.arena_words],
            pinvals: vec![0; self.pinvals_len],
            inimg: vec![0; self.arena_words],
        }
    }

    /// (evaluation passes, sub-cell calls, of which answered from the cache) since start.
    pub fn stats() -> (u64, u64, u64) {
        (N_EVAL.load(Relaxed), N_SUB.load(Relaxed), N_HIT.load(Relaxed))
    }

    /// this cell's generated evaluate, when generated.rs has one with a matching fingerprint
    pub(crate) fn gen_fn(&self) -> Option<GenSet> {
        *self.rt.gen_f.get_or_init(|| {
            if !gen_on() {
                return None;
            }
            let cand: Vec<GenSet> = super::generated::TABLE.iter().filter(|e| e.0 == self.name).map(|e| e.2).collect();
            if cand.is_empty() {
                return None;
            }
            let fp = super::codegen::fingerprint(self);
            let hit = super::generated::TABLE.iter().find(|e| e.0 == self.name && e.1 == fp).map(|e| e.2);
            if hit.is_none() && self.use_models {
                // (gate-level runs, use_models false, are never generated: no warning for them)
                eprintln!("archsim: {}: generated code is stale (fingerprint differs), interpreting; regenerate with archsim_gen", self.name);
            }
            hit
        })
    }

    fn in_bits(&self) -> &[(usize, usize)] {
        self.rt.in_bits.get_or_init(|| {
            self.inputs
                .iter()
                .map(|nm| (self.offs[self.net_id[nm] as usize] as usize, self.widths[nm] as usize))
                .collect()
        })
    }

    fn in_words(&self) -> &(Vec<(usize, usize)>, usize) {
        self.rt.in_words.get_or_init(|| {
            let mut v = Vec::with_capacity(self.inputs.len());
            let mut t = 0;
            for nm in self.inputs.iter() {
                let n = (self.widths[nm] as usize + 63) / 64;
                v.push((t, n));
                t += n;
            }
            (v, t)
        })
    }

    /// Deposit one period's inputs, masked to each net's width (Python `v = {k: inp[k] & mask}`).
    fn deposit(&self, b: &mut Bufs, ins: &[&[u64]]) -> R<()> {
        if ins.len() != self.inputs.len() {
            return Err(format!(
                "{}: {} input values for {} inputs",
                self.name,
                ins.len(),
                self.inputs.len()
            ));
        }
        // into the input image, 64 bits at a time, then the arena starts from it
        b.inimg.fill(0);
        for (pos, &(off, w)) in self.in_bits().iter().enumerate() {
            let vals = ins[pos];
            let mut k = 0;
            while k < w {
                let word = vals.get(k >> 6).copied().unwrap_or(0);
                put_bits(&mut b.inimg, off + k, (w - k).min(64), word);
                k += 64;
            }
        }
        b.arena.copy_from_slice(&b.inimg);
        Ok(())
    }

    /// A pin value assembled from its bit references (Python `get`). Only ever called for pins
    /// at most 64 bits wide — enforced at load time for every modelled or sequential cell.
    #[inline]
    fn gather(pa: &[u64], rs: &Runs) -> u64 {
        let mut v = rs.ones_mask;
        for r in rs.r.iter() {
            v |= extract(pa, r.src as usize, r.len as usize) << r.dst;
        }
        v
    }

    /// An output value deposited onto its net bits (Python `put`): bit j lands on the j-th
    /// reference of the connection.
    #[inline]
    fn put_pin(arena: &mut [u64], rs: &Runs, val: u64) {
        for r in rs.w.iter() {
            put_bits(arena, r.src as usize, r.len as usize, if r.dst < 64 { val >> r.dst } else { 0 });
        }
    }

    /// Feed one chunk's inputs into a structural body's own arena, bit by bit from this arena
    /// (Python `_split` plus the kwarg binding): a body input fed straight from a parent pin,
    /// one bit extracted from a comma pin, or left at zero when unwired.
    fn feed_child(
        &self,
        sm: &SubMaps,
        child: &Struct,
        ca: &mut [u64],
        pa: &[u64],
        pl: &InstPlan,
        i: usize,
    ) {
        for (k, f) in sm.feeds.iter().enumerate() {
            let nm = &child.inputs[k];
            let coff = child.offs[child.net_id[nm] as usize];
            let cw = child.widths[nm] as usize;
            match f {
                Feed::Direct(pd) => {
                    let ch = &pl.conns[*pd as usize].chunks[i];
                    for (pos, rr) in ch.iter().enumerate() {
                        if pos >= cw {
                            break;
                        }
                        let bit = if rr.net == CONST_NET {
                            rr.val & 1
                        } else {
                            get_bit(pa, rr.abs as usize)
                        };
                        set_bit(ca, (coff + pos as u32) as usize, bit);
                    }
                }
                Feed::Bit { pd, shift } => {
                    let v = Self::gather(pa, &pl.conns[*pd as usize].runs[i]);
                    set_bit(ca, coff as usize, (v >> *shift) & 1);
                }
                Feed::Zero => {}
            }
        }
    }

    /// Take a body's results back onto this arena (Python `_join` plus `put`'s output loop):
    /// a direct take copies one body net bit for bit; a joined place puts each member of a
    /// comma pin at its shift.
    pub(crate) fn take_child(
        &self,
        sm: &SubMaps,
        ca: &[u64],
        pa: &mut [u64],
        pl: &InstPlan,
        i: usize,
    ) {
        for pd in 0..pl.conns.len() {
            if pl.cell.pins[pd].dir != Dir::Out {
                continue;
            }
            let Some(t) = sm.takes[pd].as_ref() else { continue };
            let refs = &pl.conns[pd].chunks[i];
            match t {
                Take::Direct { off, w } => {
                    for r in pl.conns[pd].runs[i].w.iter() {
                        if r.dst >= *w {
                            continue;
                        }
                        let len = r.len.min(*w - r.dst) as usize;
                        put_bits(pa, r.src as usize, len, extract(ca, (*off + r.dst) as usize, len));
                    }
                }
                Take::Joined { parts } => {
                    for (off, pw, shift) in parts.iter() {
                        for bb in 0..*pw {
                            let dst = *shift + bb;
                            if (dst as usize) < refs.len() {
                                set_bit(
                                    pa,
                                    refs[dst as usize].abs as usize,
                                    get_bit(ca, (*off + bb) as usize),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- the combinational single pass (Python Struct.run) ----------------------------------------

/// Per-sequential-plan rules resolved for one `step` call (the CLEAR/ALOAD/CLOCK pin names of
/// the plan's model become pin-table indices here).
#[derive(Debug)]
pub(crate) struct SeqMeta {
    pub(crate) clr: Option<PIdx>,
    pub(crate) al: Option<(PIdx, PIdx)>, // (async-load pin, value pin)
    pub(crate) clkpd: Option<PIdx>,
}

fn seq_metas(s: &Struct) -> Vec<SeqMeta> {
    s.plans
        .iter()
        .map(|pl| {
            let Some(sk) = pl.cell.seq_kind.as_ref().filter(|_| pl.seq) else {
                return SeqMeta { clr: None, al: None, clkpd: None };
            };
            let id = sk.id();
            SeqMeta {
                clr: id.clear().and_then(|k| pl.cell.pin(k)).map(|i| i as PIdx),
                al: id.aload().and_then(|(a, v)| {
                    // no value pin (KM_REGS18 has no SET_): NO_PIN, loads 0, as Python's pin_of
                    Some((pl.cell.pin(a)? as PIdx, pl.cell.pin(v).map_or(NO_PIN, |i| i as PIdx)))
                }),
                clkpd: pl.cell.pin(id.clock()).map(|i| i as PIdx),
            }
        })
        .collect()
}

impl Struct {
    /// Evaluate the whole netlist once from the given inputs — Python's `Struct.run`: one pass
    /// in instance-list order, sequential cells acting as their steady-state models, structural
    /// bodies evaluated by their own combinational pass (no state anywhere). Every net's value.
    pub fn run(&self, ins: &[&[u64]]) -> R<Vec<u64>> {
        let mut b = self.bufs();
        self.deposit(&mut b, ins)?;
        self.traverse(&mut b)?;
        Ok(b.arena)
    }

    /// The combinational pass over every plan (inputs assumed deposited in `b.arena`).
    fn traverse(&self, b: &mut Bufs) -> R<()> {
        for k in 0..self.plans.len() {
            let pl = &self.plans[k];
            for i in 0..pl.n {
                let use_model = pl.cell.has_model && (self.use_models || !pl.cell.has_file);
                if use_model {
                    self.eval_plan_model(b, pl, i)?;
                } else if let (Some(sm), Some(child)) = (&pl.submaps, pl.cell.sub.as_deref()) {
                    let mut cb = child.bufs();
                    self.feed_child(sm, child, &mut cb.arena, &b.arena, pl, i);
                    child.traverse(&mut cb)?;
                    self.take_child(sm, &cb.arena, &mut b.arena, pl, i);
                } else {
                    return Err(format!(
                        "{}: {}: {} has neither a model nor a structural body",
                        self.name, pl.name, pl.cell.name
                    ));
                }
            }
        }
        Ok(())
    }

    /// One modelled instance-chunk: gather the input pins, zero the output slots (a model that
    /// does not write one leaves it at 0 rather than raising KeyError), run the model, scatter.
    fn eval_plan_model(&self, b: &mut Bufs, pl: &InstPlan, i: usize) -> R<()> {
        let base = (pl.base + i as u32 * pl.stride) as usize;
        let stride = pl.stride as usize;
        for pd in 0..pl.cell.pins.len() {
            if pl.cell.pins[pd].dir == Dir::In {
                let v = Self::gather(&b.arena, &pl.conns[pd].runs[i]);
                b.pinvals[base + pd] = v;
            } else {
                b.pinvals[base + pd] = 0;
            }
        }
        let mk = pl
            .cell
            .mkind
            .as_ref()
            .expect("a modelled cell carries its compiled program");
        run_model(mk, &mut b.pinvals[base..base + stride])?;
        for pd in 0..pl.cell.pins.len() {
            if pl.cell.pins[pd].dir == Dir::Out {
                let v = b.pinvals[base + pd];
                Self::put_pin(&mut b.arena, &pl.conns[pd].runs[i], v);
            }
        }
        Ok(())
    }

    /// Gather an instance-chunk's input pins into a stride-long slice (positions are the cell's
    /// pin-table indices, as the SKind programs expect; the output positions stay 0).
    fn gather_ins(&self, b: &Bufs, pl: &InstPlan, i: usize) -> Vec<u64> {
        let mut v = vec![0u64; pl.stride as usize];
        for pd in 0..pl.cell.pins.len() {
            if pl.cell.pins[pd].dir == Dir::In {
                v[pd] = Self::gather(&b.arena, &pl.conns[pd].runs[i]);
            }
        }
        v
    }
}

// ---- the clocked period (Python Struct.step) ---------------------------------------------------

/// One period's result: every net's value (an arena snapshot — Python's returned dict of all
/// nets) and the next state.
pub struct StepOut {
    pub arena: Vec<u64>,
    pub next: State,
}

impl Struct {
    /// Materialise a structural body's input values as limb lists, straight from the parent
    /// arena (the `_split(p, sub)` binding, width-safe: a table bus reaches 384 bits). An input
    /// fed from a pin takes the pin's bits; a comma-pin member takes its single bit; an
    /// unwired input stays zero, as a missing kwarg does in Python.
    fn feed_into(&self, sm: &super::reader::SubMaps, child: &Struct, pa: &[u64], pl: &InstPlan, i: usize, buf: &mut [u64]) {
        let (lay, _) = child.in_words();
        for (k, f) in sm.feeds.iter().enumerate() {
            let w = child.widths[&child.inputs[k]] as usize;
            let base = lay[k].0 * 64;
            match f {
                Feed::Direct(pd) => {
                    let rs = &pl.conns[*pd as usize].runs[i];
                    for r in rs.r.iter() {
                        let d = r.dst as usize;
                        if d >= w {
                            continue;
                        }
                        let len = (r.len as usize).min(w - d);
                        put_bits(buf, base + d, len, extract(pa, r.src as usize, len));
                    }
                    for &p in rs.ones.iter() {
                        let p = p as usize;
                        if p < w {
                            buf[(base + p) >> 6] |= 1u64 << ((base + p) & 63);
                        }
                    }
                }
                Feed::Bit { pd, shift } => {
                    let v = Self::gather(pa, &pl.conns[*pd as usize].runs[i]);
                    if w > 0 && (v >> *shift) & 1 != 0 {
                        buf[base >> 6] |= 1;
                    }
                }
                Feed::Zero => {}
            }
        }
    }

    /// One period of a structural body: its inputs come from the parent arena (`src`, as the
    /// `_split` binding) or nowhere at all (`None`, Python's `sub.step({}, ...)` Moore call);
    /// its state comes from the incoming child slot (None = the empty dict, so the body's own
    /// power-up rule fires). Returns the body's arena and its next state.
    pub(crate) fn child_period(
        &self,
        pl: &InstPlan,
        i: usize,
        cs: usize,
        src: Option<&[u64]>,
        orig: Option<&Rc<State>>,
    ) -> R<(Rc<Vec<u64>>, Rc<State>)> {
        let child = pl
            .cell
            .sub
            .as_deref()
            .expect("a body-backed plan has its body loaded");
        let sm = pl
            .submaps
            .as_ref()
            .expect("a body-backed plan resolves its wiring at load time");
        // the sub-cell's inputs, fed into this cell's flat buffer (no allocation); unfed: zeros
        let (lay, nw) = child.in_words();
        let mut fb = self.rt.feed.borrow_mut();
        if fb.len() < *nw {
            fb.resize(*nw, 0);
        }
        let ins = &mut fb[..*nw];
        ins.fill(0);
        if let Some(pa) = src {
            self.feed_into(sm, child, pa, pl, i, ins);
        }
        let ins: &[u64] = ins;
        N_SUB.fetch_add(1, Relaxed);
        let use_cache = cache_on();
        let tick = self.rt.tick.get() + 1;
        self.rt.tick.set(tick);
        if use_cache {
            let mut c = self.rt.cache.borrow_mut();
            if c.len() < self.lay().n_subs {
                c.resize_with(self.lay().n_subs, Default::default);
            }
            for z in c[cs].iter_mut() {
                let same_state = match (&z.state, orig) {
                    (None, None) => true,
                    (Some(a), Some(b)) => Rc::ptr_eq(a, b),
                    _ => false,
                };
                if z.valid && same_state && z.ins == ins {
                    z.used = tick;
                    N_HIT.fetch_add(1, Relaxed);
                    return Ok((z.arena.clone().unwrap(), z.next.clone().unwrap()));
                }
            }
        }
        let refs: Vec<&[u64]> = lay.iter().map(|&(a, n)| &ins[a..a + n]).collect();
        let o = child.step(&refs, orig.map(|r| &**r))?;
        // one object per distinct state: a next state equal to the incoming one IS that object
        let next = match orig {
            Some(s) if **s == o.next => s.clone(),
            _ => Rc::new(o.next),
        };
        let arena = Rc::new(o.arena);
        if use_cache {
            let mut c = self.rt.cache.borrow_mut();
            let slots = &mut c[cs];
            let mut z = 0; // the least recently used slot, an empty one first
            for t in 1..4 {
                if (slots[t].valid, slots[t].used) < (slots[z].valid, slots[z].used) {
                    z = t;
                }
            }
            let sl = &mut slots[z];
            sl.valid = true;
            sl.used = tick;
            sl.ins.clear();
            sl.ins.extend_from_slice(ins); // reuses the slot's buffer
            sl.state = orig.cloned();
            sl.arena = Some(arena.clone());
            sl.next = Some(next.clone());
        }
        Ok((arena, next))
    }

    /// One full evaluation pass (Python `evaluate(forced)`): the arena restarts from the
    /// inputs, then the sequential outputs, the Moore children's state-driven outputs and the
    /// remaining instances in list order write their results. `subst` collects the children's
    /// next states (Python's `subst` dict, merged into `nxt`); `moore_out` caches the Moore
    /// children's evaluate-phase arenas — a function of their state alone under empty inputs,
    /// so within one period the repeats Python recomputes are cached (same values, less work).
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        b: &mut Bufs,
        l: &Layout,
        ins: &[&[u64]],
        st: &[u64],
        forced: &[Option<u64>],
        child_orig: &[Option<Rc<State>>],
        moore_out: &mut Vec<Option<Rc<Vec<u64>>>>,
        subst: &mut Vec<Option<Rc<State>>>,
    ) -> R<()> {
        N_EVAL.fetch_add(1, Relaxed);
        let _ = ins; // deposited once per period, in step
        b.arena.copy_from_slice(&b.inimg);
        if let Some((f, _, _)) = self.gen_fn() {
            let mut cx = GenCtx { s: self, l, st, forced, child_orig, moore_out, subst };
            return f(&mut b.arena, &mut cx);
        }
        // 1. the sequential cells: outputs from the stored value, an active clear/load overlaying
        for k in 0..self.plans.len() {
            let pl = &self.plans[k];
            if !pl.seq {
                continue;
            }
            let sk = pl.cell.seq_kind.as_ref().expect("a seq plan carries its rule");
            let trace = trace_on();
            for i in 0..pl.n {
                let slot = l.seq_base[k] + i;
                let val = forced[slot].unwrap_or(st[slot]);
                if trace {
                    eprintln!("TRACE eval: {} slot {slot} forced {:?} st {} -> {val:x}", pl.name, forced[slot], st[slot]);
                }
                let qp = sk.qp_pin();
                if qp != NO_PIN {
                    let v = sk.q_value(val);
                    Self::put_pin(&mut b.arena, &pl.conns[qp as usize].runs[i], v);
                }
                let qp2 = sk.qp2_pin();
                if qp2 != NO_PIN {
                    Self::put_pin(&mut b.arena, &pl.conns[qp2 as usize].runs[i], sk.q_value(val));
                }
                let qn = sk.qn_pin();
                if qn != NO_PIN {
                    if let Some(v) = sk.qn_value(val) {
                        Self::put_pin(&mut b.arena, &pl.conns[qn as usize].runs[i], v);
                    }
                }
            }
        }
        // 2. the Moore children: their outputs depend on their state only
        for k in 0..self.plans.len() {
            let pl = &self.plans[k];
            if !pl.moore {
                continue;
            }
            let sm = pl.submaps.as_ref().expect("a Moore child resolves its wiring");
            for i in 0..pl.n {
                let cs = l.child_base[k] + i;
                if moore_out[cs].is_none() {
                    let (ca, _next_discarded) =
                        self.child_period(pl, i, cs, None, child_orig[cs].as_ref())?;
                    moore_out[cs] = Some(ca);
                }
                let ca = moore_out[cs].as_ref().expect("just filled");
                self.take_child(sm, ca, &mut b.arena, pl, i);
            }
        }
        // 3. the rest, in instance-list order
        for k in 0..self.plans.len() {
            let pl = &self.plans[k];
            if pl.seq || pl.moore {
                continue;
            }
            for i in 0..pl.n {
                let use_model = pl.cell.has_model && (self.use_models || !pl.cell.has_file);
                if use_model {
                    self.eval_plan_model(b, pl, i)?;
                } else if pl.submaps.is_some() && pl.cell.sub.is_some() {
                    let cs = l.child_base[k] + i;
                    let (ca, cnext) =
                        self.child_period(pl, i, cs, Some(&b.arena), child_orig[cs].as_ref())?;
                    let sm = pl.submaps.as_ref().unwrap();
                    self.take_child(sm, &ca, &mut b.arena, pl, i);
                    subst[cs] = Some(cnext);
                } else {
                    return Err(format!(
                        "{}: {}: {} has neither a model nor a structural body",
                        self.name, pl.name, pl.cell.name
                    ));
                }
            }
        }
        Ok(())
    }
}

/// One settling half-period (Python `settle(half)`): evaluate up to eight times until an
/// iteration changes nothing, applying between evaluations the active clears (force 0), the
/// active async loads, and the derived-clock loads (a boundary only when the register's clock
/// net fell since the last evaluation, taking its input from the remembered previous period);
/// then remember every clocked register's clock value and input slice for the next edge.
#[allow(clippy::too_many_arguments)]
fn settle_half_impl(
    s: &Struct,
    b: &mut Bufs,
    l: &Layout,
    ins: &[&[u64]],
    st: &mut [u64],
    forced: &mut [Option<u64>],
    cprev: &mut [Option<i8>],
    dprev: &mut [Option<Vec<u64>>],
    child_orig: &[Option<Rc<State>>],
    moore_out: &mut Vec<Option<Rc<Vec<u64>>>>,
    subst: &mut Vec<Option<Rc<State>>>,
    metas: &[SeqMeta],
) -> R<()> {
    let mut loaded = vec![false; st.len()];
    let trace = trace_on();
    if let (Some((_, chk, rem)), false) = (s.gen_fn(), trace) {
        for _ in 0..8 {
            s.evaluate(b, l, ins, st, forced, child_orig, moore_out, subst)?;
            let mut x = SetCtx { s, st: &mut *st, forced: &mut *forced, cprev: &mut *cprev, dprev: &mut *dprev, loaded: &mut loaded };
            if !chk(&b.arena, &mut x) {
                break;
            }
        }
        let mut x = SetCtx { s, st, forced, cprev, dprev, loaded: &mut loaded };
        rem(&b.arena, &mut x);
        return Ok(());
    }
    for _ in 0..8 {
        s.evaluate(b, l, ins, st, forced, child_orig, moore_out, subst)?;
        let mut changed = false;
        for k in 0..s.plans.len() {
            let pl = &s.plans[k];
            if !pl.seq {
                continue;
            }
            let meta = &metas[k];
            let sk = pl.cell.seq_kind.as_ref().expect("a seq plan carries its rule");
            for i in 0..pl.n {
                let slot = l.seq_base[k] + i;
                // an active clear forces the output to 0 within the period
                if let Some(cp) = meta.clr {
                    if trace {
                        eprintln!(
                            "TRACE settle: {} slot {slot} clr pin {cp} value {} forced {:?} st {}",
                            pl.name,
                            Struct::gather(&b.arena, &pl.conns[cp as usize].runs[i]),
                            forced[slot],
                            st[slot]
                        );
                    }
                    if Struct::gather(&b.arena, &pl.conns[cp as usize].runs[i]) != 0
                        && forced[slot] != Some(0)
                    {
                        forced[slot] = Some(0);
                        changed = true;
                    }
                }
                // an active async load holds the value pin's value
                if let Some((ip, vp)) = meta.al {
                    let initv = Struct::gather(&b.arena, &pl.conns[ip as usize].runs[i]);
                    if initv != 0 {
                        let val = if vp == NO_PIN { 0 } else { Struct::gather(&b.arena, &pl.conns[vp as usize].runs[i]) };
                        if forced[slot] != Some(val) {
                            forced[slot] = Some(val);
                            changed = true;
                        }
                    }
                }
                // the derived clock: loads at a boundary only when its clock net fell
                if let (Some(nets), Some(cp)) = (&pl.clk, meta.clkpd) {
                    if let Some(netid) = nets.get(i).copied().flatten() {
                        // a constant clock net is never in mainclk/midclk, as Python's name
                        // comparison against {'CLK', ...} never sees '1' either
                        if !s.mainclk.contains(&netid)
                            && !s.midclk.contains(&netid)
                            && !loaded[slot]
                            && cprev[slot] == Some(1)
                            && Struct::gather(&b.arena, &pl.conns[cp as usize].runs[i]) == 0
                        {
                            let empty: &[u64] = &[];
                            let dp = dprev[slot].as_ref().map_or(empty, |v| v.as_slice());
                            st[slot] = sk.next(dp, st[slot]);
                            loaded[slot] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    // remember clock and input values at the end of this half for the next edge
    for k in 0..s.plans.len() {
        let pl = &s.plans[k];
        if !pl.seq {
            continue;
        }
        if let Some(cp) = metas[k].clkpd {
            for i in 0..pl.n {
                let slot = l.seq_base[k] + i;
                let cv = Struct::gather(&b.arena, &pl.conns[cp as usize].runs[i]);
                cprev[slot] = Some((cv != 0) as i8);
                dprev[slot] = Some(s.gather_ins(b, pl, i));
            }
        }
    }
    Ok(())
}

impl Struct {
    #[allow(clippy::too_many_arguments)]
    fn settle_half(
        &self,
        b: &mut Bufs,
        l: &Layout,
        ins: &[&[u64]],
        st: &mut [u64],
        forced: &mut [Option<u64>],
        cprev: &mut [Option<i8>],
        dprev: &mut [Option<Vec<u64>>],
        child_orig: &[Option<Rc<State>>],
        moore_out: &mut Vec<Option<Rc<Vec<u64>>>>,
        subst: &mut Vec<Option<Rc<State>>>,
        metas: &[SeqMeta],
    ) -> R<()> {
        settle_half_impl(
            self, b, l, ins, st, forced, cprev, dprev, child_orig, moore_out, subst, metas,
        )
    }

    /// One clock period (designer's rule, 2026-11-27, exactly as Python's `Struct.step`): the
    /// logic runs from the inputs and the register outputs, then the registers load at the
    /// falling edge of CLK. CLK-domain registers (clock through buffers from the CLK input)
    /// load every period; a derived-clock register loads at a boundary only when its clock net
    /// falls, from the period before the edge; an active clear (R / INIT high) forces the
    /// output to 0 within the period; registers on the complement of CLK load once at the
    /// rising edge, between the two settling halves.
    pub fn step(&self, ins: &[&[u64]], state: Option<&State>) -> R<StepOut> {
        let l = self.lay();
        let mut b = self.rt.spare.borrow_mut().take().unwrap_or_else(|| self.bufs());
        self.deposit(&mut b, ins)?;
        let metas = self.metas();
        let n = l.n_seq;
        let mut st: Vec<u64> = state
            .map(|s| s.regs.clone())
            .unwrap_or_else(|| vec![0; n]);
        // Power-up (the diglib28_vl.v initial blocks): DG_DX_4X2 starts at D0, the KM_REGS*
        // banks at SET_, DG_LER_4X2 at D — read from this period's deposited inputs; every
        // other flip-flop starts at 0.
        if state.is_none() {
            for k in 0..self.plans.len() {
                let pl = &self.plans[k];
                if !pl.seq {
                    continue;
                }
                let sk = pl.cell.seq_kind.as_ref().expect("a seq plan carries its rule");
                let Some(pw) = sk.powerup() else { continue };
                for i in 0..pl.n {
                    let mut v = 0u64;
                    for (j, rr) in pl.conns[pw as usize].chunks[i].iter().enumerate() {
                        debug_assert!(j < 64);
                        let bit = if rr.net == CONST_NET {
                            rr.val & 1
                        } else {
                            get_bit(&b.arena, rr.abs as usize)
                        };
                        v |= (bit & 1) << j;
                    }
                    st[l.seq_base[k] + i] = v;
                }
            }
        }
        let mut cprev: Vec<Option<i8>> = state
            .map(|s| s.cprev.clone())
            .unwrap_or_else(|| vec![None; n]);
        let mut dprev: Vec<Option<Vec<u64>>> = state
            .map(|s| s.dprev.clone())
            .unwrap_or_else(|| vec![None; n]);
        // The children's incoming states: every child call inside one period reads THESE (as
        // Python's repeated `state.get(key, {})` does); results collect separately.
        let mut child_orig: Vec<Option<Rc<State>>> = vec![None; l.n_subs];
        if let Some(s) = state {
            for idx in 0..l.n_subs.min(s.subs.len()) {
                child_orig[idx] = s.subs[idx].clone();
            }
        }
        let mut forced = vec![None; n];
        let mut subst: Vec<Option<Rc<State>>> = vec![None; l.n_subs];
        let mut moore_out: Vec<Option<Rc<Vec<u64>>>> = vec![None; l.n_subs];

        // first half: CLK low, after the falling edge
        self.settle_half(
            &mut b, l, ins, &mut st, &mut forced, &mut cprev, &mut dprev,
            &child_orig, &mut moore_out, &mut subst, metas,
        )?;
        // the rising edge: registers on the complement of CLK load (their clock net fell
        // mid-period, into the second half)
        let mids: Vec<usize> = (0..self.plans.len())
            .filter(|&k| {
                self.plans[k].seq
                    && self.plans[k]
                        .clk
                        .as_ref()
                        .and_then(|nets| nets.first().copied().flatten())
                        .map_or(false, |id| self.midclk.contains(&id))
            })
            .collect();
        if !mids.is_empty() {
            for &k in mids.iter() {
                let pl = &self.plans[k];
                let sk = pl.cell.seq_kind.as_ref().expect("a seq plan carries its rule");
                for i in 0..pl.n {
                    let slot = l.seq_base[k] + i;
                    let empty: &[u64] = &[];
                    let dp = dprev[slot].as_ref().map_or(empty, |v| v.as_slice());
                    let cur = forced[slot].unwrap_or(st[slot]);
                    st[slot] = sk.next(dp, cur);
                }
            }
            // second half: CLK high
            self.settle_half(
                &mut b, l, ins, &mut st, &mut forced, &mut cprev, &mut dprev,
                &child_orig, &mut moore_out, &mut subst, metas,
            )?;
        }

        // ---- the next state ------------------------------------------------------------------
        let mut nr = vec![0u64; n];
        let mut ncp = vec![None; n];
        let mut ndp: Vec<Option<Vec<u64>>> = vec![None; n];
        for k in 0..self.plans.len() {
            let pl = &self.plans[k];
            if !pl.seq {
                continue;
            }
            let sk = pl.cell.seq_kind.as_ref().expect("a seq plan carries its rule");
            for i in 0..pl.n {
                let slot = l.seq_base[k] + i;
                let cur = forced[slot].unwrap_or(st[slot]);
                let net_at = |nets: &Option<Vec<Option<u32>>>| -> Option<u32> {
                    nets.as_ref().and_then(|v| v.get(i).copied().flatten())
                };
                let in_main = match &pl.clk {
                    None => true, // no clock pin: the CLK-domain branch loads it every period
                    Some(_) => net_at(&pl.clk)
                        .map_or(false, |id| self.mainclk.contains(&id)),
                };
                if in_main {
                    let p = self.gather_ins(&b, pl, i);
                    nr[slot] = sk.next(&p, cur);
                } else {
                    nr[slot] = cur; // already handled this period (mid or derived clock)
                    let in_mid = net_at(&pl.clk)
                        .map_or(false, |id| self.midclk.contains(&id));
                    if !in_mid {
                        ncp[slot] = cprev[slot];
                        ndp[slot] = dprev[slot].clone();
                    }
                }
            }
        }
        let mut nsubs = vec![None; l.n_subs];
        for k in 0..self.plans.len() {
            let pl = &self.plans[k];
            if pl.moore {
                // the children's next states, from the settled inputs and their incoming state
                for i in 0..pl.n {
                    let cs = l.child_base[k] + i;
                    let (_out, cnext) =
                        self.child_period(pl, i, cs, Some(&b.arena), child_orig[cs].as_ref())?;
                    nsubs[cs] = Some(cnext);
                }
            } else if pl.substep {
                for i in 0..pl.n {
                    let cs = l.child_base[k] + i;
                    nsubs[cs] = subst[cs].take(); // the last capture wins
                }
            }
        }
        let arena = b.arena.clone();
        *self.rt.spare.borrow_mut() = Some(b); // reused by the next step of this cell
        Ok(StepOut { arena, next: State { regs: nr, cprev: ncp, dprev: ndp, subs: nsubs } })
    }

    // ---- whole runs and rows -------------------------------------------------------------------

    /// The nets a request keeps: `save` by name (unknown refused, as Swift's runRequest does),
    /// or every net sorted by name when it is None.
    fn resolve_save(&self, save: Option<&[String]>) -> R<Vec<(String, u32)>> {
        match save {
            None => Ok(self.sorted_nets().into_iter().map(|(nm, w)| (nm.to_string(), w)).collect()),
            Some(names) => names
                .iter()
                .map(|nm| {
                    let w = self.width_of(nm).ok_or_else(|| format!("{} has no net {nm}", self.name))?;
                    Ok((nm.clone(), w))
                })
                .collect(),
        }
    }

    /// One period's row: each requested net's raw pattern as lowercase hex (Python f"{x:x}").
    fn row_of(&self, arena: &[u64], nets: &[(String, u32)]) -> R<Vec<String>> {
        nets.iter()
            .map(|(nm, _)| {
                let limbs = self.net_limbs(arena, nm)?;
                Ok(crate::archsim::limbs_to_hex(&limbs))
            })
            .collect()
    }

    /// Whole runs from the empty state (or a given start state), chained period to period —
    /// Python `run_cycles`. One row of hex values per period.
    pub fn run_cycles(&self, seq: &[Vec<Vec<u64>>], save: Option<&[String]>, state: Option<&State>) -> R<Vec<Vec<String>>> {
        let nets = self.resolve_save(save)?;
        let mut rows = Vec::with_capacity(seq.len());
        let mut st = state.cloned();
        for per in seq.iter() {
            let refs: Vec<&[u64]> = per.iter().map(Vec::as_slice).collect();
            let o = self.step(&refs, st.as_ref())?;
            rows.push(self.row_of(&o.arena, &nets)?);
            st = Some(o.next);
        }
        Ok(rows)
    }

    /// Every period stepped from the EMPTY state — Python `step_many` (a multiplier checked
    /// over many inputs, say). One row of hex values per input.
    pub fn run_steps(&self, seq: &[Vec<Vec<u64>>], save: Option<&[String]>) -> R<Vec<Vec<String>>> {
        let nets = self.resolve_save(save)?;
        let mut rows = Vec::with_capacity(seq.len());
        for per in seq.iter() {
            let refs: Vec<&[u64]> = per.iter().map(Vec::as_slice).collect();
            let o = self.step(&refs, None)?;
            rows.push(self.row_of(&o.arena, &nets)?);
        }
        Ok(rows)
    }
}

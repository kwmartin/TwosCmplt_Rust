//! The compiled built-in models: Python `lib/arch_netlist.py`'s `MODELS` (combinational) and
//! `SEQ` (sequential) tables, plus `CLEAR`, `ALOAD` and `CLOCK`. Every model's expressions are
//! copied from the Python lambdas operating on plain unsigned integers (the widest model pin in
//! the netlist set is 32 bits; widths above 63 are refused at load time, the family limit).
//! Pin roles are resolved to indices in the cell's pin-table order once per cell definition, so
//! evaluation never looks a name up.

use crate::archsim::R;

/// An index into a cell's pin table; `NO_PIN` marks a pin the symbol does not have (the Python
/// lambdas would raise KeyError on such a combination — the compiled form treats it as absent
/// and skips it, a documented superset).
pub type PIdx = u16;
pub const NO_PIN: PIdx = u16::MAX;

/// The 31 keys of Python's `MODELS` (its `SEQ` keys are all also `MODELS` keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelId {
    Xor3, Maj3, Xor2, Buf, Inv, Tilo, Tihi, Mux, Reg, Jk, Xnor2, Nand2, Nor2, Se2diff, Der, Ter,
    Rg, Rec, Dx, Ler, Dr, Regs, CsaA3, CsaA2s1, CsaA2s1e, Cla, Inc, Lut, DtctZero,
    Dbuf, Tdr,
}

impl ModelId {
    pub fn name(self) -> &'static str {
        match self {
            ModelId::Xor3 => "xor3", ModelId::Maj3 => "maj3", ModelId::Xor2 => "xor2",
            ModelId::Buf => "buf", ModelId::Inv => "inv", ModelId::Tilo => "tilo",
            ModelId::Tihi => "tihi", ModelId::Mux => "mux", ModelId::Reg => "reg",
            ModelId::Jk => "jk", ModelId::Xnor2 => "xnor2", ModelId::Nand2 => "nand2",
            ModelId::Nor2 => "nor2", ModelId::Se2diff => "se2diff", ModelId::Der => "der",
            ModelId::Ter => "ter", ModelId::Rg => "rg", ModelId::Rec => "rec",
            ModelId::Dx => "dx", ModelId::Ler => "ler", ModelId::Dr => "dr",
            ModelId::Regs => "regs", ModelId::CsaA3 => "csa_a3", ModelId::CsaA2s1 => "csa_a2s1",
            ModelId::CsaA2s1e => "csa_a2s1e", ModelId::Cla => "cla",
            ModelId::Inc => "inc", ModelId::Lut => "lut",
            ModelId::DtctZero => "dtct_zero",
            ModelId::Dbuf => "dbuf", ModelId::Tdr => "tdr",
        }
    }
    pub fn from_name(s: &str) -> Option<ModelId> {
        Some(match s {
            "xor3" => ModelId::Xor3, "maj3" => ModelId::Maj3, "xor2" => ModelId::Xor2,
            "buf" => ModelId::Buf, "inv" => ModelId::Inv, "tilo" => ModelId::Tilo,
            "tihi" => ModelId::Tihi, "mux" => ModelId::Mux, "reg" => ModelId::Reg,
            "jk" => ModelId::Jk, "xnor2" => ModelId::Xnor2, "nand2" => ModelId::Nand2,
            "nor2" => ModelId::Nor2, "se2diff" => ModelId::Se2diff, "der" => ModelId::Der,
            "ter" => ModelId::Ter, "rg" => ModelId::Rg, "rec" => ModelId::Rec,
            "dx" => ModelId::Dx, "ler" => ModelId::Ler, "dr" => ModelId::Dr,
            "regs" => ModelId::Regs, "csa_a3" => ModelId::CsaA3, "csa_a2s1" => ModelId::CsaA2s1,
            "csa_a2s1e" => ModelId::CsaA2s1e, "cla" => ModelId::Cla,
            "inc" => ModelId::Inc, "lut" => ModelId::Lut,
            "dtct_zero" => ModelId::DtctZero,
            "dbuf" => ModelId::Dbuf, "tdr" => ModelId::Tdr,
            _ => return None,
        })
    }
}

/// The 11 keys of Python's `SEQ`, with its `CLEAR` (active-high clear pin), `ALOAD` (active-high
/// async load: pin, value pin) and `CLOCK` (clock pin) tables, verbatim:
///   CLEAR = dr:R der:R ter:R tdr:R rg:INIT reg:INIT jk:R
///   ALOAD = dx:(INIT,D0) regs:(INIT,SET_) ler:(R,D)
///   CLOCK = ler,dx,dr,regs,reg,jk,rg,rec:CLK  der,ter,tdr:CP
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqId {
    Dx, Dr, Regs, Reg, Jk, Der, Ter, Rg, Ler, Rec, Tdr,
}

impl SeqId {
    pub fn name(self) -> &'static str {
        match self {
            SeqId::Dx => "dx", SeqId::Dr => "dr", SeqId::Regs => "regs", SeqId::Reg => "reg",
            SeqId::Jk => "jk", SeqId::Der => "der", SeqId::Ter => "ter", SeqId::Rg => "rg",
            SeqId::Ler => "ler", SeqId::Rec => "rec", SeqId::Tdr => "tdr",
        }
    }
    pub fn from_name(s: &str) -> Option<SeqId> {
        Some(match s {
            "dx" => SeqId::Dx, "dr" => SeqId::Dr, "regs" => SeqId::Regs, "reg" => SeqId::Reg,
            "jk" => SeqId::Jk, "der" => SeqId::Der, "ter" => SeqId::Ter, "rg" => SeqId::Rg,
            "ler" => SeqId::Ler, "rec" => SeqId::Rec, "tdr" => SeqId::Tdr,
            _ => return None,
        })
    }
    pub fn clear(self) -> Option<&'static str> {
        match self {
            SeqId::Dr | SeqId::Der | SeqId::Ter | SeqId::Tdr | SeqId::Jk => Some("R"),
            SeqId::Rg | SeqId::Reg => Some("INIT"),
            _ => None, // dx, regs, ler, reg... no active-high clear (Python's CLEAR table)
        }
    }
    pub fn aload(self) -> Option<(&'static str, &'static str)> {
        match self {
            SeqId::Dx => Some(("INIT", "D0")),
            SeqId::Regs => Some(("INIT", "SET_")),
            SeqId::Ler => Some(("R", "D")),
            _ => None,
        }
    }
    pub fn clock(self) -> &'static str {
        match self {
            SeqId::Der | SeqId::Ter | SeqId::Tdr => "CP",
            _ => "CLK",
        }
    }
    /// The power-up source pin (diglib28_vl.v initial blocks: DG_DX_4X2 starts at D0, the
    /// KM_REGS* banks at SET_, DG_LER_4X2 at D; every other flip-flop starts at 0).
    pub fn powerup_pin(self) -> Option<&'static str> {
        match self {
            SeqId::Dx => Some("D0"),
            SeqId::Regs => Some("SET_"),
            SeqId::Ler => Some("D"),
            _ => None,
        }
    }
}

/// Simple gate operations (Python `xor3`, `maj3`, `xor2`, `xnor2`, `nand2`, `nor2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GOp {
    Xor3, Maj3, Xor2, Xnor2, Nand2, Nor2,
}

/// A combinational model with every pin role resolved: evaluation reads and writes the
/// instance's pin-value array in place (`p`), exactly as Python's lambdas read `p` and return
/// their output dicts (which the caller deposits on the nets).
#[derive(Clone, Debug)]
pub enum MKind {
    /// xor3/maj3/xor2/xnor2/nand2/nor2: `a` (, `b`, `c` when not `NO_PIN`) -> `out`
    Gate { op: GOp, a: PIdx, b: PIdx, c: PIdx, out: PIdx },
    Buf { inp: PIdx, out: PIdx },
    Inv { inp: PIdx, out: PIdx },
    Tilo { out: PIdx },
    Tihi { out: PIdx },
    /// `_mux`, one data bus D[n-1:0] of `wo`-bit entries: out = (D >> (sel*wo)) & mask
    MuxBus { sel: PIdx, d: PIdx, wo: u32, out: PIdx },
    /// `_mux`, one pin per entry, named D[k]: out = D[sel]
    MuxEnt { sel: PIdx, din: Vec<PIdx>, out: PIdx },
    /// se2diff: OUTP = ENBL ? IN : 0, OUTN = ENBL ? ~IN&1 : 1 (ENBL defaults to 1)
    Se2Diff { inp: PIdx, enbl: PIdx, outp: PIdx, outn: PIdx },
    /// register-model steady state QP = D, QN = ~D&1 (dx, dr, der, ler; qn NO_PIN for reg/rg)
    QpD { d: PIdx, qp: PIdx, qn: PIdx },
    /// regs steady state: QP = IN_, QN = ~IN_ & ((1<<qn_w)-1)
    QpIn { inp: PIdx, qp: PIdx, qn: PIdx, qn_w: u32 },
    /// differential buffer (DG_DIFF_BFR): QP = DP, QN = DN
    Dbuf { dp: PIdx, dn: PIdx, qp: PIdx, qn: PIdx },
    /// update-pulse generators idle: QP = 0, QN = 1 (jk, ter)
    ZeroOne { qp: PIdx, qn: PIdx },
    /// rec without `state: true`: its existing DAT_BS/DATA pins mirror BS (0 without a BS pin)
    Rec { bs: PIdx, pins: Vec<PIdx> },
    /// dtct_zero (KM_DTCT_ZERO): ZERO = (D == 0)
    DtctZero { d: PIdx, zero: PIdx },
    /// `_csa`: sum = A ^ B ^ C', carry = majority(A,B,C') << 1 | cin, with the sign copy into
    /// SUM[n]; C' is C inverted (inv) or gated by ENBL (enbl != NO_PIN)
    Csa { a: PIdx, b: PIdx, c: PIdx, enbl: PIdx, inv: bool, cin: u64, sum: PIdx, cry: PIdx, n: u32 },
    /// `_cla`: t = A+B; S = (t+CI)&m, CO = (t+CI)>>n, G = t>>n, P = ((A|B)==m)
    /// `_cla`: S = (t+CI)&m, CO = (t+CI)>>n; G (gt) = t>>n, P (pp) = ((A|B)==m)
    Cla { a: PIdx, b: PIdx, ci: PIdx, s: PIdx, co: PIdx, gt: PIdx, pp: PIdx, n: u32 },
    /// `_inc`: t = A + CI (CI or INC, 0 if neither); S = t&m, CO = t>>n, PN = (A != m)
    Inc { a: PIdx, ci: PIdx, s: PIdx, co: PIdx, pn: PIdx, n: u32 },
    /// `_lut`: idx = sum(p[ins[j]] << j); each out = (table >> idx) & 1 (the cell's `inputs`, `table`)
    Lut { ins: Vec<PIdx>, outs: Vec<(PIdx, u64)> },
}

/// One combinational model pass over an instance's pin values, Python's lambda for Python's
/// dict: reads `p`, writes its outputs back into `p` (the caller deposits them on the nets).
pub fn run_model(k: &MKind, p: &mut [u64]) -> R<()> {
    let g = |i: PIdx| -> u64 { if i == NO_PIN { 0 } else { p[i as usize] } };
    let put = |p: &mut [u64], i: PIdx, v: u64| {
        if i != NO_PIN {
            p[i as usize] = v;
        }
    };
    match k {
        MKind::Gate { op, a, b, c, out } => {
            let (x, y, z) = (g(*a), g(*b), g(*c));
            let v = match op {
                GOp::Xor3 => x ^ y ^ z,
                GOp::Maj3 => (x & y) | (x & z) | (y & z),
                GOp::Xor2 => x ^ y,
                GOp::Xnor2 => !(x ^ y) & 1,
                GOp::Nand2 => !(x & y) & 1,
                GOp::Nor2 => !(x | y) & 1,
            };
            put(p, *out, v);
        }
        MKind::Buf { inp, out } => {
            let v = g(*inp);
            put(p, *out, v);
        }
        MKind::Inv { inp, out } => {
            let v = !g(*inp) & 1;
            put(p, *out, v);
        }
        MKind::Tilo { out } => put(p, *out, 0),
        MKind::Tihi { out } => put(p, *out, 1),
        MKind::MuxBus { sel, d, wo, out } => {
            let sh = g(*sel) as u32 * wo;
            let v = if sh >= 64 {
                0
            } else {
                g(*d) >> sh & if *wo >= 64 { u64::MAX } else { (1u64 << wo) - 1 }
            };
            put(p, *out, v);
        }
        MKind::MuxEnt { sel, din, out } => {
            let s = g(*sel) as usize;
            if s >= din.len() {
                return Err(format!("mux select {s} out of range ({} entries)", din.len()));
            }
            let v = g(din[s]);
            put(p, *out, v);
        }
        MKind::Se2Diff { inp, enbl, outp, outn } => {
            let e = if *enbl == NO_PIN { 1 } else { g(*enbl) };
            let iv = g(*inp);
            put(p, *outp, if e != 0 { iv } else { 0 });
            put(p, *outn, if e != 0 { !iv & 1 } else { 1 });
        }
        MKind::QpD { d, qp, qn } => {
            let v = g(*d);
            put(p, *qp, v);
            if *qn != NO_PIN {
                put(p, *qn, !v & 1);
            }
        }
        MKind::QpIn { inp, qp, qn, qn_w } => {
            let v = g(*inp);
            put(p, *qp, v);
            if *qn != NO_PIN {
                put(p, *qn, !v & if *qn_w >= 64 { u64::MAX } else { (1u64 << qn_w) - 1 });
            }
        }
        MKind::ZeroOne { qp, qn } => {
            put(p, *qp, 0);
            put(p, *qn, 1);
        }
        MKind::Rec { bs, pins } => {
            let v = g(*bs);
            for &i in pins {
                put(p, i, v);
            }
        }
        MKind::Dbuf { dp, dn, qp, qn } => {
            let (a, b) = (g(*dp), g(*dn));
            if *qp != NO_PIN {
                put(p, *qp, a);
            }
            if *qn != NO_PIN {
                put(p, *qn, b);
            }
        }
        MKind::DtctZero { d, zero } => {
            let v = u64::from(g(*d) == 0);
            put(p, *zero, v);
        }
        MKind::Csa { a, b, c, enbl, inv, cin, sum, cry, n } => {
            assert!(
                *n >= 1 && *n <= 63,
                "csa width {n}: the family limit is 1..=63 (Python's mask would overflow)"
            );
            let m = (1u64 << n) - 1;
            let (av, bv) = (g(*a), g(*b));
            let mut cv = g(*c);
            if *enbl != NO_PIN {
                let e = g(*enbl) != 0;
                cv = !(cv & if e { m } else { 0 }) & m;
            } else if *inv {
                cv = !cv & m;
            }
            let s = av ^ bv ^ cv;
            // SUM[n]: buffered copy of SUM[n-1] (sign), as _csa does
            let s = s | ((s >> (n - 1)) & 1) << n;
            put(p, *sum, s);
            put(p, *cry, ((av & bv) | (av & cv) | (bv & cv)) << 1 | cin);
        }
        MKind::Cla { a, b, ci, s, co, gt, pp, n } => {
            assert!(*n >= 1 && *n <= 63, "cla width {n}: the family limit is 1..=63");
            let m = (1u64 << n) - 1;
            let (av, bv) = (g(*a), g(*b));
            let t = av + bv;
            let tt = t + g(*ci);
            put(p, *s, tt & m);
            put(p, *co, tt >> n);
            put(p, *gt, t >> n);
            put(p, *pp, if (av | bv) == m { 1 } else { 0 });
        }
        MKind::Inc { a, ci, s, co, pn, n } => {
            let m = (1u64 << n) - 1;
            let av = g(*a);
            let t = av + g(*ci);
            put(p, *s, t & m);
            put(p, *co, t >> n);
            put(p, *pn, if av != m { 1 } else { 0 });
        }
        MKind::Lut { ins, outs } => {
            let mut ix = 0u64;
            for (j, i) in ins.iter().enumerate() {
                ix |= g(*i) << j;
            }
            for (o, t) in outs {
                put(p, *o, (t >> ix) & 1);
            }
        }
    }
    Ok(())
}

/// A sequential model (`SEQ`) with every pin role resolved: `out_*` give the pins the stored
/// value appears on, `next` is Python's `SEQ[m][1](p, st, w)` — the value loaded at the clock
/// edge from the register's input-pin slice `p` (the settled inputs, or the previous period's,
/// for a derived-clock load) and the currently stored state.
#[derive(Clone, Debug)]
pub enum SKind {
    Dx { d: PIdx, d0: PIdx, init: PIdx, qp: PIdx, qn: PIdx },
    Dr { d: PIdx, r: PIdx, qp: PIdx, qn: PIdx },
    Regs { inp: PIdx, set_: PIdx, init: PIdx, qp: PIdx, qn: PIdx, qn_w: u32 },
    Reg { d: PIdx, init: PIdx, qp: PIdx },
    Jk { j: PIdx, k: PIdx, r: PIdx, qp: PIdx, qn: PIdx },
    Der { d: PIdx, r: PIdx, qp: PIdx, qn: PIdx },
    Ter { t: PIdx, r: PIdx, qp: PIdx, qn: PIdx },
    /// DG_TDR_6X2: Q <= L ? LI : Q ^ T, R clears
    Tdr { l: PIdx, li: PIdx, t: PIdx, r: PIdx, qp: PIdx, qn: PIdx },
    Rg { d: PIdx, init: PIdx, qp: PIdx },
    Ler { d: PIdx, r: PIdx, l: PIdx, qp: PIdx, qn: PIdx },
    /// recorder (OUT_BUS20, OUT_BUS24: always @(negedge CLK) DATA <= BS): the stored bus on DATA and DAT_BS
    Rec { bs: PIdx, data: PIdx, dat_bs: PIdx },
}

fn pv(p: &[u64], i: PIdx) -> u64 {
    if i == NO_PIN {
        0
    } else {
        p[i as usize]
    }
}

impl SKind {
    pub fn id(&self) -> SeqId {
        match self {
            SKind::Dx { .. } => SeqId::Dx,
            SKind::Dr { .. } => SeqId::Dr,
            SKind::Regs { .. } => SeqId::Regs,
            SKind::Reg { .. } => SeqId::Reg,
            SKind::Jk { .. } => SeqId::Jk,
            SKind::Der { .. } => SeqId::Der,
            SKind::Ter { .. } => SeqId::Ter,
            SKind::Rg { .. } => SeqId::Rg,
            SKind::Ler { .. } => SeqId::Ler,
            SKind::Rec { .. } => SeqId::Rec,
            SKind::Tdr { .. } => SeqId::Tdr,
        }
    }
    pub fn qp_pin(&self) -> PIdx {
        match self {
            SKind::Dx { qp, .. } | SKind::Dr { qp, .. } | SKind::Regs { qp, .. }
            | SKind::Reg { qp, .. } | SKind::Jk { qp, .. } | SKind::Der { qp, .. }
            | SKind::Ter { qp, .. } | SKind::Tdr { qp, .. } | SKind::Rg { qp, .. } | SKind::Ler { qp, .. } => *qp,
            SKind::Rec { data, .. } => *data,
        }
    }
    /// A second pin that shows the stored value: the recorder's DAT_BS (no other model has one).
    pub fn qp2_pin(&self) -> PIdx {
        match self {
            SKind::Rec { dat_bs, .. } => *dat_bs,
            _ => NO_PIN,
        }
    }
    pub fn qn_pin(&self) -> PIdx {
        match self {
            SKind::Dx { qn, .. } | SKind::Dr { qn, .. } | SKind::Regs { qn, .. }
            | SKind::Jk { qn, .. } | SKind::Der { qn, .. } | SKind::Ter { qn, .. }
            | SKind::Tdr { qn, .. } | SKind::Ler { qn, .. } => *qn,
            _ => NO_PIN,
        }
    }
    /// SEQ[m][0](st, w): the stored value on QP, and its complement on QN (the KM_REGS banks
    /// mask QN to the QP width; reg and rg have no QN).
    pub fn q_value(&self, st: u64) -> u64 {
        st
    }
    pub fn qn_value(&self, st: u64) -> Option<u64> {
        if self.qn_pin() == NO_PIN {
            return None;
        }
        Some(match self {
            SKind::Regs { qn_w, .. } => {
                !st & if *qn_w >= 64 { u64::MAX } else { (1u64 << qn_w) - 1 }
            }
            _ => !st & 1,
        })
    }
    /// SEQ[m][1](p, st, w): what the register loads at the edge (diglib28_vl.v semantics).
    pub fn next(&self, p: &[u64], st: u64) -> u64 {
        match self {
            SKind::Dx { d, d0, init, .. } => {
                if pv(p, *init) != 0 {
                    pv(p, *d0)
                } else {
                    pv(p, *d)
                }
            }
            SKind::Dr { d, r, .. } | SKind::Der { d, r, .. } => {
                if pv(p, *r) != 0 {
                    0
                } else {
                    pv(p, *d)
                }
            }
            SKind::Regs { inp, set_, init, .. } => {
                if pv(p, *init) != 0 {
                    pv(p, *set_)
                } else {
                    pv(p, *inp)
                }
            }
            SKind::Reg { d, init, .. } => {
                if pv(p, *init) != 0 {
                    0
                } else {
                    pv(p, *d)
                }
            }
            SKind::Jk { j, k, r, .. } => {
                if pv(p, *r) != 0 {
                    0
                } else if st != 0 {
                    !pv(p, *k) & 1
                } else {
                    pv(p, *j)
                }
            }
            SKind::Ter { t, r, .. } => {
                if pv(p, *r) != 0 {
                    0
                } else {
                    st ^ pv(p, *t)
                }
            }
            SKind::Rg { d, init, .. } => {
                if pv(p, *init) != 0 {
                    0
                } else {
                    pv(p, *d)
                }
            }
            SKind::Ler { d, r, l, .. } => {
                if pv(p, *r) != 0 || pv(p, *l) != 0 {
                    pv(p, *d)
                } else {
                    st
                }
            }
            SKind::Rec { bs, .. } => pv(p, *bs),
            SKind::Tdr { l, li, t, r, .. } => {
                if pv(p, *r) != 0 {
                    0
                } else if pv(p, *l) != 0 {
                    pv(p, *li)
                } else {
                    st ^ pv(p, *t)
                }
            }
        }
    }
    /// The power-up source pin (read from the period's INPUTS, as arch_netlist.py does).
    pub fn powerup(&self) -> Option<PIdx> {
        match self {
            SKind::Dx { d0, .. } => Some(*d0),
            SKind::Regs { set_, .. } if *set_ != NO_PIN => Some(*set_), // no SET_ pin: starts at 0
            SKind::Ler { d, .. } => Some(*d),
            _ => None,
        }
    }
}

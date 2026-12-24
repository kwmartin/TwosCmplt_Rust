//! Unit tests for the structural simulator (`src/archsim/*`): small netlists built from real
//! std28_lib symbols and models, checked by hand — the semantics the four family ports must
//! share. The full gate (every SimLib structural netlist, 200 periods, both modes, plus the
//! gate-level pass) is the CarrySave-side comparison of Python `Struct` against the
//! `archsim_run` binary, the protocol of `lib/swift_struct.py` / `lib/julia_struct.py`; these
//! tests pin the rules those runs prove equal, on cells small enough to reason about:
//! the combinational pass, the clocked period (loads, clears, power-up), the two-phase Moore
//! rule, structural bodies recursing with their own state, and the wire protocol itself.
//! Every test skips with a notice when the std28_lib root is absent.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use twoscmplt_lib::archsim::{hex_to_limbs, model_names, State, Struct, STD28_DEF};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let d = std::env::temp_dir().join(format!(
        "archsim_unit_{tag}_{}_{n}",
        std::process::id()
    ));
    fs::create_dir_all(&d).expect("temp dir");
    d
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, text).expect("write netlist");
    p
}

fn std28_here() -> bool {
    Path::new(STD28_DEF).exists()
}

fn skip_without_std28(name: &str) -> bool {
    if std28_here() {
        false
    } else {
        eprintln!("skipped {name}: {STD28_DEF} not present");
        true
    }
}

/// One period's input values, aligned with a netlist's `inputs` order.
fn ins(vals: &[(&str, &str)]) -> Vec<Vec<u64>> {
    vals.iter()
        .map(|(_, h)| hex_to_limbs(h).unwrap())
        .collect()
}

fn refs(v: &[Vec<u64>]) -> Vec<&[u64]> {
    v.iter().map(Vec::as_slice).collect()
}

/// Run whole periods and keep the named nets, as hex text (the wire protocol's rows).
fn rows(s: &Struct, seq: &[Vec<Vec<u64>>], names: &[&str]) -> Vec<Vec<String>> {
    let owned: Vec<String> = names.iter().map(|n| n.to_string()).collect();
    s.run_cycles(seq, Some(&owned), None).expect("run_cycles")
}

// ---- 1. the combinational pass (Python Struct.run) -------------------------------------------

#[test]
fn combinational_run() {
    if skip_without_std28("combinational_run") {
        return;
    }
    let dir = tmp("comb");
    let yml = write(
        &dir,
        "tst_comb.yml",
        r#"block: {name: TST_COMB}
inputs:
  - {name: X, width: 8}
  - {name: CI, width: 1}
outputs:
  - {name: S, width: 8}
  - {name: CO_n, width: 1}
  - {name: N1, width: 1}
  - {name: N2, width: 1}
cells:
  CLA8: {sym: km_lib/sym/CLA8.sym, model: cla}
  EXOR1_2X1: {sym: diglib28/sym/EXOR1_2X1.sym, model: xor2}
  INV4_1X1: {sym: diglib28/sym/INV4_1X1.sym, model: inv}
instances:
  - {name: ADD, cell: CLA8, level: 0,
     pins: {A: "{8{X[0]}}", B: "8'b10101010", CI: CI, S: "S[7:0]", CO: CO_n, G: G_n, P: P_n}}
  - {name: X1, cell: EXOR1_2X1, level: 0, pins: {A: "X[7]", B: "X[3]", OUT: N1}}
  - {name: I1, cell: INV4_1X1, level: 0, pins: {IN: N1, OUT: N2}}
"#,
    );
    let s = Struct::new(&yml, true).expect("load");
    // X = 0xFF, CI = 1: A = 0xFF, B = 8'b10101010 read LSB-first is 0xAA = 170,
    // S = (255 + 170 + 1) & 255 = 170, CO = 426 >> 8 = 1, N1 = X[7]^X[3] = 0, N2 = 1
    let r = s.run(&refs(&ins(&[("X", "ff"), ("CI", "1")]))).unwrap();
    let at = |nm: &str| s.net_limbs(&r, nm).unwrap();
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("S")), "aa");
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("CO_n")), "1");
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("P_n")), "1"); // (0xFF|0xAA) == 0xFF
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("G_n")), "1"); // (0xFF+0xAA) >> 8
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("N1")), "0");
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("N2")), "1");
    // X = 0x00, CI = 0: S = 170, CO = 0, P = 0 (0x00 | 0xAA != 0xFF), G = 0
    let r = s.run(&refs(&ins(&[("X", "0"), ("CI", "0")]))).unwrap();
    let at = |nm: &str| s.net_limbs(&r, nm).unwrap();
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("S")), "aa");
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("CO_n")), "0");
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("P_n")), "0");
    assert_eq!(twoscmplt_lib::archsim::limbs_to_hex(&at("G_n")), "0");
    // the signed accessor: S as two's complement over 8 bits
    assert_eq!(s.signed_name(&at("S"), "S").unwrap(), -86i128); // 170 - 256
}

// ---- 2. the clocked period: loads, clear, power-up (Python Struct.step) ----------------------

#[test]
fn clocked_step() {
    if skip_without_std28("clocked_step") {
        return;
    }
    let dir = tmp("seq");
    let yml = write(
        &dir,
        "tst_seq.yml",
        r#"block: {name: TST_SEQ}
inputs:
  - {name: D, width: 1}
  - {name: R, width: 1}
  - {name: CLK, width: 1}
  - {name: INIT24, width: 1}
  - {name: SET24, width: 24}
  - {name: IN24, width: 24}
  - {name: INITX, width: 1}
  - {name: D0, width: 1}
outputs:
  - {name: QA, width: 1}
  - {name: QP24, width: 24}
  - {name: QX, width: 1}
cells:
  DR_3X2: {sym: diglib28/sym/DR_3X2.sym, model: dr, state: true}
  KM_REGS24: {sym: km_lib/sym/KM_REGS24.sym, model: regs, state: true}
  DX_4X2: {sym: diglib28/sym/DX_4X2.sym, model: dx, state: true}
instances:
  - {name: RA, cell: DR_3X2, level: 0,
     pins: {D: D, R: R, CLK: CLK, QP: QA, QN: QAn}}
  - {name: RG, cell: KM_REGS24, level: 0,
     pins: {CLK: CLK, INIT: INIT24, IN_: "IN24[23:0]", QP: "QP24[23:0]", QN: "QN24[23:0]", SET_: "SET24[23:0]"}}
  - {name: RX, cell: DX_4X2, level: 0,
     pins: {D: D, INIT: INITX, D0: D0, CLK: CLK, QP: QX, QN: QXN}}
"#,
    );
    let s = Struct::new(&yml, true).expect("load");
    // Period 1 (power-up, empty state): DX starts at D0 = 1, the KM_REGS bank at SET_ =
    // 0x123456, DR at 0; INIT24 high holds the bank at SET_ through the period.
    // Period 2: INIT24 low, IN24 = 0xABCDE loads at the edge; D = 1 loads into RA and RX.
    // Period 3: R = 1 clears RA within the period (QP shows 0) and loads 0 at the edge.
    // Period 4: everything back to 0 inputs; the registers hold what period 3 loaded.
    let seq = vec![
        ins(&[
            ("D", "0"), ("R", "0"), ("CLK", "0"), ("INIT24", "1"),
            ("SET24", "123456"), ("IN24", "0"), ("INITX", "0"), ("D0", "1"),
        ]),
        ins(&[
            ("D", "1"), ("R", "0"), ("CLK", "1"), ("INIT24", "0"),
            ("SET24", "0"), ("IN24", "abcdef"), ("INITX", "0"), ("D0", "0"),
        ]),
        ins(&[
            ("D", "0"), ("R", "1"), ("CLK", "0"), ("INIT24", "0"),
            ("SET24", "0"), ("IN24", "0"), ("INITX", "0"), ("D0", "0"),
        ]),
        ins(&[
            ("D", "0"), ("R", "0"), ("CLK", "1"), ("INIT24", "0"),
            ("SET24", "0"), ("IN24", "0"), ("INITX", "1"), ("D0", "0"),
        ]),
    ];
    let got = rows(&s, &seq, &["QA", "QP24", "QX"]);
    // period 1: power-up values on the outputs; the edges load D=0 (RA, RX), SET_ (bank)
    assert_eq!(got[0], vec!["0".to_string(), "123456".to_string(), "1".to_string()]);
    // period 2: RA = 0 still; the bank still shows SET_ (loaded at period 1's edge); RX = 0 —
    // the power-up value showed only IN period 1, and period 1's edge loaded D = 0 (INITX low)
    assert_eq!(got[1], vec!["0".to_string(), "123456".to_string(), "0".to_string()]);
    // period 3: RA cleared by R within the period (0), bank = IN24 of period 2 = abcdef,
    // RX = 1 (period 2's D loaded); R loads 0 at the edge
    assert_eq!(got[2], vec!["0".to_string(), "abcdef".to_string(), "1".to_string()]);
    // period 4: RA = 0 (cleared at period 3's edge), bank = 0 (period 3's IN24),
    // RX = 0 (period 3's D); INITX high in period 4 would load D0 = 0 at the edge
    assert_eq!(got[3], vec!["0".to_string(), "0".to_string(), "0".to_string()]);
    // steps mode: every period from the empty state (period 1 alone, twice)
    let owned: Vec<String> = ["QA", "QP24", "QX"].iter().map(|n| n.to_string()).collect();
    let st = s.run_steps(&seq[..1], Some(&owned)).unwrap();
    assert_eq!(st[0], got[0]);
    let _ = State::default(); // State is chainable from outside; run_cycles does it internally
}

// ---- 2b. the recorder, a register bank without SET_, and the zero detector -------------------

#[test]
fn recorder_bank_without_set_and_zero_detector() {
    if skip_without_std28("recorder_bank_without_set_and_zero_detector") {
        return;
    }
    let dir = tmp("rec");
    let yml = write(
        &dir,
        "tst_rec.yml",
        r#"block: {name: TST_REC}
inputs:
  - {name: CLK, width: 1}
  - {name: INIT, width: 1}
  - {name: D, width: 24}
outputs:
  - {name: DAT, width: 24}
  - {name: QP, width: 18}
  - {name: QN, width: 18}
  - {name: Z, width: 1}
cells:
  OUT_BUS24: {sym: km_lib/sym/OUT_BUS24.sym, model: rec, state: true}
  KM_REGS18: {sym: km_lib/sym/KM_REGS18.sym, model: regs, state: true}
  KM_DTCT_ZERO: {sym: km_lib/sym/KM_DTCT_ZERO.sym, model: dtct_zero}
instances:
  - {name: BS, cell: OUT_BUS24, level: 0, pins: {BS: "D[23:0]", CLK: CLK, DAT_BS: "DAT[23:0]"}}
  - {name: RG, cell: KM_REGS18, level: 0,
     pins: {CLK: CLK, INIT: INIT, IN_: "D[17:0]", QP: "QP[17:0]", QN: "QN[17:0]"}}
  - {name: DZ, cell: KM_DTCT_ZERO, level: 0, pins: {D: "D[7:0]", ZERO: Z}}
"#,
    );
    let s = Struct::new(&yml, true).expect("load");
    let seq = vec![
        ins(&[("CLK", "0"), ("INIT", "0"), ("D", "abcd00")]),
        ins(&[("CLK", "0"), ("INIT", "0"), ("D", "012301")]),
        ins(&[("CLK", "0"), ("INIT", "1"), ("D", "3ffff")]),
        ins(&[("CLK", "0"), ("INIT", "0"), ("D", "0")]),
    ];
    let got = rows(&s, &seq, &["DAT", "QP", "QN", "Z"]);
    // The recorder and the bank show the bus of the period before (0 at power-up); INIT high holds the bank at 0
    // within the period and loads 0 at the edge, since KM_REGS18 has no SET_; ZERO = (D[7:0] == 0), no delay.
    assert_eq!(got[0], ["0", "0", "3ffff", "1"]);
    assert_eq!(got[1], ["abcd00", "3cd00", "32ff", "0"]);
    assert_eq!(got[2], ["12301", "0", "3ffff", "0"]);
    assert_eq!(got[3], ["3ffff", "0", "3ffff", "1"]);
}

// ---- 3. the two-phase Moore rule: a state-flagged body vs the same body unflagged -----------

const CHILD_YML: &str = r#"block: {name: CHILD}
inputs:
  - {name: D, width: 4}
  - {name: R, width: 1}
  - {name: CLK, width: 1}
outputs:
  - {name: Q, width: 4}
cells:
  DR_3X2: {sym: diglib28/sym/DR_3X2.sym, model: dr, state: true}
  EXOR1_2X1: {sym: diglib28/sym/EXOR1_2X1.sym, model: xor2}
instances:
  - {name: "RA[3:0]", cell: DR_3X2, level: 0,
     pins: {D: "D[3:0]", R: R, CLK: CLK, QP: "QQ[3:0]", QN: "QQN[3:0]"}}
  - {name: "XO[3:0]", cell: EXOR1_2X1, level: 1, pins: {A: "QQ[3:0]", B: "D[3:0]", OUT: "Q[3:0]"}}
"#;

fn parent_yml(dir: &Path, state_flag: bool) -> PathBuf {
    let cell = if state_flag {
        "CHILD: {file: child.yml, state: true}"
    } else {
        "CHILD: {file: child.yml}"
    };
    write(
        dir,
        if state_flag { "parent_moore.yml" } else { "parent_plain.yml" },
        &format!(
            r#"block: {{name: {}}}
inputs:
  - {{name: D, width: 4}}
  - {{name: R, width: 1}}
  - {{name: CLK, width: 1}}
outputs:
  - {{name: Q, width: 4}}
cells:
  {}
instances:
  - {{name: C1, cell: CHILD, level: 0,
     pins: {{D: "D[3:0]", R: R, CLK: CLK, Q: "Q[3:0]"}}}}
"#,
            if state_flag { "P_MOORE" } else { "P_PLAIN" },
            cell
        ),
    )
}

/// One child body, two parents. Unflagged, the body is a sub-step plan: the period's Q is the
/// body's own settled logic, Q = QQ xor D with the state loaded from D at the edge. Flagged
/// `state: true`, the body is a MOORE child: while the parent's period settles, the body sees
/// EMPTY inputs (Python's `sub.step({}, state)`), so Q = QQ alone — its stored state only — and
/// the inputs reach the next state in the phase after settling. D = 5 (0b0101) in both periods:
///   plain: period 1 Q = 0 xor 5 = 5 (state 0 at power-up); period 2 Q = 5 xor 5 = 0 (the edge
///          loaded D at period 1)
///   Moore: period 1 Q = 0 (state only); period 2 Q = 5 (state loaded at period 1's edge)
#[test]
fn moore_two_phase() {
    if skip_without_std28("moore_two_phase") {
        return;
    }
    let d5 = ins(&[("D", "5"), ("R", "0"), ("CLK", "1")]);
    for (flag, expect) in [(false, vec![vec!["5"], vec!["0"]]), (true, vec![vec!["0"], vec!["5"]])] {
        let dir = tmp(if flag { "moore" } else { "plain" });
        write(&dir, "child.yml", CHILD_YML);
        let yml = parent_yml(&dir, flag);
        let s = Struct::new(&yml, true).expect("load");
        let got = rows(&s, &[d5.clone(), d5.clone()], &["Q"]);
        assert_eq!(
            got.iter().map(|r| r[0].clone()).collect::<Vec<_>>(),
            expect.into_iter().map(|v| v[0].to_string()).collect::<Vec<_>>(),
            "parent {} Q rows",
            if flag { "Moore" } else { "plain" }
        );
    }
}

// ---- 4. the wire protocol (archsim_run binary: JSON request in, hex rows out) -----------------

const COMB_YML: &str = r#"block: {name: TST_COMB2}
inputs:
  - {name: X, width: 8}
  - {name: CI, width: 1}
outputs:
  - {name: S, width: 8}
  - {name: CO, width: 1}
cells:
  CLA8: {sym: km_lib/sym/CLA8.sym, model: cla}
instances:
  - {name: ADD, cell: CLA8, level: 0,
     pins: {A: "{8{X[0]}}", B: "8'b10101010", CI: CI, S: "S[7:0]", CO: CO, G: G_n, P: P_n}}
"#;

#[test]
fn wire_protocol() {
    if skip_without_std28("wire_protocol") {
        return;
    }
    let dir = tmp("wire");
    let yml = write(&dir, "tst_comb2.yml", COMB_YML);
    let bin = env!("CARGO_BIN_EXE_archsim_run");
    let req = dir.join("req.json");
    let out = dir.join("out.txt");
    // cycles mode with a save list: the header is the requested names, values hex rows
    fs::write(
        &req,
        format!(
            r#"{{"yml": "{}", "use_models": true, "mode": "cycles", "save": ["S", "CO"],
                "inputs": [{{"X": "ff", "CI": "1"}}, {{"X": "0", "CI": "0"}}]}}"#,
            yml.display()
        ),
    )
    .unwrap();
    let r = std::process::Command::new(bin)
        .arg(&req)
        .arg(&out)
        .output()
        .expect("run the binary");
    assert!(r.status.success(), "binary failed: {}", String::from_utf8_lossy(&r.stderr));
    let text = fs::read_to_string(&out).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next().unwrap(), "S CO"); // the save list's order, as Swift's runRequest keeps it
    assert_eq!(lines.next().unwrap(), "aa 1"); // (255 + 170 + 1) & 255 = 170, carry 1
    assert_eq!(lines.next().unwrap(), "aa 0");
    assert!(lines.next().is_none(), "exactly the requested rows");
    // steps mode from the empty state, every net sorted: the header is the full net list
    fs::write(
        &req,
        format!(
            r#"{{"yml": "{}", "mode": "steps", "save": null,
                "inputs": [{{"X": "ff", "CI": "1"}}, {{"X": "0", "CI": "0"}}]}}"#,
            yml.display()
        ),
    )
    .unwrap();
    let r = std::process::Command::new(bin).arg(&req).arg(&out).output().unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let text2 = fs::read_to_string(&out).unwrap();
    let mut lines = text2.lines();
    assert_eq!(lines.next().unwrap(), "CI CO G_n P_n S X");
    assert_eq!(lines.next().unwrap(), "1 1 1 1 aa ff");
    assert_eq!(lines.next().unwrap(), "0 0 0 0 aa 0");
    // an unknown save net is refused before simulating, as Swift's runRequest refuses
    fs::write(
        &req,
        format!(r#"{{"yml": "{}", "save": ["NOPE"], "inputs": []}}"#, yml.display()),
    )
    .unwrap();
    let r = std::process::Command::new(bin).arg(&req).arg(&out).output().unwrap();
    assert!(!r.status.success());
    let err = String::from_utf8_lossy(&r.stderr).to_string();
    assert!(err.contains("has no net NOPE"), "stderr was: {err}");
    // --models lists exactly the port's model names
    let r = std::process::Command::new(bin).arg("--models").output().unwrap();
    assert!(r.status.success());
    assert_eq!(
        String::from_utf8_lossy(&r.stdout).trim(),
        model_names().join(" ")
    );
}

// ---- 5. refusals: the load-time checks Python's __init__ makes --------------------------------

fn expect_err(yml_text: &str, tag: &str, needle: &str) {
    let dir = tmp(tag);
    let p = write(&dir, "bad.yml", yml_text);
    let e = Struct::new(&p, true).err().expect("must refuse");
    assert!(e.contains(needle), "error {e:?} does not contain {needle:?}");
}

#[test]
fn refusals() {
    if skip_without_std28("refusals") {
        return;
    }
    // a net driven by two instances (the parallel-buffer exception is for identical buffers only)
    expect_err(
        r#"block: {name: BAD_DBL}
inputs:
  - {name: X, width: 1}
outputs:
  - {name: Y, width: 1}
cells:
  INV4_1X1: {sym: diglib28/sym/INV4_1X1.sym, model: inv}
instances:
  - {name: I1, cell: INV4_1X1, level: 0, pins: {IN: X, OUT: Y}}
  - {name: I2, cell: INV4_1X1, level: 0, pins: {IN: X, OUT: Y}}
"#,
        "dbl",
        "driven twice",
    );
    // an output bit no instance drives
    expect_err(
        r#"block: {name: BAD_UNDRIVEN}
inputs:
  - {name: X, width: 1}
outputs:
  - {name: Y, width: 1}
cells:
  INV4_1X1: {sym: diglib28/sym/INV4_1X1.sym, model: inv}
instances:
  - {name: I1, cell: INV4_1X1, level: 0, pins: {IN: X, OUT: Zz}}
"#,
        "undriven",
        "not driven",
    );
    // an unknown model name
    expect_err(
        r#"block: {name: BAD_MODEL}
inputs: []
outputs: []
cells:
  FOO: {sym: diglib28/sym/INV4_1X1.sym, model: bogus}
instances: []
"#,
        "model",
        "unknown model 'bogus'",
    );
    // a net read before the instance list order drives it
    expect_err(
        r#"block: {name: BAD_ORDER}
inputs:
  - {name: X, width: 1}
outputs:
  - {name: Y, width: 1}
cells:
  INV4_1X1: {sym: diglib28/sym/INV4_1X1.sym, model: inv}
  EXOR1_2X1: {sym: diglib28/sym/EXOR1_2X1.sym, model: xor2}
instances:
  - {name: E1, cell: EXOR1_2X1, level: 0, pins: {A: Zz, B: X, OUT: Y}}
  - {name: I1, cell: INV4_1X1, level: 0, pins: {IN: X, OUT: Zz}}
"#,
        "order",
        "used before it is driven",
    );
    // a state cell with neither a structural body nor a SEQ model, as used by an instance
    expect_err(
        r#"block: {name: BAD_STATE}
inputs:
  - {name: X, width: 1}
outputs:
  - {name: Y, width: 1}
cells:
  TILO2: {sym: diglib28/sym/TI_LO.sym, model: tilo, state: true}
instances:
  - {name: T1, cell: TILO2, level: 0, pins: {OUT: Y}}
"#,
        "state",
        "state cell needs a structural body or a SEQ model",
    );
    // gate level (use_models = false): a cell with neither a model nor a structural body is
    // refused when the run reaches it (a model-only cell still runs — Python's condition is
    // 'model' in cell and (use_models or 'file' not in cell), so the gate level only forces
    // structural recursion for cells that HAVE a body)
    let dir = tmp("gate");
    let yml = write(
        &dir,
        "nomodel.yml",
        r#"block: {name: TST_NOMODEL}
inputs: []
outputs:
  - {name: Y, width: 1}
cells:
  TILO2: {sym: diglib28/sym/TI_LO.sym}
instances:
  - {name: T1, cell: TILO2, level: 0, pins: {OUT: Y}}
"#,
    );
    let s = Struct::new(&yml, false).expect("gate level loads");
    let e = s
        .run(&[])
        .expect_err("the run must refuse a cell with neither model nor body");
    assert!(e.contains("neither a model nor a structural body"), "{e}");
}

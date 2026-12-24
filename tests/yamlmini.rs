//! Unit tests for the minimal YAML reader (`src/yamlmini.rs`): the features the SimLib
//! structural netlists use, and the refusals of the ones they do not.

use twoscmplt_lib::yamlmini::{load, Y};

fn ok(text: &str) -> Y {
    match load(text) {
        Ok(y) => y,
        Err(e) => panic!("parse failed: {e}\nin:\n{text}"),
    }
}

#[test]
fn scalars_and_types() {
    let y = ok("i: 42\nneg: -7\nplus: +3\nf: 1.5\nt: true\nT: TRUE\nyn: yes\noff1: OFF\n\
                nul: ~\nnul2: null\nempty:\ns: hello world\nh: ab#cd\nhc: x # comment\n");
    assert_eq!(y.mi("i"), Some(42));
    assert_eq!(y.mi("neg"), Some(-7));
    assert_eq!(y.mi("plus"), Some(3));
    assert_eq!(y.get("f"), Some(&Y::F(1.5)));
    assert_eq!(y.mt("t"), true);
    assert_eq!(y.mt("T"), true);
    assert_eq!(y.mt("yn"), true);
    assert_eq!(y.mt("off1"), false);
    assert_eq!(y.get("nul"), Some(&Y::Null));
    assert_eq!(y.get("nul2"), Some(&Y::Null));
    assert_eq!(y.get("empty"), Some(&Y::Null));
    assert_eq!(y.ms("s"), Some("hello world"));
    assert_eq!(y.ms("h"), Some("ab#cd")); // '#' inside a word is part of it
    assert_eq!(y.ms("hc"), Some("x")); // ' #' starts a comment
}

#[test]
fn quoted_scalars() {
    let y = ok(r#"sq: 'it''s ok'
dq: "a\"b\\c"
br: "CRY[24:0] out"
bx: "RC[15:0][23:0]"
hash: "a # b""#);
    assert_eq!(y.ms("sq"), Some("it's ok"));
    assert_eq!(y.ms("dq"), Some("a\"b\\c"));
    assert_eq!(y.ms("br"), Some("CRY[24:0] out"));
    assert_eq!(y.ms("bx"), Some("RC[15:0][23:0]"));
    assert_eq!(y.ms("hash"), Some("a # b"));
}

#[test]
fn multiline_flow_map() {
    let y = ok(r#"instances:
  - {name: GENR, cell: KM_COEFF_GEN5, level: 1, pins: {COEF: "RCOEF[19:0]", UPD: "UPD",
       INIT: "INITK", CLK: "CLKB", D: "RC[15:0][23:0]"},
     note: "RC[k] = k*RCOEF"}
  - {name: BUF_0, cell: BUF20_1X1, level: 0, pins: {IN: "CLK", OUT: "CLKB"}}
bench: {protocol: clocked, init: [INIT, INITK], fixed: {RCOEF: 402769}}
"#);
    let insts = y.get("instances").unwrap().as_seq().unwrap();
    assert_eq!(insts.len(), 2);
    assert_eq!(insts[0].ms("name"), Some("GENR"));
    assert_eq!(insts[0].mi("level"), Some(1));
    assert_eq!(insts[0].get("pins").unwrap().ms("D"), Some("RC[15:0][23:0]"));
    assert_eq!(insts[0].ms("note"), Some("RC[k] = k*RCOEF"));
    assert_eq!(insts[1].get("pins").unwrap().ms("IN"), Some("CLK"));
    let b = y.get("bench").unwrap();
    assert_eq!(b.ms("protocol"), Some("clocked"));
    assert_eq!(b.get("init").unwrap().as_seq().unwrap()[0].as_str(), Some("INIT"));
    assert_eq!(b.get("fixed").unwrap().mi("RCOEF"), Some(402769));
}

#[test]
fn nested_styles() {
    // a block mapping whose value ends on its line, a same-column sequence under a key,
    // a deeper block map and a deeper sequence under keys
    let y = ok("a:\nb: 1\nc:\n  d: 2\n  e:\n  - f\ne3: 3\nempty_flow: {}\nlist_flow: []\n");
    assert_eq!(y.get("a"), Some(&Y::Null));
    assert_eq!(y.mi("b"), Some(1));
    assert_eq!(y.get("c").unwrap().mi("d"), Some(2));
    assert_eq!(y.get("c").unwrap().get("e").unwrap().as_seq().unwrap()[0].as_str(), Some("f"));
    assert_eq!(y.mi("e3"), Some(3));
    assert_eq!(y.get("empty_flow"), Some(&Y::Map(vec![])));
    assert_eq!(y.get("list_flow"), Some(&Y::Seq(vec![])));
}

#[test]
fn seq_of_block_maps() {
    let y = ok("- name: A\n  width: 20\n- name: B\n  width: 3\n");
    let s = y.as_seq().unwrap();
    assert_eq!(s.len(), 2);
    assert_eq!(s[0].ms("name"), Some("A"));
    assert_eq!(s[0].mi("width"), Some(20));
    assert_eq!(s[1].ms("name"), Some("B"));
    assert_eq!(s[1].mi("width"), Some(3));
}

#[test]
fn duplicate_keys_last_wins() {
    let y = ok("k: 1\nj: 0\nk: 2\n");
    assert_eq!(y.get("k").unwrap().clone(), Y::I(2));
    let Y::Map(pairs) = &y else { panic!("not a map") };
    assert_eq!(pairs.len(), 2);
}

#[test]
fn comments_and_separator() {
    let y = ok("---\n# lead comment\n\na: 1  # trailing\n# middle\nb: two\n");
    assert_eq!(y.mi("a"), Some(1));
    assert_eq!(y.ms("b"), Some("two"));
}

#[test]
fn rejects_unsupported_features() {
    assert!(load("a: &x 1").is_err());
    assert!(load("a: *x").is_err());
    assert!(load("a: !tag 1").is_err());
    assert!(load("a: |\n  text\n").is_err());
    assert!(load("a: 'unterminated\n").is_err());
    assert!(load("a: {b: 1\n").is_err());
    assert!(load("a: 1\n  b: 2\n").is_err());
    assert!(load("key:value\n").is_err()); // PyYAML: no space after ':' is one scalar, not a pair
}

#[test]
fn real_netlist_parses() {
    let path = "/home/Dropbox/programming/Python/CarrySave/dsp/cmplx/cmplx_fltr3e.yml";
    if !std::path::Path::new(path).exists() {
        eprintln!("skipped: {path} not present on this machine");
        return;
    }
    let text = std::fs::read_to_string(path).unwrap();
    let y = ok(&text);
    let insts = y.get("instances").unwrap().as_seq().unwrap();
    let names: Vec<Option<&str>> = insts.iter().map(|v| v.ms("name")).collect();
    for want in ["BUF_0", "GENR", "GENQ", "FLTR"] {
        assert!(names.contains(&Some(want)), "instance {want} not found in {names:?}");
    }
    let fltr = insts.iter().find(|v| v.ms("name") == Some("FLTR")).unwrap();
    assert_eq!(fltr.get("pins").unwrap().ms("CLK"), Some("CLKB"));
    assert_eq!(fltr.get("pins").unwrap().ms("XR"), Some("XR[19:0]"));
    let cells = y.get("cells").unwrap();
    assert!(cells.get("CMPLX_FLTR3D").unwrap().mt("state")); // state: true, as Python reads it
    assert_eq!(cells.get("CMPLX_FLTR3D").unwrap().ms("file"), Some("cmplx_fltr3d.yml"));
}
#[test]
fn quoted_words_stay_strings_in_flows() {
    // The km_scrmblr.yml lesson: a quoted scalar is ALWAYS a string — "ON" is the name of a
    // net, ON (plain) is the PyYAML 1.1 boolean. Only plain scalars go through infer().
    let y = ok(r#"m: {a: "ON", b: "off", c: "123", d: ON, e: 123, f: "true"}
s: ["ON", off, "7", 7]
"#);
    let m = y.get("m").unwrap();
    assert_eq!(m.ms("a"), Some("ON"));
    assert_eq!(m.ms("b"), Some("off"));
    assert_eq!(m.ms("c"), Some("123"));
    assert_eq!(m.mt("d"), true);
    assert_eq!(m.mi("e"), Some(123));
    assert_eq!(m.ms("f"), Some("true"));
    let s = y.get("s").unwrap().as_seq().unwrap();
    assert_eq!(s[0].as_str(), Some("ON"));
    assert_eq!(s[1].as_b(), Some(false)); // plain `off` is the PyYAML boolean false
    assert_eq!(s[2].as_str(), Some("7"));
    assert_eq!(s[3].as_i(), Some(7));
}
#[test]
fn flow_collection_on_its_own_line() {
    // a cell without inputs, as CarrySave tools/port_bench.py writes it
    let y = ok("inputs:\n  []\ncells:\n  {A: {model: tihi}}\nnext: 1\n");
    assert_eq!(y.get("inputs").unwrap().as_seq().unwrap().len(), 0);
    assert_eq!(y.get("cells").unwrap().get("A").unwrap().ms("model"), Some("tihi"));
    assert_eq!(y.mi("next"), Some(1));
}

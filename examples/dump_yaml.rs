//! dump_yaml — debugging aid: print the top-level structure of a YAML file as yamlmini sees it.
//!   cargo run --example dump_yaml -- FILE.yml [KEY]
use twoscmplt_lib::yamlmini::{load, Y};
fn show(y: &Y, indent: usize, cap: usize) {
    match y {
        Y::Map(p) => {
            for (k, v) in p.iter().take(cap) {
                println!("{}{:>2}: {}", " ".repeat(indent), k, kind(v));
                if matches!(v, Y::Map(_) | Y::Seq(_)) && indent < 8 {
                    show(v, indent + 2, cap);
                }
            }
        }
        Y::Seq(v) => {
            for (i, it) in v.iter().take(cap).enumerate() {
                println!("{}[{i}] {}", " ".repeat(indent), kind(it));
                if matches!(it, Y::Map(_) | Y::Seq(_)) && indent < 8 {
                    show(it, indent + 2, cap);
                }
            }
        }
        _ => {}
    }
}
fn kind(y: &Y) -> String {
    match y {
        Y::Map(p) => format!("map({})", p.len()),
        Y::Seq(v) => format!("seq({})", v.len()),
        Y::S(s) => format!("str({s:?})"),
        Y::I(i) => format!("int({i})"),
        Y::F(f) => format!("float({f})"),
        Y::B(b) => format!("bool({b})"),
        Y::Null => "null".to_string(),
    }
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("read");
    match load(&text) {
        Ok(y) => {
            if let Some(key) = args.get(2) {
                if let Some(v) = y.get(key) {
                    println!("{key} = {}", kind(v));
                    show(v, 0, 12);
                } else {
                    println!("no key {key}");
                }
            } else {
                show(&y, 0, 12);
            }
        }
        Err(e) => println!("PARSE ERROR: {e}"),
    }
}

//! archsim_gen: writes src/archsim/generated.rs, the generated evaluate of every cell of the netlists
//! listed in archsim_gen.txt (crate root; one YAML path a line, '#' comments) and of every body
//! they use (src/archsim/codegen.rs). Rebuild afterwards (`cargo build --release`).
//!
//!   cargo run --release --bin archsim_gen [YML ...]   (extra YAML files are added to the list)

use std::path::Path;
use twoscmplt_lib::archsim::{codegen, Struct};

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let list = root.join("archsim_gen.txt");
    let mut ymls: Vec<String> = std::fs::read_to_string(&list)
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let extra: Vec<String> = std::env::args().skip(1).collect();
    if !extra.is_empty() {
        for e in extra {
            let p = std::fs::canonicalize(&e).unwrap_or_else(|err| panic!("{e}: {err}"));
            let p = p.to_string_lossy().to_string();
            if !ymls.contains(&p) {
                ymls.push(p);
            }
        }
        let head = "# YAML files whose cells get generated code (src/archsim/generated.rs); archsim_gen YML adds one, then rebuild\n";
        std::fs::write(&list, format!("{head}{}\n", ymls.join("\n"))).expect("writing archsim_gen.txt");
    }
    let mut roots = Vec::new();
    for y in ymls.iter() {
        match Struct::new(y, true) {
            Ok(s) => roots.push(s),
            Err(e) => {
                eprintln!("archsim_gen: {y}: {e}");
                std::process::exit(1);
            }
        }
    }
    let (src, cells, skipped) = codegen::generate(&roots);
    for s in skipped.iter() {
        eprintln!("archsim_gen: not generated (interpreted): {s}");
    }
    let out = root.join("src/archsim/generated.rs");
    std::fs::write(&out, &src).expect("writing generated.rs");
    println!("wrote {}: {cells} cells, {} lines; set {}; rebuild to use it", out.display(), src.lines().count(), list.display());
}

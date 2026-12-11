//! dump_nets — debugging aid: print a netlist's compiled net table (name, width, absolute bit
//! offset) and flag any overlap.   cargo run --example dump_nets -- FILE.yml
use twoscmplt_lib::archsim::Struct;
fn main() {
    let path = std::env::args().nth(1).expect("usage: dump_nets FILE.yml");
    let s = Struct::new(&path, true).expect("load");
    let mut end = 0u32;
    for (nm, w, off) in s.net_layout() {
        println!(
            "{nm:>12}  w={w:>3}  off={off:>5}{}",
            if off < end { "   <-- OVERLAP" } else { "" }
        );
        end = off + w;
    }
    println!("total_bits={}", s.total_bits());
}

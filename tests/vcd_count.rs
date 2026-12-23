//! vcd_count on a small hand-written VCD: the counting rules of SimLib run_sim_ui.py `_compute_digital_power_core`.

use std::process::Command;

fn read_u32(p: &std::path::Path) -> Vec<u32> {
    std::fs::read(p).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn counting_rules() {
    // timescale 1 ps, PER = 100 ps, frames of 1 period from 0
    // a (1 bit): starts 0 at #0 (not a change); 1 at 50 (change); at 150 goes 0 then back to 1 (no change);
    //            x at 250 then 0 at 260 (1 -> 0: one change); 1 at 300 = exactly the edge of frame 3
    // b (4 bits): b0011 at #0; b0100 at 120 (3 bits flip); bx100 at 130 (ignored); b1 at 220 (= 0001: bits 0, 2)
    // c (1 bit): x until 110, first value 1 at 110 (not a change), 0 at 210
    let vcd = "$timescale 1ps $end\n$scope module T $end\n$var wire 1 ! a $end\n$var wire 4 \" b [3:0] $end\n\
$var wire 1 # c $end\n$upscope $end\n$enddefinitions $end\n#0\n$dumpvars\n0!\nb0011 \"\nx#\n$end\n#50\n1!\n\
#110\n1#\n#120\nb0100 \"\n#130\nbx100 \"\n#150\n0!\n1!\n#210\n0#\n#220\nb1 \"\n#250\nx!\n#260\n0!\n#300\n1!\n";
    let dir = std::env::temp_dir().join(format!("vcd_count_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vp = dir.join("t.vcd");
    std::fs::write(&vp, vcd).unwrap();
    let out = dir.join("out");
    let st = Command::new(env!("CARGO_BIN_EXE_vcd_count"))
        .args([vp.to_str().unwrap(), out.to_str().unwrap(), "--per", "100", "--frame", "1"])
        .status()
        .unwrap();
    assert!(st.success());
    let bits = read_u32(&out.join("bit.u32"));
    let cnts = read_u32(&out.join("count.u32"));
    let ptr: Vec<u64> = std::fs::read(out.join("frame_ptr.u64"))
        .unwrap()
        .chunks(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let h = std::fs::read_to_string(out.join("header.json")).unwrap();
    assert!(h.contains("\"frames\":[0,1,2,3]"), "{h}");
    // bit numbers: a = 0, b = 1..4 (lsb first), c = 5
    let frame = |k: usize| -> Vec<(u32, u32)> {
        (ptr[k] as usize..ptr[k + 1] as usize).map(|i| (bits[i], cnts[i])).collect()
    };
    assert_eq!(frame(0), vec![(0, 1)]); // a at 50
    assert_eq!(frame(1), vec![(1, 1), (2, 1), (3, 1)]); // b 0011 -> 0100; c's first value, a's 0-1 at 150: none
    assert_eq!(frame(2), vec![(0, 1), (1, 1), (3, 1), (5, 1)]); // a 1 -> 0 (x skipped), b 0100 -> 0001, c 1 -> 0
    assert_eq!(frame(3), vec![(0, 1)]); // a at 300, on the edge: frame 3
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn settled_halves() {
    // --settled, PER = 100 ps (halves of 50 ps), frames of 1 period from 0
    // a: 0 at #0; 1 at 20 and back to 0 at 30 (a glitch inside the half [0, 50): not counted); 1 at 60 (half [50, 100):
    //    one change, frame 0); 0 at 100, exactly on a boundary (half [100, 150): one change, frame 1, counted at the end)
    // E_X: a power-model class toggle, counted per instant: 0 at #0, 1 at 20, 0 at 30 (two changes, frame 0)
    let vcd = "$timescale 1ps $end\n$scope module T $end\n$var wire 1 ! a $end\n$var reg 1 \" E_X $end\n$upscope $end\n\
$enddefinitions $end\n#0\n0!\n0\"\n#20\n1!\n1\"\n#30\n0!\n0\"\n#60\n1!\n#100\n0!\n";
    let dir = std::env::temp_dir().join(format!("vcd_count_settled_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vp = dir.join("t.vcd");
    std::fs::write(&vp, vcd).unwrap();
    let out = dir.join("out");
    let st = Command::new(env!("CARGO_BIN_EXE_vcd_count"))
        .args([vp.to_str().unwrap(), out.to_str().unwrap(), "--per", "100", "--frame", "1", "--settled"])
        .status()
        .unwrap();
    assert!(st.success());
    let bits = read_u32(&out.join("bit.u32"));
    let cnts = read_u32(&out.join("count.u32"));
    let ptr: Vec<u64> = std::fs::read(out.join("frame_ptr.u64"))
        .unwrap()
        .chunks(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let frame = |k: usize| -> Vec<(u32, u32)> {
        (ptr[k] as usize..ptr[k + 1] as usize).map(|i| (bits[i], cnts[i])).collect()
    };
    assert_eq!(frame(0), vec![(0, 1), (1, 2)]);
    assert_eq!(frame(1), vec![(0, 1)]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn kept_times() {
    // --keep-vcd, PER = 100 ps: an instant is written when a kept signal (a) has a record there, at the first instant of
    // each period (110, 210: only b changes) and at the end (290); 20 and 150, where only b changes, are left out
    let vcd = "$timescale 1ps $end\n$scope module T $end\n$var wire 1 ! a $end\n$var wire 1 \" b $end\n$upscope $end\n\
$enddefinitions $end\n#0\n$dumpvars\n0!\n0\"\n$end\n#20\n1\"\n#50\n1!\n#110\n0\"\n#150\n1\"\n#210\n0\"\n#250\n0!\n#290\n1\"\n";
    let dir = std::env::temp_dir().join(format!("vcd_count_keep_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (vp, kp, kv) = (dir.join("t.vcd"), dir.join("keep"), dir.join("keep.vcd"));
    std::fs::write(&vp, vcd).unwrap();
    std::fs::write(&kp, "T.a\n").unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_vcd_count"))
        .args([vp.to_str().unwrap(), dir.join("out").to_str().unwrap(), "--per", "100", "--frame", "1"])
        .args(["--keep", kp.to_str().unwrap(), "--keep-vcd", kv.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());
    let s = std::fs::read_to_string(&kv).unwrap();
    let body = s.split("$enddefinitions $end\n").nth(1).unwrap();
    assert_eq!(body, "#0\n$dumpvars\n0!\n$end\n#50\n1!\n#110\n#210\n#250\n0!\n#290\n");
    std::fs::remove_dir_all(&dir).ok();
}

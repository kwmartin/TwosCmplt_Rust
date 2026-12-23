"""Build the programs of this crate (those SimLib, verilogParse and CarrySave run, and archsim_gen, archsim_run), when their source is newer than the built program
(target/ is not in git, so a source that arrives by git is not built by itself).

  build_tools.py           build what is out of date (cargo decides; nothing to do: about 0.1 s)
  build_tools.py --look    only say whether something is out of date; changes nothing

Exit status 0: all built and up to date. devsync runs it on both machines after each sync (verilogParse devsync.yaml
`postcheck`, `postcheck_look`; designer, 2026-12-22: vcd_count, synced on 2026-12-17, was never built on g23; the same day: tp_rust,
built on g23 on 2026-12-14 before its option --changes was added, stopped Arch Sim + Timing with the Rust engine).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ('vcd_count', 'vcd_filter', 'tp_rust', 'archsim_gen', 'archsim_run')
OUT = ROOT / 'target' / 'release'


def stale(tool: str) -> str | None:
    """Why the built program is out of date, or None. Its sources are listed by cargo in <tool>.d."""
    exe, deps = OUT / tool, OUT / f'{tool}.d'
    if not exe.exists() or not deps.exists():
        return 'not built'
    built = exe.stat().st_mtime
    for src in deps.read_text().split(':', 1)[1].split():
        if not os.path.exists(src):
            return f'{Path(src).name} is gone'
        if os.path.getmtime(src) > built:
            return f'{Path(src).name} is newer than the program'
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--look', action='store_true', help='only say whether something is out of date')
    a = ap.parse_args()
    before = {t: stale(t) for t in TOOLS}
    old = [f'{t} ({why})' for t, why in before.items() if why]
    if a.look:
        print(f'Rust tools out of date: {", ".join(old)}: run devsync, or python3 {ROOT}/tools/build_tools.py'
              if old else f'Rust tools up to date: {", ".join(TOOLS)}')
        return 1 if old else 0
    cargo = Path.home() / '.cargo' / 'bin' / 'cargo'       # not on the PATH of an ssh command
    cargo = str(cargo) if cargo.exists() else shutil.which('cargo')
    if not cargo:
        print('Rust tools: cargo is not installed on this machine (https://rustup.rs)')
        return 1
    r = subprocess.run([cargo, 'build', '--release', '--offline', *(x for t in TOOLS for x in ('--bin', t))],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(f'Rust tools: cargo build failed in {ROOT}:\n' + '\n'.join(r.stderr.splitlines()[-25:]))
        return 1
    print(f'Rust tools built: {", ".join(old)}' if old else f'Rust tools up to date: {", ".join(TOOLS)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
========================================================================
scripts/run_benchmarks.py
========================================================================
Reproducible benchmark harness comparing all registered RV64GC cores
(`fsm`, `in-order`, `ooo`) on:
  1. **Simulated Core Performance** (cycles, retired instructions, IPC,
     speedup vs. `fsm`, DMIPS/MHz on Dhrystone 2.1, Iter/MHz on
     CoreMark-algorithm suite, plus `matmul`, `qsort`, `daxpy`, and
     `ilp_alu`) executed on identical `-O2` RV64GC binaries with
     verified bit-exact output CRCs across every core!
  2. **Simulation Speed** (kcycles/s, Mcycles/s, and effective simulated
     MIPS = `instret / elapsed_s`) across all PyMTL3 simulation backends:
       - `python`         (native pure-Python `DefaultPassGroup`)
       - `rust_sim`       (`RustSimPassGroup`)
       - `rust_compiled`  (`RustCompiledPassGroup`, Cranelift JIT)
       - `cpp_sim`        (`CppSimPassGroup`)
       - `cpp_compiled`   (`CppCompiledPassGroup`)
       - `cpp_standalone` (`sim_cpp` standalone `-O3` C++17 binary)

Saves structured JSON results (`--json-out`) for plotting and reporting.

Author : Moyang Wang (moyangwang@gmail.com)
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional

from pymtl3_core.cores import list_cores
from pymtl3_core.sim import run_simulation


def _default_bench_dir() -> str:
  cwd_bench = os.path.join(os.getcwd(), "benchmarks")
  if os.path.isdir(cwd_bench):
    return cwd_bench
  pkg_root = os.path.dirname(
      os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  )
  repo_bench = os.path.join(pkg_root, "benchmarks")
  if os.path.isdir(repo_bench):
    return repo_bench
  return cwd_bench


def _find_tool(preferred: List[str], name: str) -> str:
  for p in preferred:
    if p and os.path.isfile(p):
      return p
  found = shutil.which(name)
  if found:
    return found
  cellar = "/opt/homebrew/Cellar"
  if os.path.isdir(cellar):
    for d in sorted(os.listdir(cellar), reverse=True):
      if d.startswith("llvm") or d.startswith("lld"):
        for ver in sorted(os.listdir(os.path.join(cellar, d)), reverse=True):
          cand = os.path.join(cellar, d, ver, "bin", name)
          if os.path.isfile(cand):
            return cand
  raise RuntimeError(f"Required toolchain binary '{name}' not found in PATH or Homebrew")


def build_benchmark_binary(
    out_bin: str,
    opt: str = "-O2",
    bench_dir: Optional[str] = None,
) -> str:
  """Compile `benchmarks/start.S` + `benchmarks/bench_suite.c` to flat RV64GC binary."""
  clang = _find_tool(
      ["/opt/homebrew/opt/llvm@22/bin/clang", "/opt/homebrew/opt/llvm/bin/clang"],
      "clang",
  )
  lld = _find_tool(
      ["/opt/homebrew/opt/lld@22/bin/ld.lld", "/opt/homebrew/opt/lld/bin/ld.lld"],
      "ld.lld",
  )
  objcopy = _find_tool(
      ["/opt/homebrew/opt/llvm@22/bin/llvm-objcopy", "/opt/homebrew/opt/llvm/bin/llvm-objcopy"],
      "llvm-objcopy",
  )

  if bench_dir is None:
    bench_dir = _default_bench_dir()
  start_s = os.path.join(bench_dir, "start.S")
  bench_c = os.path.join(bench_dir, "bench_suite.c")

  with tempfile.TemporaryDirectory(prefix="pymtl3_bench_") as tmp:
    obj_s = os.path.join(tmp, "start.o")
    obj_c = os.path.join(tmp, "bench.o")
    ld_sc = os.path.join(tmp, "link.ld")
    elf_f = os.path.join(tmp, "bench.elf")

    with open(ld_sc, "w", encoding="utf-8") as f:
      f.write(
          """
ENTRY(_start)
SECTIONS {
  . = 0x80000000;
  .text : { *(.text.init) *(.text*) }
  .rodata : { *(.rodata*) }
  .data : { *(.data*) }
  . = ALIGN(8);
  _bss_start = .;
  .bss : { *(.bss*) *(COMMON) }
  . = ALIGN(8);
  _bss_end = .;
}
"""
      )

    subprocess.run(
        [
            clang, "--target=riscv64-unknown-elf", "-march=rv64gc",
            "-mabi=lp64d", "-c", start_s, "-o", obj_s,
        ],
        check=True,
    )
    subprocess.run(
        [
            clang, "--target=riscv64-unknown-elf", "-march=rv64gc",
            "-mabi=lp64d", opt, "-ffreestanding", "-fno-builtin",
            "-nostdlib", "-mcmodel=medany", "-c", bench_c, "-o", obj_c,
        ],
        check=True,
    )
    subprocess.run([lld, "-T", ld_sc, "-o", elf_f, obj_s, obj_c], check=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_bin)), exist_ok=True)
    subprocess.run([objcopy, "-O", "binary", elf_f, out_bin], check=True)
  return out_bin


def run_core_perf_benchmarks(cores: List[str], bin_path: str) -> Dict[str, dict]:
  """Execute the full RV64GC benchmark suite on each core via `cpp_standalone`."""
  results: Dict[str, dict] = {}
  pat = re.compile(
      r"^BENCH\s+(\S+)\s+cycles=(\d+)\s+instret=(\d+)\s+iters=(\d+)\s+crc=(0x[0-9a-fA-F]+)$"
  )

  for core in cores:
    res = run_simulation(
        backend="cpp_standalone",
        core=core,
        bios_path=bin_path,
        dram_size=8 * 1024 * 1024,
        mtime_div=10,
        max_cycles=50_000_000,
        quiet=True,
    )
    if not (res.poweroff and res.exit_code == 0 and "BENCH_ALL_OK" in res.uart_output):
      raise RuntimeError(f"Benchmark suite failed on core={core!r}: {res}")

    benches = {}
    for line in res.uart_output.splitlines():
      m = pat.match(line.strip())
      if m:
        name = m.group(1)
        cyc = int(m.group(2))
        ins = int(m.group(3))
        iters = int(m.group(4))
        crc = m.group(5)
        entry = {
            "cycles": cyc,
            "instret": ins,
            "iters": iters,
            "ipc": ins / cyc if cyc > 0 else 0.0,
            "crc": crc,
        }
        if name == "dhrystone":
          entry["dmips_per_mhz"] = (iters * 1_000_000.0) / (1757.0 * cyc)
        elif name == "coremark":
          entry["coremark_per_mhz"] = (iters * 1_000_000.0) / cyc
        benches[name] = entry

    results[core] = {
        "total_cycles": res.cycles,
        "total_instret": res.instret,
        "total_ipc": res.instret / res.cycles if res.cycles > 0 else 0.0,
        "cpp_standalone_elapsed_s": res.elapsed_s,
        "cpp_standalone_mcps": res.cycles_per_sec / 1e6,
        "benchmarks": benches,
    }

  # Cross-check bit-exact CRC agreement across all cores!
  ref_core = cores[0]
  for bname, ref_b in results[ref_core]["benchmarks"].items():
    for core in cores[1:]:
      got_b = results[core]["benchmarks"][bname]
      if got_b["crc"] != ref_b["crc"]:
        raise RuntimeError(
            f"CRC mismatch on benchmark {bname!r}: {core}={got_b['crc']} vs {ref_core}={ref_b['crc']}"
        )
  return results


def _measure_sim_speed_subprocess(core: str, backend: str, bin_path: str, max_cycles: int) -> dict:
  """Measure pure simulation loop speed for `(core, backend)` in a clean subprocess."""
  env = dict(os.environ)
  if backend in ("cpp_sim", "cpp_compiled", "cpp_standalone"):
    env["PYMTL_CPP_BITS"] = "1"
    env.pop("PYMTL_BITS", None)
  elif backend in ("rust_sim", "rust_compiled"):
    env.pop("PYMTL_CPP_BITS", None)
    env.pop("PYMTL_BITS", None)
  else:
    env.pop("PYMTL_CPP_BITS", None)
    env["PYMTL_BITS"] = "1"

  code = f"""
import json
from pymtl3_core.sim import run_simulation
res = run_simulation(
    backend={backend!r},
    core={core!r},
    bios_path={bin_path!r},
    dram_size=8 * 1024 * 1024,
    mtime_div=10,
    max_cycles={max_cycles},
    quiet=True,
)
print(json.dumps({{
    "core": res.core,
    "backend": res.backend,
    "cycles": res.cycles,
    "instret": res.instret,
    "elapsed_s": res.elapsed_s,
    "cycles_per_sec": res.cycles_per_sec,
    "inst_per_sec": (res.instret / res.elapsed_s) if res.elapsed_s > 0 else 0.0,
}}))
"""
  proc = subprocess.run(
      [sys.executable, "-c", code],
      env=env,
      capture_output=True,
      text=True,
      check=True,
  )
  return json.loads(proc.stdout.strip().splitlines()[-1])


def run_sim_speed_benchmarks(cores: List[str], bin_path: str) -> Dict[str, Dict[str, dict]]:
  """Measure simulation speed (cycles/s and simulated MIPS) for all cores & backends."""
  # Cycle budgets chosen so every measurement runs for ~0.5s - 4s steady state
  budgets = {
      "python":         {"fsm": 10_000,    "in-order": 4_000,     "ooo": 1_000,     "hp_ooo": 100},
      "cpp_sim":        {"fsm": 10_000,    "in-order": 4_000,     "ooo": 1_000,     "hp_ooo": 150},
      "rust_sim":       {"fsm": 10_000,    "in-order": 4_000,     "ooo": 1_000,     "hp_ooo": 150},
      "cpp_compiled":   {"fsm": 500_000,   "in-order": 300_000,   "ooo": 150_000,   "hp_ooo": 40_000},
      "rust_compiled":  {"fsm": 500_000,   "in-order": 300_000,   "ooo": 150_000,   "hp_ooo": 5_000},
      "cpp_standalone": {"fsm": 5_000_000, "in-order": 2_000_000, "ooo": 1_000_000, "hp_ooo": 200_000},
  }
  backends = ("python", "rust_sim", "cpp_sim", "rust_compiled", "cpp_compiled", "cpp_standalone")
  out: Dict[str, Dict[str, dict]] = {c: {} for c in cores}

  for backend in backends:
    for core in cores:
      cyc = budgets[backend].get(core, 50_000)
      print(f"  [sim-speed] core={core:<8s} backend={backend:<14s} cycles={cyc:>9,d} ...", flush=True)
      m = _measure_sim_speed_subprocess(core, backend, bin_path, cyc)
      out[core][backend] = m
      print(
          f"              -> {m['cycles_per_sec']/1e3:9.2f} kcycles/s "
          f"({m['inst_per_sec']/1e3:9.2f} kIPS, {m['elapsed_s']:.3f}s)",
          flush=True,
      )
  return out


def print_summary(core_perf: Dict[str, dict], sim_speed: Dict[str, Dict[str, dict]], cores: List[str]) -> None:
  print("\n========================================================================")
  print("  1. SIMULATED CORE PERFORMANCE (RV64GC -O2, Verified Bit-Exact CRCs)")
  print("========================================================================")
  bnames = list(core_perf[cores[0]]["benchmarks"].keys())
  header = f"{'Benchmark':<12s} | " + " | ".join(f"{c:>22s}" for c in cores)
  print(header)
  print("-" * len(header))
  for bn in bnames:
    cols = []
    base_cyc = core_perf[cores[0]]["benchmarks"][bn]["cycles"]
    for c in cores:
      b = core_perf[c]["benchmarks"][bn]
      sp = base_cyc / b["cycles"]
      cols.append(f"{b['cycles']:>9,d}c ({b['ipc']:4.2f}, {sp:4.2f}x)")
    print(f"{bn:<12s} | " + " | ".join(cols))

  print("\nStandard Derived Scores:")
  for c in cores:
    dh = core_perf[c]["benchmarks"]["dhrystone"]
    cm = core_perf[c]["benchmarks"]["coremark"]
    print(
        f"  {c:<8s}: Dhrystone = {dh['dmips_per_mhz']:.3f} DMIPS/MHz (IPC={dh['ipc']:.3f}) | "
        f"CoreMark-alg = {cm['coremark_per_mhz']:.3f} Iter/MHz (IPC={cm['ipc']:.3f}) | "
        f"Overall IPC = {core_perf[c]['total_ipc']:.3f}"
    )

  if sim_speed:
    print("\n========================================================================")
    print("  2. SIMULATION SPEED (kcycles/s and Effective Simulated kIPS)")
    print("========================================================================")
    backends = ("python", "rust_sim", "cpp_sim", "rust_compiled", "cpp_compiled", "cpp_standalone")
    header2 = f"{'Backend':<15s} | " + " | ".join(f"{c:>25s}" for c in cores)
    print(header2)
    print("-" * len(header2))
    for be in backends:
      cols = []
      for c in cores:
        m = sim_speed[c][be]
        kcps = m["cycles_per_sec"] / 1e3
        kips = m["inst_per_sec"] / 1e3
        cols.append(f"{kcps:8.2f} kc/s ({kips:7.1f} kIPS)")
      print(f"{be:<15s} | " + " | ".join(cols))


def main() -> None:
  parser = argparse.ArgumentParser(description="Benchmark pymtl3-core RV64GC cores & simulation engines.")
  parser.add_argument("--cores", nargs="+", default=list(list_cores()), help="Cores to benchmark")
  parser.add_argument("--skip-sim-speed", action="store_true", help="Run only core performance benchmarks")
  parser.add_argument(
      "--bench-dir",
      default=_default_bench_dir(),
      help="Directory containing start.S and bench_suite.c",
  )
  parser.add_argument(
      "--json-out",
      default=os.path.join(os.getcwd(), "build", "benchmark_results.json"),
  )
  args = parser.parse_args()

  bin_path = os.path.join(os.getcwd(), "build", "benchmarks", "bench_suite.bin")
  print(f"Compiling bare-metal RV64GC benchmark suite -> {bin_path} ...")
  build_benchmark_binary(bin_path, bench_dir=args.bench_dir)

  print("\nRunning simulated core performance benchmarks (Dhrystone, CoreMark, matmul, qsort, daxpy, ilp_alu)...")
  core_perf = run_core_perf_benchmarks(args.cores, bin_path)

  sim_speed = {}
  if not args.skip_sim_speed:
    print("\nRunning simulation speed benchmarks across Python, sim_rust, and sim_cpp backends...")
    sim_speed = run_sim_speed_benchmarks(args.cores, bin_path)

  print_summary(core_perf, sim_speed, args.cores)

  os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
  with open(args.json_out, "w", encoding="utf-8") as f:
    json.dump({"cores": args.cores, "core_perf": core_perf, "sim_speed": sim_speed}, f, indent=2)
  print(f"\nSaved JSON benchmark results -> {args.json_out}")


if __name__ == "__main__":
  main()

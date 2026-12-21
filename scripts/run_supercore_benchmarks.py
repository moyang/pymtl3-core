#!/usr/bin/env python3
"""
========================================================================
scripts/run_supercore_benchmarks.py
========================================================================
Reproducible Supercore & PassMark Single-Thread Proxy benchmark runner
comparing `fsm`, `in-order`, `ooo`, and `hp_ooo` (scalar RV64GC + 512-bit
RVV 1.0 `Zve64d`) on cycle-accurate PyMTL3 RTL (`cpp_standalone`).

Verifies bit-exact CRC agreement across all four scalar cores AND between
scalar RV64GC and 512-bit RVV 1.0 execution on `hp_ooo`, then writes
structured JSON results (`build/supercore_benchmarks.json`).

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

import argparse
import json
import math
import os
import re
import subprocess
import tempfile

from pymtl3_core.cli.run_benchmarks import _default_bench_dir, _find_tool
from pymtl3_core.sim import run_simulation


def build_supercore_binary(out_bin: str, *, use_rvv: bool = False) -> str:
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
  bench_dir = _default_bench_dir()
  start_s = os.path.join(bench_dir, "start.S")
  bench_c = os.path.join(bench_dir, "supercore_bench.c")
  march = "rv64gcv" if use_rvv else "rv64gc"

  with tempfile.TemporaryDirectory(prefix="pymtl3_sbench_") as tmp:
    obj_s = os.path.join(tmp, "start.o")
    obj_c = os.path.join(tmp, "sbench.o")
    ld_sc = os.path.join(tmp, "link.ld")
    elf_f = os.path.join(tmp, "sbench.elf")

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
            clang, "--target=riscv64-unknown-elf", f"-march={march}",
            "-mabi=lp64d", "-c", start_s, "-o", obj_s,
        ],
        check=True,
    )
    cflags = [
        clang, "--target=riscv64-unknown-elf", f"-march={march}",
        "-mabi=lp64d", "-O2", "-ffreestanding", "-fno-builtin",
        "-nostdlib", "-mcmodel=medany",
    ]
    if use_rvv:
      cflags += ["-DUSE_RVV=1", "-fno-vectorize", "-fno-slp-vectorize"]
    cflags += ["-c", bench_c, "-o", obj_c]
    subprocess.run(cflags, check=True)
    subprocess.run([lld, "-T", ld_sc, "-o", elf_f, obj_s, obj_c], check=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_bin)), exist_ok=True)
    subprocess.run([objcopy, "-O", "binary", elf_f, out_bin], check=True)
  return out_bin


def run_one(core: str, bin_path: str) -> dict:
  pat = re.compile(
      r"^SBENCH\s+(\S+)\s+cycles=(\d+)\s+instret=(\d+)\s+ops=(\d+)\s+crc=(0x[0-9a-fA-F]+)$"
  )
  res = run_simulation(
      backend="cpp_standalone",
      core=core,
      bios_path=bin_path,
      dram_size=8 * 1024 * 1024,
      mtime_div=10,
      max_cycles=50_000_000,
      quiet=True,
  )
  if not (res.poweroff and res.exit_code == 0 and "SBENCH_ALL_OK" in res.uart_output):
    raise RuntimeError(f"Supercore benchmark failed on {core}: {res}")

  benches = {}
  for line in res.uart_output.splitlines():
    m = pat.match(line.strip())
    if m:
      name = m.group(1)
      cyc = int(m.group(2))
      ins = int(m.group(3))
      ops = int(m.group(4))
      crc = m.group(5)
      benches[name] = {
          "cycles": cyc,
          "instret": ins,
          "ops": ops,
          "ipc": ins / cyc if cyc else 0.0,
          "ops_per_cycle": ops / cyc if cyc else 0.0,
          "crc": crc,
      }
  return {
      "total_cycles": res.cycles,
      "total_instret": res.instret,
      "total_ipc": res.instret / res.cycles if res.cycles else 0.0,
      "benchmarks": benches,
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--json-out", default="build/supercore_benchmarks.json")
  args = parser.parse_args()

  scalar_bin = os.path.join("build", "benchmarks", "supercore_scalar.bin")
  rvv_bin = os.path.join("build", "benchmarks", "supercore_rvv.bin")
  build_supercore_binary(scalar_bin, use_rvv=False)
  build_supercore_binary(rvv_bin, use_rvv=True)

  configs = [
      ("fsm",        "fsm",      scalar_bin),
      ("in-order",   "in-order", scalar_bin),
      ("ooo",        "ooo",      scalar_bin),
      ("hp_ooo",     "hp_ooo",   scalar_bin),
      ("hp_ooo_rvv", "hp_ooo",   rvv_bin),
  ]
  results = {}
  for label, core, bpath in configs:
    print(f"Running supercore suite on {label} ({core})...", flush=True)
    results[label] = run_one(core, bpath)

  # Verify bit-exact CRC agreement across all 5 runs (including scalar vs RVV!)
  ref_b = results["fsm"]["benchmarks"]
  for k, ref in ref_b.items():
    for label in ("in-order", "ooo", "hp_ooo", "hp_ooo_rvv"):
      got = results[label]["benchmarks"][k]
      if got["crc"] != ref["crc"]:
        raise RuntimeError(
            f"CRC mismatch on {k}: {label}={got['crc']} vs fsm={ref['crc']}"
        )

  # Print clean comparison table
  names = list(ref_b.keys())
  print("\n=== Supercore & RVV 1.0 Benchmark Results (Bit-Exact CRCs Verified) ===")
  hdr = f"{'Kernel':<12s} | " + " | ".join(f"{lbl:>18s}" for lbl, _, _ in configs)
  print(hdr)
  print("-" * len(hdr))
  for bn in names:
    base_c = results["fsm"]["benchmarks"][bn]["cycles"]
    cols = []
    for lbl, _, _ in configs:
      e = results[lbl]["benchmarks"][bn]
      sp = base_c / e["cycles"]
      cols.append(f"{e['cycles']:>7,d}c ({sp:5.2f}x)")
    print(f"{bn:<12s} | " + " | ".join(cols))

  # Geometric mean speedup vs fsm and vs in-order
  print("\nGeometric Mean Cycle Speedup vs. Scalar Baselines:")
  for lbl, _, _ in configs:
    sp_fsm = math.prod(
        results["fsm"]["benchmarks"][bn]["cycles"] / results[lbl]["benchmarks"][bn]["cycles"]
        for bn in names
    ) ** (1.0 / len(names))
    sp_io = math.prod(
        results["in-order"]["benchmarks"][bn]["cycles"] / results[lbl]["benchmarks"][bn]["cycles"]
        for bn in names
    ) ** (1.0 / len(names))
    sp_ooo = math.prod(
        results["ooo"]["benchmarks"][bn]["cycles"] / results[lbl]["benchmarks"][bn]["cycles"]
        for bn in names
    ) ** (1.0 / len(names))
    print(f"  {lbl:<12s}: {sp_fsm:6.2f}x vs fsm | {sp_io:6.2f}x vs in-order | {sp_ooo:5.2f}x vs ooo")

  os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
  with open(args.json_out, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
  print(f"\nSaved -> {args.json_out}")


if __name__ == "__main__":
  main()

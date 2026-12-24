#!/usr/bin/env python3
"""
========================================================================
scripts/boot_linux.py
========================================================================
Command-line tool to boot OpenSBI + Linux + initramfs on the PyMTL3 RTL
RV64GC core using any supported simulation backend:
  - `python`         : Pure PyMTL3 (`DefaultPassGroup`)
  - `cpp_sim`        : PyMTL3 C++17 runtime (`CppSimPassGroup`)
  - `cpp_compiled`   : PyMTL3 C++17 compiled RTL (`CppCompiledPassGroup`)
  - `rust_sim`       : PyMTL3 Rust runtime (`RustSimPassGroup`)
  - `rust_compiled`  : PyMTL3 Rust + Cranelift JIT (`RustCompiledPassGroup`)
  - `cpp_standalone` : Standalone zero-Python C++17 binary exported via `sim_cpp`

Author : Moyang Wang (moyangwang@gmail.com)
"""

import argparse
import os
import sys

from pymtl3_core.cores import DEFAULT_CORE, get_core_spec, list_cores
from pymtl3_core.sim import VALID_BACKENDS, run_simulation
from pymtl3_core.soc.memory_map import (
    DEFAULT_DRAM_SIZE,
    INITRD_LOAD_ADDR,
    KERNEL_LOAD_ADDR,
    OPENSBI_LOAD_ADDR,
)


def _default_images_dir() -> str:
  cwd_images = os.path.join(os.getcwd(), "images")
  if os.path.isdir(cwd_images):
    return cwd_images
  pkg_root = os.path.dirname(
      os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  )
  repo_images = os.path.join(pkg_root, "images")
  if os.path.isdir(repo_images):
    return repo_images
  return cwd_images


def main() -> None:
  default_img_dir = _default_images_dir()
  parser = argparse.ArgumentParser(
      description="Boot RISC-V 64-bit Linux on the PyMTL3 RTL RV64GC processor core."
  )
  parser.add_argument(
      "--core",
      choices=list_cores(),
      default=DEFAULT_CORE,
      help=f"Registered RV64GC CPU core implementation (default: {DEFAULT_CORE})",
  )
  parser.add_argument(
      "--list-cores",
      action="store_true",
      help="List all registered CPU core implementations and exit",
  )
  parser.add_argument(
      "--backend",
      choices=VALID_BACKENDS,
      default="cpp_standalone",
      help="Simulation backend (default: cpp_standalone)",
  )
  parser.add_argument(
      "--bios",
      default=os.path.join(default_img_dir, "fw_jump.bin"),
      help="OpenSBI firmware binary (loaded at 0x8000_0000)",
  )
  parser.add_argument(
      "--kernel",
      default=os.path.join(default_img_dir, "Image"),
      help="Uncompressed RISC-V Linux kernel Image (loaded at 0x8020_0000)",
  )
  parser.add_argument(
      "--initrd",
      default=os.path.join(default_img_dir, "initramfs.cpio"),
      help="Optional initramfs cpio archive (loaded at 0x8400_0000)",
  )
  parser.add_argument(
      "--no-initrd",
      action="store_true",
      help="Boot without attaching an initramfs",
  )
  parser.add_argument(
      "--dram-mb",
      type=int,
      default=DEFAULT_DRAM_SIZE // (1024 * 1024),
      help="System DRAM size in MiB (default: 128)",
  )
  parser.add_argument(
      "--mtime-div",
      type=int,
      default=10,
      help="CPU cycles per CLINT mtime tick (default: 10)",
  )
  parser.add_argument(
      "--max-cycles",
      type=int,
      default=500_000_000,
      help="Maximum simulation cycles before stopping (default: 500,000,000)",
  )
  parser.add_argument(
      "--bootargs",
      default="console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init pymtl_autotest",
      help="Linux kernel command line",
  )
  parser.add_argument(
      "--stdin-text",
      default=None,
      help="Optional text to inject into UART RX",
  )
  parser.add_argument(
      "--stdin-after",
      default=None,
      help="Wait until this substring appears on UART TX before injecting --stdin-text",
  )
  parser.add_argument(
      "--stop-on",
      default=None,
      help="Stop simulation early once this substring appears on UART TX",
  )
  parser.add_argument(
      "--dtb-isa",
      default=None,
      help="Override Devicetree `riscv,isa` string (default: rv64imafdc)",
  )
  parser.add_argument(
      "--advertise-rvv",
      action="store_true",
      help="Advertise RISC-V Vector 1.0 (`v` / `zve64d`) in the generated Devicetree",
  )
  parser.add_argument(
      "--linetrace",
      action="store_true",
      help="Enable PyMTL3 line tracing (in-Python backends only)",
  )
  args = parser.parse_args()

  if args.list_cores:
    print("Registered CPU cores:")
    for cname in list_cores():
      spec = get_core_spec(cname)
      tag = " (default)" if cname == DEFAULT_CORE else ""
      print(
          f"  - {spec.name}{tag}: [{spec.isa} | {spec.microarch}] "
          f"{spec.description}"
      )
    sys.exit(0)

  if args.backend in ("cpp_sim", "cpp_compiled") and os.environ.get("PYMTL_CPP_BITS") != "1":
    print(
        f"ERROR: Set PYMTL_CPP_BITS=1 in your environment when using --backend={args.backend}",
        file=sys.stderr,
    )
    sys.exit(2)

  if not os.path.isfile(args.bios):
    print(
        f"ERROR: BIOS image not found: {args.bios}\n"
        f"Run `python scripts/fetch_linux_images.py` first to download OpenSBI and Linux.",
        file=sys.stderr,
    )
    sys.exit(2)

  kernel_path = args.kernel if args.kernel else None
  if kernel_path and not os.path.isfile(kernel_path):
    print(
        f"ERROR: Kernel image not found: {kernel_path}\n"
        f"Run `python scripts/fetch_linux_images.py` or pass --kernel '' for bare-metal firmware.",
        file=sys.stderr,
    )
    sys.exit(2)

  initrd_path = None if args.no_initrd else (args.initrd if args.initrd else None)
  if initrd_path and not os.path.isfile(initrd_path):
    print(
        f"ERROR: Initrd image not found: {initrd_path}\n"
        f"Run `python scripts/fetch_linux_images.py` or pass --no-initrd.",
        file=sys.stderr,
    )
    sys.exit(2)

  res = run_simulation(
      backend=args.backend,
      core=args.core,
      bios_path=args.bios,
      bios_addr=OPENSBI_LOAD_ADDR,
      kernel_path=kernel_path,
      kernel_addr=KERNEL_LOAD_ADDR,
      initrd_path=initrd_path,
      initrd_addr=INITRD_LOAD_ADDR,
      bootargs=args.bootargs,
      dram_size=args.dram_mb * 1024 * 1024,
      mtime_div=args.mtime_div,
      max_cycles=args.max_cycles,
      stdin_text=args.stdin_text,
      stdin_after=args.stdin_after,
      stop_on_text=args.stop_on,
      linetrace=args.linetrace,
      dtb_isa=args.dtb_isa,
      advertise_rvv=args.advertise_rvv,
      quiet=False,
  )

  print(
      f"\n=== Simulation Summary (core={res.core}, backend={res.backend}) ===\n"
      f"  Cycles      : {res.cycles:,}\n"
      f"  Retired     : {res.instret:,}\n"
      f"  Elapsed     : {res.elapsed_s:.3f} s ({res.cycles_per_sec / 1e6:.2f} Mcycles/s)\n"
      f"  Final PC    : {res.final_pc:#018x} (priv={res.final_priv})\n"
      f"  Poweroff    : {res.poweroff} (exit_code={res.exit_code})\n"
      f"  Stop Match  : {res.stop_matched}",
      file=sys.stderr,
  )
  if args.stop_on and not res.stop_matched and not res.poweroff:
    sys.exit(1)
  sys.exit(res.exit_code if res.poweroff else 0)


if __name__ == "__main__":
  main()

"""
========================================================================
runner.py
========================================================================
Unified simulation runner supporting all PyMTL3 execution backends:
  - `python`         : Pure PyMTL3 (`DefaultPassGroup`)
  - `cpp_sim`        : PyMTL3 C++17 zero-JIT runtime (`CppSimPassGroup`)
  - `cpp_compiled`   : PyMTL3 C++17 compiled RTL (`CppCompiledPassGroup`)
  - `rust_sim`       : PyMTL3 Rust zero-JIT runtime (`RustSimPassGroup`)
  - `rust_compiled`  : PyMTL3 Rust + Cranelift JIT (`RustCompiledPassGroup`)
  - `cpp_standalone` : Zero-Python C++17 native binary exported via `sim_cpp`

Author : Moyang Wang (moyangwang@gmail.com)
"""

import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from ..cores import DEFAULT_CORE, get_core_spec
from ..soc.dtb import build_virt_dtb
from ..soc.memory_map import (
    BOOTROM_BASE,
    DEFAULT_DRAM_SIZE,
    DRAM_BASE,
    INITRD_LOAD_ADDR,
    KERNEL_LOAD_ADDR,
    OPENSBI_LOAD_ADDR,
    build_bootrom,
)


VALID_BACKENDS = (
    "python",
    "cpp_sim",
    "cpp_compiled",
    "rust_sim",
    "rust_compiled",
    "cpp_standalone",
)


@dataclass
class SimulationResult:
  """Structured outcome of a PyMTL3 or standalone simulation run."""
  backend: str
  cycles: int
  instret: int
  elapsed_s: float
  final_pc: int
  final_priv: int
  poweroff: bool
  exit_code: int
  uart_output: str
  stop_matched: bool = False
  core: str = DEFAULT_CORE

  @property
  def cycles_per_sec(self) -> float:
    return self.cycles / self.elapsed_s if self.elapsed_s > 0.0 else 0.0


def _apply_pass_group(top, backend: str, linetrace: bool = False, vcdwave: Optional[str] = None):
  """Apply the requested PyMTL3 PassGroup onto *top*."""
  if backend == "python":
    from pymtl3 import DefaultPassGroup
    top.apply(DefaultPassGroup(linetrace=linetrace, vcdwave=vcdwave))
  elif backend == "cpp_sim":
    from pymtl3.passes.sim_cpp import CppSimPassGroup
    top.apply(CppSimPassGroup(linetrace=linetrace, vcdwave=vcdwave))
  elif backend == "cpp_compiled":
    from pymtl3.passes.sim_cpp import CppCompiledPassGroup
    top.apply(CppCompiledPassGroup(linetrace=linetrace, vcdwave=vcdwave))
  elif backend == "rust_sim":
    from pymtl3.passes.sim_rust import RustSimPassGroup
    top.apply(RustSimPassGroup(linetrace=linetrace, vcdwave=vcdwave))
  elif backend == "rust_compiled":
    from pymtl3.passes.sim_rust import RustCompiledPassGroup
    top.apply(RustCompiledPassGroup(linetrace=linetrace, vcdwave=vcdwave))
  else:
    raise ValueError(f"Unsupported in-Python backend: {backend!r}")


def run_simulation(
    backend: str = "python",
    core: str = DEFAULT_CORE,
    bios_path: Optional[str] = None,
    bios_bytes: Optional[bytes] = None,
    bios_addr: int = OPENSBI_LOAD_ADDR,
    kernel_path: Optional[str] = None,
    kernel_bytes: Optional[bytes] = None,
    kernel_addr: int = KERNEL_LOAD_ADDR,
    initrd_path: Optional[str] = None,
    initrd_bytes: Optional[bytes] = None,
    initrd_addr: int = INITRD_LOAD_ADDR,
    bootargs: str = "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init",
    dram_size: int = DEFAULT_DRAM_SIZE,
    mtime_div: int = 10,
    max_cycles: int = 100_000,
    reset_pc: int = BOOTROM_BASE,
    stdin_text: Optional[str] = None,
    stdin_after: Optional[str] = None,
    stop_on_text: Optional[str] = None,
    tx_callback: Optional[Callable[[int], None]] = None,
    quiet: bool = False,
    linetrace: bool = False,
    vcdwave: Optional[str] = None,
    build_dir: Optional[str] = None,
    dtb_isa: Optional[str] = None,
    dtb_isa_extensions: Optional[Sequence[str]] = None,
    advertise_rvv: bool = False,
) -> SimulationResult:
  """Boot and run firmware / Linux on the chosen simulation backend."""
  if backend not in VALID_BACKENDS:
    raise ValueError(f"Unknown backend {backend!r}; expected one of {VALID_BACKENDS}")
  spec = get_core_spec(core)

  # Resolve binary payloads
  if bios_bytes is None and bios_path is not None:
    with open(bios_path, "rb") as f:
      bios_bytes = f.read()
  if kernel_bytes is None and kernel_path is not None:
    with open(kernel_path, "rb") as f:
      kernel_bytes = f.read()
  if initrd_bytes is None and initrd_path is not None:
    with open(initrd_path, "rb") as f:
      initrd_bytes = f.read()

  initrd_start = initrd_addr if initrd_bytes else None
  initrd_end = (initrd_addr + len(initrd_bytes)) if initrd_bytes else None

  dtb = build_virt_dtb(
      ram_base=DRAM_BASE,
      ram_size=dram_size,
      bootargs=bootargs,
      initrd_start=initrd_start,
      initrd_end=initrd_end,
      isa=dtb_isa,
      isa_extensions=dtb_isa_extensions,
      advertise_rvv=advertise_rvv,
  )
  bootrom = build_bootrom(jump_addr=bios_addr, dtb_bytes=dtb)

  if backend == "cpp_standalone":
    return _run_cpp_standalone(
        core=spec.name,
        bootrom=bootrom,
        bios_bytes=bios_bytes,
        bios_addr=bios_addr,
        kernel_bytes=kernel_bytes,
        kernel_addr=kernel_addr,
        initrd_bytes=initrd_bytes,
        initrd_addr=initrd_addr,
        dram_size=dram_size,
        mtime_div=mtime_div,
        max_cycles=max_cycles,
        reset_pc=reset_pc,
        stdin_text=stdin_text,
        stdin_after=stdin_after,
        stop_on_text=stop_on_text,
        quiet=quiet,
        build_dir=build_dir,
    )

  # In-Python PyMTL3 execution (DefaultPassGroup / Cpp* / Rust*)
  from ..soc.soc_cl import LinuxSoCSystem

  def _default_tx(byte_val: int) -> None:
    if not quiet:
      sys.stdout.buffer.write(bytes([byte_val]))
      sys.stdout.buffer.flush()
    if tx_callback is not None:
      tx_callback(byte_val)

  sys_top = LinuxSoCSystem(
      dram_size=dram_size,
      mtime_div=mtime_div,
      reset_pc=reset_pc,
      tx_callback=_default_tx,
      core=spec.name,
  )
  sys_top.elaborate()
  sys_top.bus.bootrom[:] = bootrom
  if bios_bytes:
    sys_top.bus.load_dram(bios_addr, bios_bytes)
  if kernel_bytes:
    sys_top.bus.load_dram(kernel_addr, kernel_bytes)
  if initrd_bytes:
    sys_top.bus.load_dram(initrd_addr, initrd_bytes)

  _apply_pass_group(sys_top, backend, linetrace=linetrace, vcdwave=vcdwave)
  sys_top.sim_reset()

  stdin_injected = not bool(stdin_text)
  if not stdin_injected and not stdin_after:
    sys_top.bus.uart.push_rx(stdin_text.encode("utf-8"))
    stdin_injected = True

  t0 = time.perf_counter()
  cycles = 0
  stop_matched = False

  for _ in range(max_cycles):
    sys_top.sim_tick()
    cycles += 1
    if sys_top.bus.poweroff_requested:
      if stop_on_text and stop_on_text in sys_top.bus.uart.get_tx_text():
        stop_matched = True
      break
    if (cycles & 0xFF) == 0:
      if not stdin_injected and stdin_after in sys_top.bus.uart.get_tx_text():
        from ..soc.memory_map import UART_IRQ_ID
        sys_top.bus.uart.push_rx(stdin_text.encode("utf-8"))
        sys_top.bus.plic.set_irq_level(UART_IRQ_ID, sys_top.bus.uart.irq_level)
        stdin_injected = True
      if stop_on_text and stop_on_text in sys_top.bus.uart.get_tx_text():
        stop_matched = True
        break

  elapsed = time.perf_counter() - t0
  return SimulationResult(
      backend=backend,
      core=spec.name,
      cycles=cycles,
      instret=int(sys_top.core.minstret_out),
      elapsed_s=elapsed,
      final_pc=int(sys_top.core.pc_out),
      final_priv=int(sys_top.core.priv_out),
      poweroff=sys_top.bus.poweroff_requested,
      exit_code=sys_top.bus.exit_code,
      uart_output=sys_top.bus.uart.get_tx_text(),
      stop_matched=stop_matched,
  )


def _run_cpp_standalone(
    core: str,
    bootrom: bytes,
    bios_bytes: Optional[bytes],
    bios_addr: int,
    kernel_bytes: Optional[bytes],
    kernel_addr: int,
    initrd_bytes: Optional[bytes],
    initrd_addr: int,
    dram_size: int,
    mtime_div: int,
    max_cycles: int,
    reset_pc: int,
    stdin_text: Optional[str],
    stdin_after: Optional[str],
    stop_on_text: Optional[str],
    quiet: bool,
    build_dir: Optional[str],
) -> SimulationResult:
  """Build and run the standalone `sim_cpp` C++17 native binary."""
  from .cpp_exporter import build_standalone_cpp_binary

  bin_path = build_standalone_cpp_binary(core=core, build_dir=build_dir)

  with tempfile.TemporaryDirectory(prefix="rv64gc_sim_") as tmp:
    bootrom_file = os.path.join(tmp, "bootrom.bin")
    uart_log_file = os.path.join(tmp, "uart.log")
    with open(bootrom_file, "wb") as f:
      f.write(bootrom)

    cmd = [
        bin_path,
        "--dram-bytes", str(dram_size),
        "--mtime-div", str(mtime_div),
        "--max-cycles", str(max_cycles),
        "--reset-pc", hex(reset_pc),
        "--bootrom", bootrom_file,
        "--uart-log", uart_log_file,
    ]
    if bios_bytes:
      p = os.path.join(tmp, "bios.bin")
      with open(p, "wb") as f:
        f.write(bios_bytes)
      cmd.extend(["--bios", p, "--bios-addr", hex(bios_addr)])
    if kernel_bytes:
      p = os.path.join(tmp, "kernel.bin")
      with open(p, "wb") as f:
        f.write(kernel_bytes)
      cmd.extend(["--kernel", p, "--kernel-addr", hex(kernel_addr)])
    if initrd_bytes:
      p = os.path.join(tmp, "initrd.bin")
      with open(p, "wb") as f:
        f.write(initrd_bytes)
      cmd.extend(["--initrd", p, "--initrd-addr", hex(initrd_addr)])
    if stdin_text:
      cmd.extend(["--stdin-text", stdin_text])
    if stdin_after:
      cmd.extend(["--stdin-after", stdin_after])
    if stop_on_text:
      cmd.extend(["--stop-on", stop_on_text])
    if quiet:
      cmd.append("--quiet")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=None if not quiet else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    elapsed = time.perf_counter() - t0

    uart_out = ""
    if os.path.isfile(uart_log_file):
      with open(uart_log_file, "r", encoding="utf-8", errors="replace") as f:
        uart_out = f.read()

    # Parse structured stats line emitted on stderr
    cycles = max_cycles
    instret = 0
    final_pc = 0
    final_priv = 3
    poweroff = False
    exit_code = proc.returncode
    stop_matched = False

    m = re.search(
        r"cycles=(\d+)\s+instret=(\d+)\s+elapsed=([\d.]+)s.*?"
        r"pc=0x([0-9a-fA-F]+)\s+priv=(\d+)\s+poweroff=(\d+)\s+"
        r"exit_code=(-?\d+)\s+stop_match=(\d+)",
        proc.stderr,
    )
    if m:
      cycles = int(m.group(1))
      instret = int(m.group(2))
      elapsed = float(m.group(3))
      final_pc = int(m.group(4), 16)
      final_priv = int(m.group(5))
      poweroff = bool(int(m.group(6)))
      exit_code = int(m.group(7))
      stop_matched = bool(int(m.group(8)))
    elif proc.returncode != 0:
      raise RuntimeError(f"Standalone C++ simulation failed:\n{proc.stderr}")

    return SimulationResult(
        backend="cpp_standalone",
        core=core,
        cycles=cycles,
        instret=instret,
        elapsed_s=elapsed,
        final_pc=final_pc,
        final_priv=final_priv,
        poweroff=poweroff,
        exit_code=exit_code,
        uart_output=uart_out,
        stop_matched=stop_matched,
    )

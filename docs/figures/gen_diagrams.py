#!/usr/bin/env python3
"""
========================================================================
docs/figures/gen_diagrams.py
========================================================================
Generates publication-grade SVG and high-DPI PNG architecture diagrams
for `pymtl3-rv64gc-core-linux` using `batten_svg.py` (`yo96/cb-skills`).
"""

import os
import sys

SKILL_SCRIPTS = os.path.expanduser(
    "~/.gemini/config/plugins/cb-skills/skills/batten-draw/scripts"
)
if os.path.isdir(SKILL_SCRIPTS):
  sys.path.insert(0, SKILL_SCRIPTS)

from batten_svg import BattenDiagram

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def gen_core_soc_architecture() -> str:
  """Diagram 1: RV64GCLinuxCoreRTL microarchitecture & QEMU-virt SoC."""
  d = BattenDiagram(
      width=660,
      height=350,
      font_mode="times",
      title="PyMTL3 RV64GC Linux Core and SoC Architecture",
      desc="Microarchitecture of RV64GCLinuxCoreRTL connected to QEMU virt-compatible SoC peripherals.",
  )

  # ------------------------------------------------------------------
  # Left Container: RV64GCLinuxCoreRTL (Pure PyMTL3 RTL, 0 Py fallback)
  # ------------------------------------------------------------------
  core_box = d.container(
      10, 10, 354, 320,
      title="RV64GCLinuxCoreRTL (PyMTL3 Native RTL)",
      style="neutral",
      dashed=False,
      sw=1.25,
      fs=11.5,
  )

  # Row 1: Front-End Fetch/Decompress, Register Files, Privileged CSRs
  ibuf = d.box(22, 34, 108, 42, "8B Fetch Buf (ibuf)\n+ RVC Decomp.", style="reg", sw=0.95, fs=10.5)
  rf   = d.array_box(144, 34, 100, 42, "x0..x31 (64b)\nf0..f31 (64b)", ticks=4, style="reg", sw=0.95, fs=10.5)
  csr  = d.box(256, 34, 96, 42, "Priv v1.12 CSRs\nM/S/U & Traps", style="control", sw=0.95, fs=10.5)

  # Row 2: Unified In-Order Rocket-Style Control FSM (Decode / Issue / Commit)
  fsm = d.box(22, 94, 330, 24, "In-Order Rocket-Style Control FSM (Decode, Issue, WFI, Commit)", style="control", sw=1.0, fs=10.5)

  # Row 3: Execution Units (dispatched by Control FSM)
  alu = d.box(22, 136, 108, 44, "AluMulDivRTL\nRV64I + RV64M", style="neutral", sw=0.95, fs=10.5)
  fpu = d.box(144, 136, 100, 44, "FpuRTL (FD)\nIEEE-754 + FS", style="neutral", sw=0.95, fs=10.5)
  amo = d.box(256, 136, 96, 44, "RV64A Unit\nLR/SC + AMO", style="neutral", sw=0.95, fs=10.5)

  # Row 4: Sv39 MMU & Load/Store Subsystem
  mmu_box = d.container(
      22, 198, 330, 120,
      title="Sv39 MMU & Load/Store Subsystem",
      style="gray_tint",
      dashed=True,
      sw=0.85,
      fs=10.5,
  )
  tlb = d.sram(32, 228, 108, 48, "Sv39TlbRTL\n64×4K + 4×2M/1G", clk=True, style="reg", sw=0.95, fs=10.0)
  ptw = d.box(152, 228, 90, 48, "Sv39 PTW\n3-Level Walk", style="control", sw=0.95, fs=10.0)
  lsu = d.box(254, 228, 88, 48, "Misaligned LSU\n1/2/4/8B Split", style="interface", sw=0.95, fs=10.0)
  sfence = d.box(32, 286, 310, 22, "SFENCE.VMA (1-cyc Flush)  |  ASID / SUM / MXR / A,D", style="neutral", sw=0.85, fs=9.5)

  # Architecturally faithful internal wires:
  # Row 1 <-> Row 2 (Control FSM)
  d.wire([ibuf.bottom(), (ibuf.cx, fsm.y)], arrow_size="xs", sw=0.9)
  d.wire([rf.bottom(), (rf.cx, fsm.y)], arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.9)
  d.wire([csr.bottom(), (csr.cx, fsm.y)], color="ctrl_blue", arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.9)

  # Row 2 (Control FSM) -> Row 3 (Execution Units)
  d.wire([(alu.cx, fsm.bottom_y), alu.top()], arrow_size="xs", sw=0.9)
  d.wire([(fpu.cx, fsm.bottom_y), fpu.top()], arrow_size="xs", sw=0.9)
  d.wire([(amo.cx, fsm.bottom_y), amo.top()], arrow_size="xs", sw=0.9)

  # Row 3 (Effective Address from ALU + Atomic RMW from RV64A) -> Row 4 (Sv39 MMU & LSU)
  # Route down right of the dashed container title (at amo.cx = 304) and distribute cleanly
  d.wire([(alu.cx, alu.bottom_y), (alu.cx, 189), (amo.cx, 189)], arrow_end=False, sw=0.9)
  d.wire([amo.bottom(), (amo.cx, 189)], arrow_end=False, sw=0.9)
  d.dot(amo.cx, 189, r=1.8)
  d.wire([(amo.cx, 189), (amo.cx, 218)], arrow_end=False, sw=0.9)
  d.wire([(tlb.cx, 218), (amo.cx, 218)], arrow_end=False, sw=0.9)
  d.dot(ptw.cx, 218, r=1.8)
  d.dot(lsu.cx, 218, r=1.8)
  d.wire([(tlb.cx, 218), tlb.top()], arrow_size="xs", sw=0.9)
  d.wire([(ptw.cx, 218), ptw.top()], arrow_size="xs", sw=0.9)
  d.wire([(lsu.cx, 218), lsu.top()], arrow_size="xs", sw=0.9)
  d.wire([tlb.right(), ptw.left()], arrow_size="xs", sw=0.9)
  d.wire([ptw.right(), lsu.left()], arrow_size="xs", sw=0.9)
  d.wire([(tlb.cx, sfence.y), tlb.bottom()], color="ctrl_blue", arrow_size="xs", sw=0.85)

  # ------------------------------------------------------------------
  # Right Container: QEMU virt-Compatible Linux SoC Bus (wider corridor & right gutter)
  # ------------------------------------------------------------------
  soc_box = d.container(
      448, 10, 206, 320,
      title="QEMU virt-Compatible SoC",
      style="neutral",
      dashed=False,
      sw=1.25,
      fs=11.5,
  )

  bootrom = d.box(460, 34, 174, 34, "BootROM + FDT/DTB v17\n0x0000_1000 (64 KiB)", style="tool", sw=0.95, fs=10.0)
  syscon  = d.box(460, 78, 174, 32, "SiFive Test Finisher\n0x0010_0000 (SRST)", style="tool", sw=0.95, fs=10.0)
  clint   = d.box(460, 120, 174, 38, "CLINT (mtime / mtimecmp)\n0x0200_0000 → mtip, msip", style="interface", sw=0.95, fs=10.0)
  plic    = d.box(460, 168, 174, 38, "SiFive PLIC (31 IRQs, M/S)\n0x0C00_0000 → meip, seip", style="interface", sw=0.95, fs=10.0)
  uart    = d.box(460, 216, 174, 38, "NS16550A UART (IRQ #10)\n0x1000_0000 (Console)", style="interface", sw=0.95, fs=10.0)
  dram    = d.sram(460, 268, 174, 48, "Main DRAM (128 MiB)\nOpenSBI + Linux + initrd", clk=False, style="reg", sw=0.95, fs=10.0)

  # UART -> PLIC IRQ #10 feedback wire with generous 12 px right stem
  d.wire(
      [(uart.right_x, uart.cy), (uart.right_x + 12, uart.cy), (uart.right_x + 12, plic.cy), (plic.right_x, plic.cy)],
      color="ctrl_blue",
      arrow_size="xs",
      sw=0.9,
  )

  # ------------------------------------------------------------------
  # Interconnect Corridor (Core <-> SoC, 84 px wide, uniform xs arrows)
  # ------------------------------------------------------------------
  # Two-wire imem bus (matching dmem req/resp)
  d.wire(
      [(core_box.right_x, 44), (soc_box.x, 44)],
      arrow_size="xs",
      sw=0.95,
      label="imem req",
      label_dy=-5.5,
      label_fs=9.5,
  )
  d.wire(
      [(soc_box.x, 64), (core_box.right_x, 64)],
      arrow_size="xs",
      sw=0.95,
      label="imem resp (64b)",
      label_dy=11.0,
      label_fs=9.2,
  )
  # CLINT & PLIC sideband signals (SoC -> Core, uniform xs blue arrows)
  d.wire(
      [(soc_box.x, 140), (core_box.right_x, 140)],
      color="ctrl_blue",
      arrow_size="xs",
      sw=0.95,
      label="mtime, mtip/msip",
      label_dy=-5.5,
      label_fs=9.2,
  )
  d.wire(
      [(soc_box.x, 186), (core_box.right_x, 186)],
      color="ctrl_blue",
      arrow_size="xs",
      sw=0.95,
      label="meip, seip",
      label_dy=-5.5,
      label_fs=9.5,
  )
  # Two-wire dmem bus
  d.wire(
      [(core_box.right_x, 248), (soc_box.x, 248)],
      arrow_size="xs",
      sw=0.95,
      label="dmem req",
      label_dy=-5.5,
      label_fs=9.5,
  )
  d.wire(
      [(soc_box.x, 272), (core_box.right_x, 272)],
      arrow_size="xs",
      sw=0.95,
      label="dmem resp",
      label_dy=11.0,
      label_fs=9.5,
  )

  out_svg = os.path.join(OUT_DIR, "core_soc_architecture.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


def gen_sim_translation_flow() -> str:
  """Diagram 2: Multi-backend PyMTL3 native, sim_cpp, and sim_rust flow."""
  d = BattenDiagram(
      width=560,
      height=260,
      font_mode="times",
      title="PyMTL3 Multi-Backend Simulation and Translation Flow",
      desc="Single-source PyMTL3 RV64GC RTL compiled and verified across Python, C++17 sim_cpp, and Rust sim_rust.",
  )

  rtl_src = d.box(
      135, 10, 290, 34,
      "Pluggable PyMTL3 RV64GC Core (rv64gc_linux/cores/<name>)\n14 RTL Blocks (fsm)  |  0 Python Fallback  |  ≤64b Native Ops",
      style="reg",
      sw=1.2,
      fs=10.2,
  )

  py_pass = d.tool_box(16, 70, 160, 44, "Native PyMTL3\nDefaultPassGroup\n(Pure Python, VCD/Trace)", style="neutral", sw=1.0, fs=10.0)
  rust_pass = d.tool_box(200, 70, 160, 44, "Rust Engine (sim_rust)\nRustSim / RustCompiled\n(Cranelift JIT, ~7.8 Mc/s)", style="tool", sw=1.0, fs=10.0)
  cpp_pass = d.tool_box(384, 70, 160, 44, "C++17 Engine (sim_cpp)\nCppSim / CppCompiled\n& Standalone Export", style="interface", sw=1.0, fs=10.0)

  py_exec = d.box(16, 138, 160, 42, "LinuxSoCSystem (CL)\nUnit + Privileged Tests\n& Early Boot Cross-Check", style="neutral", sw=0.95, fs=9.8)
  rust_exec = d.box(200, 138, 160, 42, "LinuxSoCSystem (JIT)\nFast ISA / Sv39 Suite\n(32 Default / 33 Tests)", style="tool", sw=0.95, fs=9.8)
  cpp_exec = d.box(384, 138, 160, 42, "Zero-Python C++17 SoC\nOpenSBI 1.9 + Linux 7.3\n+ BusyBox (8.39 Mc/s)", style="interface", sw=1.05, fs=9.8)

  parity = d.box(
      16, 204, 528, 30,
      "Bit-Exact Cycle-by-Cycle Equivalence Across All 6 Backends (PC, minstret, CSRs, UART)",
      style="reg",
      sw=1.15,
      fs=10.5,
  )

  mid_y = 56
  d.wire([rtl_src.bottom(), (rtl_src.cx, mid_y)], arrow_end=False, sw=1.0)
  d.wire([(py_pass.cx, mid_y), (cpp_pass.cx, mid_y)], arrow_end=False, sw=1.0)
  d.dot(rtl_src.cx, mid_y, r=2.0)
  d.wire([(py_pass.cx, mid_y), py_pass.top()], arrow_size="xs", sw=1.0)
  d.wire([(rust_pass.cx, mid_y), rust_pass.top()], arrow_size="xs", sw=1.0)
  d.wire([(cpp_pass.cx, mid_y), cpp_pass.top()], arrow_size="xs", sw=1.0)

  d.wire([py_pass.bottom(), py_exec.top()], arrow_size="xs", sw=1.0)
  d.wire([rust_pass.bottom(), rust_exec.top()], arrow_size="xs", sw=1.0)
  d.wire([cpp_pass.bottom(), cpp_exec.top()], arrow_size="xs", sw=1.0)

  d.wire([py_exec.bottom(), (py_exec.cx, parity.y)], arrow_size="xs", sw=1.0)
  d.wire([rust_exec.bottom(), (rust_exec.cx, parity.y)], arrow_size="xs", sw=1.0)
  d.wire([cpp_exec.bottom(), (cpp_exec.cx, parity.y)], arrow_size="xs", sw=1.0)

  out_svg = os.path.join(OUT_DIR, "sim_translation_flow.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


if __name__ == "__main__":
  s1 = gen_core_soc_architecture()
  s2 = gen_sim_translation_flow()
  print("Generated:", s1)
  print("Generated:", s2)

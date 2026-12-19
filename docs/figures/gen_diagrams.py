#!/usr/bin/env python3
"""
========================================================================
docs/figures/gen_diagrams.py
========================================================================
Generates publication-grade SVG and high-DPI PNG architecture and
benchmark diagrams for `pymtl3-core` using `batten_svg.py`
(`yo96/cb-skills`).

Diagrams produced:
  1. core_soc_architecture.{svg,png} — Pluggable core contract & QEMU
     `virt`-compatible Linux SoC.
  2. cores_microarch.{svg,png}       — Three-panel comparison of `fsm`,
     `in-order`, and configurable 5-wide `ooo` RTL cores.
  3. sim_translation_flow.{svg,png}  — Single-source PyMTL3 RTL across
     all 6 simulation backends (Python, sim_rust, sim_cpp).
  4. benchmarks_comparison.{svg,png} — Simulated core IPC across 6
     RV64GC benchmarks and 6-backend simulation throughput (log kIPS).

Author : Moyang Wang (moyangwang@gmail.com)
"""

import math
import os
import sys

SKILL_SCRIPTS = os.path.expanduser(
    "~/.gemini/config/plugins/cb-skills/skills/batten-draw/scripts"
)
if os.path.isdir(SKILL_SCRIPTS):
  sys.path.insert(0, SKILL_SCRIPTS)

from batten_svg import BattenDiagram, PALETTE

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def gen_core_soc_architecture() -> str:
  """Diagram 1: Pluggable RV64GC Core Interface & QEMU-virt SoC."""
  d = BattenDiagram(
      width=660,
      height=350,
      font_mode="times",
      title="Pluggable PyMTL3 RV64GC Core and Linux SoC Architecture",
      desc=(
          "Pluggable RV64GC core slot (fsm, in-order, ooo) connected via a "
          "validated port contract to QEMU virt-compatible SoC peripherals."
      ),
  )

  # ------------------------------------------------------------------
  # Left Container: Pluggable Core Slot (Pure PyMTL3 RTL, 0 Py fallback)
  # ------------------------------------------------------------------
  core_box = d.container(
      10, 10, 354, 320,
      title="Pluggable Core Slot (rv64gc_linux/cores/<name>)",
      style="neutral",
      dashed=False,
      sw=1.25,
      fs=11.5,
  )

  # Row 1: Front-End, Architectural Register Files, Privileged CSRs
  ibuf = d.box(22, 34, 108, 42, "Fetch & RvcDecomp\n16b/32b + Opt. I$/BPU", style="reg", sw=0.95, fs=10.1)
  rf   = d.array_box(144, 34, 100, 42, "x0..x31 (64b)\nf0..f31 (64b)", ticks=4, style="reg", sw=0.95, fs=10.5)
  csr  = d.box(256, 34, 96, 42, "Priv v1.12 CSRs\nM/S/U & Traps", style="control", sw=0.95, fs=10.2)

  # Row 2: Swappable Core Microarchitecture Ribbon
  engine = d.box(
      22, 94, 330, 24,
      "Pluggable Engine:  fsm (16-St)  |  in-order (5-Stg)  |  ooo (W=5)",
      style="highlight",
      sw=1.05,
      fs=10.3,
  )

  # Row 3: Shared Functional Subunits (rv64gc_linux/rtl/)
  alu = d.box(22, 136, 108, 44, "AluMulDivRTL\nRV64I + RV64M", style="neutral", sw=0.95, fs=10.3)
  fpu = d.box(144, 136, 100, 44, "FpuRTL (FD)\nIEEE-754 + FS", style="neutral", sw=0.95, fs=10.3)
  amo = d.box(256, 136, 96, 44, "RV64A Unit\nLR/SC + AMO", style="neutral", sw=0.95, fs=10.3)

  # Row 4: Sv39 MMU & Load/Store Subsystem (align LSU cx with AMO cx = 304)
  mmu_box = d.container(
      22, 198, 330, 120,
      title="Sv39 MMU & Load/Store Subsystem",
      style="gray_tint",
      dashed=True,
      sw=0.85,
      fs=10.5,
  )
  tlb = d.sram(32, 228, 108, 48, "Sv39TlbRTL\n64×4K + 4×2M/1G", clk=True, style="reg", sw=0.95, fs=10.0)
  ptw = d.box(152, 228, 94, 48, "Sv39 PTW\n3-Level Walk", style="control", sw=0.95, fs=10.0)
  lsu = d.box(260, 228, 88, 48, "LSU / OOO SQ\n1/2/4/8B Split", style="interface", sw=0.95, fs=10.0)
  sfence = d.box(32, 286, 316, 22, "SFENCE.VMA (1-cyc Flush)  |  ASID / SUM / MXR / A,D", style="neutral", sw=0.85, fs=9.5)

  # Internal wires: Row 1 <-> Row 2
  d.wire([ibuf.bottom(), (ibuf.cx, engine.y)], arrow_size="xs", sw=0.9)
  d.wire([rf.bottom(), (rf.cx, engine.y)], arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.9)
  d.wire([csr.bottom(), (csr.cx, engine.y)], color="ctrl_blue", arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.9)

  # Row 2 -> Row 3
  d.wire([(alu.cx, engine.bottom_y), alu.top()], arrow_size="xs", sw=0.9)
  d.wire([(fpu.cx, engine.bottom_y), fpu.top()], arrow_size="xs", sw=0.9)
  d.wire([(amo.cx, engine.bottom_y), amo.top()], arrow_size="xs", sw=0.9)

  # Row 3 -> Row 4 (straight vertical drop at x = 304 = amo.cx == lsu.cx)
  d.wire([(alu.cx, alu.bottom_y), (alu.cx, 189), (amo.cx, 189)], arrow_end=False, sw=0.9)
  d.wire([amo.bottom(), (amo.cx, 189)], arrow_end=False, sw=0.9)
  d.dot(amo.cx, 189, r=1.8)
  d.wire([(amo.cx, 189), lsu.top()], arrow_size="xs", sw=0.9)
  d.wire([(tlb.cx, 218), (amo.cx, 218)], arrow_end=False, sw=0.9)
  d.dot(ptw.cx, 218, r=1.8)
  d.dot(amo.cx, 218, r=1.8)
  d.wire([(tlb.cx, 218), tlb.top()], arrow_size="xs", sw=0.9)
  d.wire([(ptw.cx, 218), ptw.top()], arrow_size="xs", sw=0.9)
  d.wire([tlb.right(), ptw.left()], arrow_size="xs", sw=0.9)
  d.wire([ptw.right(), lsu.left()], arrow_size="xs", sw=0.9)
  d.wire([(tlb.cx, sfence.y), tlb.bottom()], color="ctrl_blue", arrow_size="xs", sw=0.85)

  # ------------------------------------------------------------------
  # Right Container: QEMU virt-Compatible Linux SoC Bus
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

  # UART -> PLIC IRQ #10 feedback wire
  d.wire(
      [(uart.right_x, uart.cy), (uart.right_x + 12, uart.cy), (uart.right_x + 12, plic.cy), (plic.right_x, plic.cy)],
      color="ctrl_blue",
      arrow_size="xs",
      sw=0.9,
  )

  # ------------------------------------------------------------------
  # Interconnect Corridor (Core Contract <-> SoC, 84 px wide)
  # ------------------------------------------------------------------
  d.wire(
      [(core_box.right_x, 46), (soc_box.x, 46)],
      arrow_size="xs", sw=0.95, label="imem req", label_dy=-9.0, label_fs=9.5,
  )
  d.wire(
      [(soc_box.x, 66), (core_box.right_x, 66)],
      arrow_size="xs", sw=0.95, label="imem resp (64b)", label_dy=8.5, label_fs=9.2,
  )
  d.wire(
      [(soc_box.x, 140), (core_box.right_x, 140)],
      color="ctrl_blue", arrow_size="xs", sw=0.95, label="mtime, mtip/msip", label_dy=-9.0, label_fs=9.2,
  )
  d.wire(
      [(soc_box.x, 186), (core_box.right_x, 186)],
      color="ctrl_blue", arrow_size="xs", sw=0.95, label="meip, seip", label_dy=-9.0, label_fs=9.5,
  )
  d.wire(
      [(core_box.right_x, 248), (soc_box.x, 248)],
      arrow_size="xs", sw=0.95, label="dmem req", label_dy=-9.0, label_fs=9.5,
  )
  d.wire(
      [(soc_box.x, 272), (core_box.right_x, 272)],
      arrow_size="xs", sw=0.95, label="dmem resp", label_dy=8.5, label_fs=9.5,
  )
  d.text(
      406, 315, "Core Interface\nContract", fs=9.0, italic=True,
      color="#444444", anchor="middle",
  )

  out_svg = os.path.join(OUT_DIR, "core_soc_architecture.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


def gen_cores_microarch() -> str:
  """Diagram 2: Side-by-side 3-panel comparison of fsm, in-order, and ooo."""
  d = BattenDiagram(
      width=730,
      height=360,
      font_mode="times",
      title="Three Pluggable PyMTL3 RV64GC Core Microarchitectures",
      desc=(
          "Comparison of fsm (multi-cycle FSM), in-order (5-stage pipeline), "
          "and configurable 5-wide ooo (superscalar out-of-order) RTL cores."
      ),
  )

  # ==================================================================
  # Panel (a): fsm (Multi-Cycle FSM) — x = 10..202 (w = 192)
  # ==================================================================
  a_x, a_w = 10, 192
  p_a = d.container(a_x, 10, a_w, 322, title="fsm (Multi-Cycle FSM)", style="neutral", sw=1.15, fs=11.5)

  a_fe = d.box(20, 34, 172, 38, "8B Fetch Buffer (ibuf)\n1× RvcDecompressorRTL", style="reg", sw=0.95, fs=10.6)
  a_fsm = d.box(20, 86, 172, 42, "16-State Control FSM\nFetch→Dec→Ex→Mem→WB", style="control", sw=0.95, fs=10.5)
  a_alu = d.box(20, 144, 82, 38, "AluMulDiv\nRV64IM", style="neutral", sw=0.95, fs=10.5)
  a_fpu = d.box(110, 144, 82, 38, "FpuRTL +\nRV64A", style="neutral", sw=0.95, fs=10.5)
  a_mmu = d.sram(20, 196, 172, 42, "Shared Sv39TlbRTL + PTW\nMisaligned Byte-Split LSU", clk=True, style="interface", sw=0.95, fs=10.4)
  a_rf  = d.array_box(20, 252, 172, 36, "x0..x31 / f0..f31 / CSRs", ticks=4, style="reg", sw=0.95, fs=10.6)
  a_stat = d.box(20, 298, 172, 24, "14 Blks | 0.32 IPC | 1.87B Boot", style="gray_tint", sw=0.85, fs=10.0)

  d.wire([a_fe.bottom(), a_fsm.top()], arrow_size="xs", sw=0.9)
  d.wire([(a_alu.cx, a_fsm.bottom_y), a_alu.top()], arrow_size="xs", sw=0.9)
  d.wire([(a_fpu.cx, a_fsm.bottom_y), a_fpu.top()], arrow_size="xs", sw=0.9)
  d.wire([(a_alu.cx, a_alu.bottom_y), (a_alu.cx, a_mmu.y)], arrow_size="xs", sw=0.9)
  d.wire([(a_fpu.cx, a_fpu.bottom_y), (a_fpu.cx, a_mmu.y)], arrow_size="xs", sw=0.9)
  d.wire([a_mmu.bottom(), a_rf.top()], arrow_size="xs", sw=0.9)
  d.subpanel_caption(a_x + a_w / 2, 348, "(a) fsm (Baseline Scalar)", fs=11.5)

  # ==================================================================
  # Panel (b): in-order (5-Stage Pipeline) — x = 214..442 (w = 228)
  # ==================================================================
  b_x, b_w = 214, 228
  p_b = d.container(b_x, 10, b_w, 322, title="in-order (5-Stage Pipeline)", style="neutral", sw=1.15, fs=11.5)

  b_if  = d.box(224, 34, 184, 40, "IF: 512B L1 I$ + 64E BTB\n64E 2b-GShare + 8E RAS", style="reg", sw=0.95, fs=10.5)
  b_id  = d.box(224, 86, 184, 36, "ID: RVC Decomp + RegRead\nScoreboard & Load-Use Stall", style="control", sw=0.95, fs=10.4)
  b_ex  = d.box(224, 134, 184, 42, "EX: AluMulDiv + FpuRTL\nFull Int/FP Bypass + BrChk", style="neutral", sw=0.95, fs=10.5)
  b_mem = d.sram(224, 188, 184, 44, "MEM: Split I/D Sv39TlbRTL\nShared PTW + LSU + RV64A", clk=True, style="interface", sw=0.95, fs=10.4)
  b_wb  = d.array_box(224, 246, 184, 40, "WB: Int/FP RF Writeback\nCSR Commit + I$ Store Snoop", ticks=4, style="reg", sw=0.95, fs=10.4)
  b_stat = d.box(224, 298, 208, 24, "15 Blks | 0.78 IPC | 740M Boot", style="gray_tint", sw=0.85, fs=10.0)

  d.wire([b_if.bottom(), b_id.top()], arrow_size="xs", sw=0.9)
  d.wire([b_id.bottom(), b_ex.top()], arrow_size="xs", sw=0.9)
  d.wire([b_ex.bottom(), b_mem.top()], arrow_size="xs", sw=0.9)
  d.wire([b_mem.bottom(), b_wb.top()], arrow_size="xs", sw=0.9)

  # Right forwarding / flush corridor inside Panel (b): x = 418..434
  d.wire(
      [(b_ex.right_x, b_ex.cy + 6), (418, b_ex.cy + 6), (418, b_ex.cy - 8), (b_ex.right_x, b_ex.cy - 8)],
      color="ctrl_blue", arrow_size="xxs", sw=0.85,
  )
  d.wire(
      [(b_mem.right_x, b_mem.cy), (426, b_mem.cy), (426, b_ex.cy), (b_ex.right_x, b_ex.cy)],
      color="ctrl_blue", arrow_size="xxs", sw=0.85,
  )
  d.wire(
      [(b_wb.right_x, b_wb.cy), (434, b_wb.cy), (434, b_id.cy), (b_id.right_x, b_id.cy)],
      color="ctrl_blue", arrow_size="xxs", sw=0.85,
  )
  # Mispredict redirect (cbatten.gpl Red C #c51717) from EX to IF
  d.wire(
      [(b_ex.right_x, b_ex.cy - 14), (422, b_ex.cy - 14), (422, b_if.cy), (b_if.right_x, b_if.cy)],
      color="#c51717", arrow_size="xxs", sw=0.9,
  )
  d.text(429, 130, "Fwd", fs=9.2, color="#1b75bc", anchor="middle", rotate=-90)
  d.text(414, 72, "Redir", fs=9.2, color="#c51717", anchor="middle", rotate=-90)
  d.subpanel_caption(b_x + b_w / 2, 348, "(b) in-order (5-Stage Pipelined)", fs=11.5)

  # ==================================================================
  # Panel (c): ooo (Configurable W-Wide OOO, default W=5) — x = 454..726 (w = 272)
  # ==================================================================
  c_x, c_w = 454, 272
  p_c = d.container(c_x, 10, c_w, 322, title="ooo (Configurable W-Wide, W=5)", style="neutral", sw=1.15, fs=11.5)

  c_fe = d.box(464, 34, 224, 40, "Fetch: 1 KiB Multi-Line I$ (32B/c)\nW×RvcDecomp + BPU → F2D", style="reg", sw=0.95, fs=10.3)
  c_rn = d.box(464, 86, 224, 38, "W-Wide Decode & Rename\n32-Int/FP RAT + 32-Entry ROB", style="control", sw=0.95, fs=10.3)
  c_iq = d.array_box(464, 136, 224, 32, "16-Entry Age-Ordered Issue Queue", ticks=4, style="tool", sw=0.95, fs=10.4)

  # Three parallel execution lanes under IQ
  c_alu = d.stacked_box(464, 182, 74, 46, "W×AluMul\n(5 Pipes)", copies=2, offset=3.0, style="neutral", sw=0.9, fs=9.8)
  c_lsu = d.box(546, 182, 86, 46, "OOO LSU\n8-SQ + STLF\nSplit I/D TLB", style="interface", sw=0.95, fs=9.4)
  c_fpu = d.box(638, 182, 50, 46, "FpuRTL\n(FD)", style="neutral", sw=0.95, fs=9.8)

  c_wb = d.box(464, 242, 224, 44, "W+3 CDB Wakeup & In-Order Commit\nW-Wide Retire + MMIO/CSR + SQ", style="highlight", sw=0.95, fs=10.2)
  c_stat = d.box(464, 298, 252, 24, "22 Blks | 1.59 IPC | 466M Boot", style="gray_tint", sw=0.85, fs=10.0)

  d.wire([c_fe.bottom(), c_rn.top()], arrow_size="xs", sw=0.9)
  d.wire([c_rn.bottom(), c_iq.top()], arrow_size="xs", sw=0.9)
  d.wire([(c_alu.cx, c_iq.bottom_y), c_alu.top()], arrow_size="xs", sw=0.9)
  d.wire([(c_lsu.cx, c_iq.bottom_y), c_lsu.top()], arrow_size="xs", sw=0.9)
  d.wire([(c_fpu.cx, c_iq.bottom_y), c_fpu.top()], arrow_size="xs", sw=0.9)
  d.wire([c_alu.bottom(), (c_alu.cx, c_wb.y)], arrow_size="xs", sw=0.9)
  d.wire([c_lsu.bottom(), (c_lsu.cx, c_wb.y)], arrow_size="xs", sw=0.9)
  d.wire([c_fpu.bottom(), (c_fpu.cx, c_wb.y)], arrow_size="xs", sw=0.9)

  # Right CDB wakeup (blue, x=703) & Eager Squash/RAT restore (Red C #c51717, x=718)
  d.wire(
      [(c_wb.right_x, c_wb.cy + 6), (703, c_wb.cy + 6), (703, c_iq.cy), (c_iq.right_x, c_iq.cy)],
      color="ctrl_blue", arrow_size="xxs", sw=0.85,
  )
  d.wire(
      [(c_wb.right_x, c_wb.cy - 8), (718, c_wb.cy - 8), (718, c_fe.cy), (c_fe.right_x, c_fe.cy)],
      color="#c51717", arrow_size="xxs", sw=0.9,
  )
  d.add_raw(
      f'<circle cx="718" cy="{c_rn.cy}" r="1.7" fill="#c51717"/>',
      layer="wires", bbox=(716, c_rn.cy - 2, 720, c_rn.cy + 2),
  )
  d.wire([(718, c_rn.cy), (c_rn.right_x, c_rn.cy)], color="#c51717", arrow_size="xxs", sw=0.9)
  d.text(695, 200, "CDB", fs=9.2, color="#1b75bc", anchor="middle", rotate=-90)
  d.text(708, 72, "Squash", fs=9.2, color="#c51717", anchor="middle", rotate=-90)
  d.subpanel_caption(c_x + c_w / 2, 348, "(c) ooo (5-Wide Superscalar OOO)", fs=11.5)

  out_svg = os.path.join(OUT_DIR, "cores_microarch.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


def gen_sim_translation_flow() -> str:
  """Diagram 3: Multi-backend PyMTL3 native, sim_rust, and sim_cpp flow."""
  d = BattenDiagram(
      width=560,
      height=262,
      font_mode="times",
      title="PyMTL3 Multi-Backend Simulation and Translation Flow",
      desc=(
          "Single-source PyMTL3 RV64GC RTL (fsm, in-order, ooo) compiled and "
          "verified across Python, Rust sim_rust, and C++17 sim_cpp."
      ),
  )

  rtl_src = d.box(
      70, 10, 420, 36,
      "Pluggable PyMTL3 RV64GC Cores (rv64gc_linux/cores/<name>)\n"
      "fsm (14) | in-order (15) | ooo W=5 (22) RTL Blks  —  0 Python Fallback",
      style="reg",
      sw=1.2,
      fs=10.0,
  )

  py_pass = d.tool_box(
      16, 72, 160, 44,
      "Native PyMTL3\nDefaultPassGroup\n(Pure Python, 0.4–1.8 kc/s)",
      style="neutral", sw=1.0, fs=9.8,
  )
  rust_pass = d.tool_box(
      200, 72, 160, 44,
      "Rust Engine (sim_rust)\nRustSim / RustCompiled\n(Cranelift JIT, 197–333 kc/s)",
      style="tool", sw=1.0, fs=9.8,
  )
  cpp_pass = d.tool_box(
      384, 72, 160, 44,
      "C++17 Engine (sim_cpp)\nCppSim / CppCompiled\n& Standalone Export",
      style="interface", sw=1.0, fs=9.8,
  )

  py_exec = d.box(
      16, 140, 160, 44,
      "LinuxSoCSystem (CL)\nUnit + Privileged Tests\n& Early Boot Cross-Check",
      style="neutral", sw=0.95, fs=9.6,
  )
  rust_exec = d.box(
      200, 140, 160, 44,
      "LinuxSoCSystem (JIT)\nShared + Microarch Suites\n(up to 276 kIPS on ooo)",
      style="tool", sw=0.95, fs=9.6,
  )
  cpp_exec = d.box(
      384, 140, 160, 44,
      "Zero-Python C++17 SoC\nAll 3 Cores Boot Linux 7.3\n(up to 8.59 Mc/s / 4.05 MIPS)",
      style="interface", sw=1.05, fs=9.6,
  )

  parity = d.box(
      16, 208, 528, 30,
      "Bit-Exact Cycle-by-Cycle Equivalence Across All 3 Cores & 6 Backends (PC, minstret, CSRs, UART)",
      style="reg",
      sw=1.15,
      fs=10.1,
  )

  mid_y = 58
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


def gen_benchmarks_comparison() -> str:
  """Diagram 4: Batten-style 2-panel benchmark & simulation throughput figure."""
  d = BattenDiagram(
      width=730,
      height=296,
      font_mode="times",
      title="RV64GC Core Performance and Multi-Backend Simulation Throughput",
      desc=(
          "(a) Simulated IPC across 6 bare-metal benchmarks and suite average "
          "for fsm, in-order, and 5-wide ooo; (b) effective simulation "
          "throughput (IPS, log scale) across all 6 PyMTL3 backends."
      ),
  )

  # Semantic cbatten.gpl bar styles:
  # fsm      = neutral/gray (#e6e6e6 fill, #000000 stroke)
  # in-order = control Blue B (#9be3f5 fill, #004455 stroke)
  # ooo      = reg Green B (#ccf59f fill, #2b5400 stroke)
  series_meta = [
      ("fsm",      "#e6e6e6", "#000000"),
      ("in-order", "#9be3f5", "#004455"),
      ("ooo (W=5)", "#ccf59f", "#2b5400"),
  ]

  # Shared compact horizontal legend at top center (d.text centers on y)
  leg_y = 8
  leg_x = 224
  for idx, (name, fill, stroke) in enumerate(series_meta):
    bx = leg_x + idx * 98
    d.add_raw(
        f'<rect x="{bx}" y="{leg_y}" width="12" height="11" fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>',
        layer="blocks", bbox=(bx, leg_y, bx + 12, leg_y + 11),
    )
    d.text(bx + 17, leg_y + 5.5, name, fs=11.0, anchor="start")

  # ==================================================================
  # Panel (a): Simulated Core IPC (Linear 0 .. 4.9)
  # ==================================================================
  ax0, ay0, aw, ah = 46, 32, 316, 152
  ax1, ay1 = ax0 + aw, ay0 + ah

  # Plot frame & horizontal gridlines
  d.add_raw(
      f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#ffffff" stroke="#000000" stroke-width="1.05"/>',
      layer="containers", bbox=(ax0, ay0, ax1, ay1),
  )
  y_max_a = 4.9
  for tick in [0, 1, 2, 3, 4]:
    ty = ay1 - (tick / y_max_a) * ah
    if tick > 0:
      d.add_raw(
          f'<line x1="{ax0}" y1="{ty:.1f}" x2="{ax1}" y2="{ty:.1f}" stroke="#b3b3b3" stroke-width="0.65" stroke-dasharray="2.5,2"/>',
          layer="wires", bbox=(ax0, ty, ax1, ty),
      )
    d.add_raw(
        f'<line x1="{ax0 - 3}" y1="{ty:.1f}" x2="{ax0}" y2="{ty:.1f}" stroke="#000000" stroke-width="0.9"/>',
        layer="wires", bbox=(ax0 - 3, ty, ax0, ty),
    )
    d.text(ax0 - 6, ty, f"{tick}", fs=10.5, anchor="end")

  d.text(14, ay0 + ah / 2, "Simulated IPC (inst/cyc)", fs=11.2, anchor="middle", rotate=-90)

  perf_data = [
      ("Dhry",   0.290, 0.652, 1.192),
      ("CoreM",  0.318, 0.795, 1.467),
      ("MatMul", 0.294, 0.811, 1.947),
      ("Qsort",  0.344, 0.845, 1.789),
      ("DAXPY",  0.238, 0.703, 1.266),
      ("ILP-5",  0.436, 1.000, 4.235),
      ("Suite",  0.315, 0.784, 1.589),
  ]
  n_a = len(perf_data)
  grp_w_a = aw / n_a
  bar_w_a = 11.2
  for i, (lbl, v0, v1, v2) in enumerate(perf_data):
    cx = ax0 + (i + 0.5) * grp_w_a
    if i == n_a - 1:
      sep_x = ax0 + i * grp_w_a
      d.add_raw(
          f'<line x1="{sep_x:.1f}" y1="{ay0}" x2="{sep_x:.1f}" y2="{ay1}" stroke="#8c8c8c" stroke-width="0.85" stroke-dasharray="3,2"/>',
          layer="wires", bbox=(sep_x, ay0, sep_x, ay1),
      )
    vals = [v0, v1, v2]
    for j, val in enumerate(vals):
      bx = cx - 1.5 * bar_w_a + j * bar_w_a
      bh = (val / y_max_a) * ah
      by = ay1 - bh
      _, fill, stroke = series_meta[j]
      d.add_raw(
          f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w_a:.1f}" height="{bh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="0.95"/>',
          layer="blocks", bbox=(bx, by, bx + bar_w_a, ay1),
      )
      if j == 2:
        d.text(bx + bar_w_a / 2, by - 7.0, f"{val:.2f}", fs=9.5, anchor="middle", bold=(i == n_a - 1))
    d.text(cx, ay1 + 11.5, lbl, fs=10.3, anchor="middle", bold=(i == n_a - 1))

  # Compact Linux Boot Cycle Speedup Strip inside Panel (a) top-left pocket
  d.box(
      ax0 + 5, ay0 + 5, 224, 34,
      "Linux 7.3 Boot: fsm 1.87B → in-order 740M\n"
      "→ ooo 466M cycles (2.53× / 4.01× speedup)",
      style="tool", sw=0.9, fs=9.2,
  )

  d.subpanel_caption(ax0 + aw / 2, 218, "(a) Simulated Core IPC & Linux Boot Cycles", fs=11.5)

  # ==================================================================
  # Panel (b): Effective Simulation Throughput (Log10 IPS: 300 .. 25M)
  # ==================================================================
  bx0, by0, bw, bh_tot = 418, 32, 302, 152
  bx1, by1 = bx0 + bw, by0 + bh_tot

  d.add_raw(
      f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh_tot}" fill="#ffffff" stroke="#000000" stroke-width="1.05"/>',
      layer="containers", bbox=(bx0, by0, bx1, by1),
  )

  log_min, log_max = math.log10(300.0), math.log10(28_000_000.0)

  def y_log(ips: float) -> float:
    frac = (math.log10(ips) - log_min) / (log_max - log_min)
    return by1 - frac * bh_tot

  for tick_val, tick_lbl in [
      (1_000, "1k"),
      (10_000, "10k"),
      (100_000, "100k"),
      (1_000_000, "1M"),
      (10_000_000, "10M"),
  ]:
    ty = y_log(tick_val)
    d.add_raw(
        f'<line x1="{bx0}" y1="{ty:.1f}" x2="{bx1}" y2="{ty:.1f}" stroke="#b3b3b3" stroke-width="0.65" stroke-dasharray="2.5,2"/>',
        layer="wires", bbox=(bx0, ty, bx1, ty),
    )
    d.add_raw(
        f'<line x1="{bx0 - 3}" y1="{ty:.1f}" x2="{bx0}" y2="{ty:.1f}" stroke="#000000" stroke-width="0.9"/>',
        layer="wires", bbox=(bx0 - 3, ty, bx0, ty),
    )
    d.text(bx0 - 6, ty, tick_lbl, fs=10.2, anchor="end")

  d.text(378, by0 + bh_tot / 2, "Throughput (IPS, log)", fs=11.2, anchor="middle", rotate=-90)

  # Verified IPS from build/benchmark_results.json
  sim_data = [
      ("Py",    547,       888,       794),
      ("RustS", 1_647,     2_694,     2_487),
      ("CppS",  2_664,     4_446,     3_964),
      ("RustC", 99_838,    232_374,   275_745),
      ("CppC",  113_381,   258_268,   287_386),
      ("CppSA", 2_715_137, 4_051_879, 2_049_096),
  ]
  n_b = len(sim_data)
  grp_w_b = bw / n_b
  bar_w_b = 12.4
  for i, (lbl, v0, v1, v2) in enumerate(sim_data):
    cx = bx0 + (i + 0.5) * grp_w_b
    vals = [v0, v1, v2]
    best_j = max(range(3), key=lambda idx: vals[idx])
    for j, val in enumerate(vals):
      rx = cx - 1.5 * bar_w_b + j * bar_w_b
      ry = y_log(val)
      rh = by1 - ry
      _, fill, stroke = series_meta[j]
      d.add_raw(
          f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{bar_w_b:.1f}" height="{rh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="0.95"/>',
          layer="blocks", bbox=(rx, ry, rx + bar_w_b, by1),
      )
      if j == best_j:
        if val >= 1_000_000:
          val_txt = f"{val/1_000_000:.2f}M"
        elif val >= 10_000:
          val_txt = f"{val/1_000:.0f}k"
        else:
          val_txt = f"{val/1_000:.1f}k"
        d.text(rx + bar_w_b / 2, ry - 7.0, val_txt, fs=9.5, anchor="middle", bold=True)
    d.text(cx, by1 + 11.5, lbl, fs=10.3, anchor="middle")

  # Compact callout inside Panel (b) top-left pocket
  d.box(
      bx0 + 6, by0 + 5, 198, 34,
      "Wall-Clock Linux Boot (CppSA)\n"
      "in-order 152s < fsm 223s < ooo 289s",
      style="interface", sw=0.9, fs=9.3,
  )

  d.subpanel_caption(bx0 + bw / 2, 218, "(b) Effective Simulation Speed Across 6 Backends", fs=11.5)

  out_svg = os.path.join(OUT_DIR, "benchmarks_comparison.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


if __name__ == "__main__":
  for fn in [
      gen_core_soc_architecture,
      gen_cores_microarch,
      gen_sim_translation_flow,
      gen_benchmarks_comparison,
  ]:
    path = fn()
    print("Generated:", path)

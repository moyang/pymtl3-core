#!/usr/bin/env python3
"""
========================================================================
docs/figures/gen_diagrams.py
========================================================================
Generates publication-grade SVG and high-DPI PNG microarchitecture,
SoC, toolflow, and benchmark figures for `pymtl3-core` using
`batten_svg.py` (`yo96/cb-skills`, `cb-draw` V4 & `cb-plot`).

Diagrams produced:
  1. core_soc_architecture.{svg,png} — Hardware block diagram of the
     pluggable RV64GC core socket, Batten val/rdy stream contract, and
     QEMU `virt`-compatible SoC memory bus.
  2. cores_microarch.{svg,png}       — Three-panel hardware datapath &
     control schematics of `FsmProc`, `InOrderProc`, and `OooProc` (W=5).
  3. sim_translation_flow.{svg,png}  — Single-source PyMTL3 RV64GC RTL
     multi-backend simulation, SystemVerilog translation, and parity flow.
  4. benchmarks_comparison.{svg,png} — Simulated core IPC across 6
     RV64GC benchmarks and 6-backend simulation throughput (open L-axes).

Usage:
  python3 docs/figures/gen_diagrams.py [--png] [--dpi 192]

Author : Moyang Wang, Yanghui Ou
"""

import argparse
import math
import os
import shutil
import subprocess
import sys

_CANDIDATE_SKILL_DIRS = [
    os.environ.get("CB_DRAW_SCRIPTS", ""),
    os.path.expanduser("~/.gemini/config/plugins/cb-skills/skills/cb-draw/scripts"),
    os.path.expanduser("~/.gemini/config/plugins/cb-skills/skills/batten-draw/scripts"),
]
for _p in _CANDIDATE_SKILL_DIRS:
  if _p and os.path.isdir(_p):
    sys.path.insert(0, _p)
    break

from batten_svg import BattenDiagram  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def gen_core_soc_architecture() -> str:
  """Diagram 1: Pluggable RV64GC Core Interface & QEMU-virt SoC."""
  d = BattenDiagram(
      width=704,
      height=336,
      font_mode="times",
      arrow_style="dart",
      title="Pluggable PyMTL3 RV64GC Core and Linux SoC Architecture",
      desc=(
          "Hardware block diagram of the pluggable RV64GC core socket "
          "(FsmProc, InOrderProc, OooProc), Batten-style val/rdy stream "
          "interfaces, and QEMU virt-compatible SoC memory bus."
      ),
  )

  # ------------------------------------------------------------------
  # Left External Ports: Classic ECE 4750 Manager Val/Rdy Streams
  # ------------------------------------------------------------------
  core_x = 86.0
  core_w = 294.0
  core_box = d.container(
      core_x, 8, core_w, 318,
      title="Pluggable RV64GC Core (pymtl3_core/cores)",
      style="neutral",
      dashed=False,
      fill="white",
      stroke="black",
      sw=1.25,
      fs=11.0,
  )

  d.val_rdy(
      (10, 58), (core_x, 58), pitch=4.0,
      label="mngr2proc", lasso=False, label_xy=(46, 42), label_anchor="middle",
      sw=0.90, fs=10.2,
  )
  d.val_rdy(
      (core_x, 122), (10, 122), pitch=4.0,
      label="proc2mngr", lasso=False, label_xy=(46, 106), label_anchor="middle",
      sw=0.90, fs=10.2,
  )
  d.wire(
      [(core_x, 182), (12, 182)], sw=0.90, arrow_size="xs",
      label="commit_*", label_pos=(48, 172), label_fs=10.0,
  )
  d.wire(
      [(core_x, 212), (12, 212)], color="ctrl_blue", sw=0.90, arrow_size="xs",
      label="stats_en", label_pos=(48, 202), label_fs=10.0, label_color="ctrl_blue",
  )
  d.wire(
      [(12, 248), (core_x, 248)], sw=0.90, arrow_size="xs",
      label="reset_pc", label_pos=(48, 238), label_fs=10.0,
  )
  d.wire(
      [(12, 278), (core_x, 278)], sw=0.90, arrow_size="xs",
      label="core_id", label_pos=(48, 268), label_fs=10.0,
  )

  # ------------------------------------------------------------------
  # Inside Pluggable RV64GC Core — Exact 3-Column Alignment
  # ------------------------------------------------------------------
  C1_X, C2_X, C3_X, COL_W = 104.0, 194.0, 284.0, 78.0

  # Row 1: Front-End, Architectural Register Files, Privileged CSRs
  R1_Y, R1_H = 34.0, 44.0
  fe  = d.sram(C1_X, R1_Y, COL_W, R1_H, "Fetch / L1 I$\nRVC · BPU", clk=True, style="green", sw=1.05, fs=10.2, bold=False)
  rf  = d.array_box(C2_X, R1_Y, COL_W, R1_H, "Int/FP RF\n32×64b", ticks=3, tick_len=3.5, style="green", sw=1.05, fs=10.2)
  csr = d.box(C3_X, R1_Y, COL_W, R1_H, "Priv CSRs\nM/S/U · Traps", style="blue", sw=1.05, fs=10.2)

  # Row 2: Pluggable Core Microarchitecture Socket
  sock = d.container(
      96, 92, 274, 52,
      title="Pluggable Core Socket (--core)",
      style="frame_blue", dashed=True, fill="white", stroke="blue_d",
      sw=1.00, fs=10.2, bold=False,
  )
  d.box(C1_X, 112, COL_W, 24, "FsmProc", style="blue", sw=1.05, fs=10.2)
  d.box(C2_X, 112, COL_W, 24, "InOrderProc", style="blue", sw=1.05, fs=10.2)
  d.box(C3_X, 112, COL_W, 24, "OooProc (W)", style="blue", sw=1.05, fs=10.2)

  # Row 3: Shared Execution Subunits
  R3_Y, R3_H = 166.0, 40.0
  alu = d.vertical_alu(C1_X + 6, R3_Y, w=COL_W - 12, h=R3_H, label="ALU", facing="down", style="paper", sw=0.90, fs=10.4)
  fpu = d.box(C2_X, R3_Y, COL_W, R3_H, "Fpu (FD)\nIEEE-754", style="yellow_warm", sw=1.05, fs=10.2)
  amo = d.box(C3_X, R3_Y, COL_W, R3_H, "AmoAlu\nLR/SC · AMO", style="yellow_warm", sw=1.05, fs=10.2)

  # Row 4: Hardware Sv39 MMU & Load/Store Subsystem
  d.container(
      96, 226, 274, 88,
      title="Sv39 MMU & Load/Store",
      style="neutral", dashed=True, fill="white", stroke="gray_stroke",
      sw=0.90, fs=10.2, bold=False,
  )
  R4_Y, R4_H = 248.0, 42.0
  tlb = d.sram(C1_X, R4_Y, COL_W, R4_H, "Sv39Tlb\n4K/2M/1G", clk=True, style="green", sw=1.05, fs=10.2, bold=False)
  ptw = d.box(C2_X, R4_Y, COL_W, R4_H, "Sv39Ptw\n3-Lvl Walk", style="yellow_warm", sw=1.05, fs=10.2)
  lsu = d.box(C3_X, R4_Y, COL_W, R4_H, "LSU / SQ\nByte-Split", style="orange", sw=1.05, fs=10.2)
  d.text(233, 303, "SFENCE.VMA · ASID · SUM · MXR · A/D", fs=9.4, color="#222222")

  # Internal Core Connections
  d.wire([fe.bottom(), (fe.cx, sock.y)], sw=0.90, arrow_size="xs")
  d.wire([rf.bottom(), (rf.cx, sock.y)], arrow_start=True, arrow_end=True, sw=0.90, arrow_size="xs")
  d.wire([csr.bottom(), (csr.cx, sock.y)], color="ctrl_blue", arrow_start=True, arrow_end=True, sw=0.90, arrow_size="xs")

  # Shared horizontal dispatch/result bus beneath Socket
  disp_y = 154.0
  d.wire([(alu.port("in_left")[0], disp_y), (amo.cx, disp_y)], arrow_end=False, sw=1.25)
  d.wire([(188, sock.bottom_y), (188, disp_y)], arrow_start=False, arrow_end=True, sw=0.95, arrow_size="xs")
  d.wire([(278, disp_y), (278, sock.bottom_y)], arrow_start=False, arrow_end=True, sw=0.95, arrow_size="xs")
  d.dot(278, disp_y, r=1.7)
  d.wire([(alu.port("in_left")[0], disp_y), alu.port("in_left")], sw=0.90, arrow_size="xs")
  d.wire([(alu.port("in_right")[0], disp_y), alu.port("in_right")], sw=0.90, arrow_size="xs")
  d.wire([(fpu.cx, disp_y), fpu.top()], arrow_start=True, arrow_end=True, sw=0.90, arrow_size="xs")
  d.wire([(amo.cx, disp_y), amo.top()], arrow_start=True, arrow_end=True, sw=0.90, arrow_size="xs")

  # Execution -> Sv39 MMU / LSU bus
  bus_y = 216.0
  d.wire([alu.port("out"), tlb.top()], sw=0.90, arrow_size="xs")
  d.wire([amo.bottom(), lsu.top()], sw=0.90, arrow_size="xs")
  d.wire([(tlb.cx, bus_y), (lsu.cx, bus_y)], arrow_end=False, sw=0.90)
  d.dot(tlb.cx, bus_y, r=1.8)
  d.dot(lsu.cx, bus_y, r=1.8)
  d.wire([tlb.right(), ptw.left()], arrow_start=True, arrow_end=True, sw=0.85, arrow_size="xs")
  d.wire([ptw.right(), lsu.left()], arrow_start=True, arrow_end=True, sw=0.85, arrow_size="xs")

  # ------------------------------------------------------------------
  # Right Container: QEMU virt-Compatible SoC with Explicit Memory Bus
  # ------------------------------------------------------------------
  soc_x = 468.0
  soc_w = 230.0
  d.container(
      soc_x, 8, soc_w, 318,
      title="QEMU virt-Compatible SoC",
      style="neutral",
      dashed=False,
      fill="white",
      stroke="black",
      sw=1.25,
      fs=11.0,
  )

  px, pw = 536.0, 132.0
  bootrom = d.box(px, 34, pw, 34, "BootROM + DTB\n0x0000_1000", style="yellow_warm", sw=1.05, fs=10.0)
  syscon  = d.box(px, 76, pw, 32, "Syscon (SRST)\n0x0010_0000", style="yellow_warm", sw=1.05, fs=10.0)
  clint   = d.box(px, 120, pw, 34, "CLINT (mtime)\n0x0200_0000", style="blue", sw=1.05, fs=10.0)
  plic    = d.box(px, 162, pw, 34, "SiFive PLIC\n0x0C00_0000", style="blue", sw=1.05, fs=10.0)
  uart    = d.box(px, 210, pw, 34, "NS16550A UART\n0x1000_0000", style="orange", sw=1.05, fs=10.0)
  dram    = d.sram(px, 252, pw, 54, "Main DRAM (128 MiB)\nOpenSBI + Linux", clk=False, style="green", sw=1.05, fs=10.0, bold=False)

  arb = d.box(476, 134, 24, 52, "Bus\nDec", style="orange", sw=1.05, fs=9.6)

  spine_x = 516.0
  d.wire([(spine_x, bootrom.cy), (spine_x, dram.cy)], arrow_end=False, sw=1.60)
  d.wire([arb.right(), (spine_x, arb.cy)], arrow_start=True, arrow_end=True, sw=0.95, arrow_size="xs")
  for periph in (bootrom, syscon, clint, plic, uart, dram):
    d.wire([(spine_x, periph.cy), periph.left()], arrow_start=True, arrow_end=True, sw=0.90, arrow_size="xs")

  # UART -> PLIC IRQ #10 feedback wire
  d.wire(
      [(uart.right_x, uart.cy), (679, uart.cy), (679, plic.cy), plic.right()],
      color="ctrl_blue", sw=0.95, arrow_size="xs",
  )
  d.text(689, (uart.cy + plic.cy) / 2.0, "IRQ10", fs=9.2, color="ctrl_blue", rotate=-90)

  # ------------------------------------------------------------------
  # Interconnect Corridor (Core Contract <-> SoC Bus)
  # ------------------------------------------------------------------
  imem_req_y, imem_resp_y = 52.0, 62.0
  d.wire([(core_box.right_x, imem_req_y), (arb.cx + 4, imem_req_y), (arb.cx + 4, arb.y)], sw=0.95, arrow_size="xs")
  d.wire([(arb.cx - 4, arb.y), (arb.cx - 4, imem_resp_y), (core_box.right_x, imem_resp_y)], sw=0.95, arrow_size="xs")
  d.text(424, 41, "imem (val/rdy)", fs=10.2, color="black")
  d.text(424, 74, "64b req / resp", fs=9.4, color="#222222")

  dmem_req_y, dmem_resp_y = 262.0, 272.0
  d.wire([(core_box.right_x, dmem_req_y), (arb.cx - 4, dmem_req_y), (arb.cx - 4, arb.bottom_y)], sw=0.95, arrow_size="xs")
  d.wire([(arb.cx + 4, arb.bottom_y), (arb.cx + 4, dmem_resp_y), (core_box.right_x, dmem_resp_y)], sw=0.95, arrow_size="xs")
  d.text(424, 251, "dmem (val/rdy)", fs=10.2, color="black")
  d.text(424, 284, "64b req / resp", fs=9.4, color="#222222")

  d.wire(
      [(clint.cx, clint.y), (clint.cx, 114), (core_box.right_x, 114)],
      color="ctrl_blue", sw=0.95, arrow_size="xs",
      label="mtime, mtip/msip", label_pos=(424, 104), label_fs=9.6, label_color="ctrl_blue",
  )
  d.wire(
      [(plic.cx, plic.bottom_y), (plic.cx, 203), (core_box.right_x, 203)],
      color="ctrl_blue", sw=0.95, arrow_size="xs",
      label="meip, seip", label_pos=(424, 193), label_fs=9.6, label_color="ctrl_blue",
  )
  d.text(424, 312, "20-Port Core\nContract", fs=9.6, italic=True, color="#222222")

  out_svg = os.path.join(OUT_DIR, "core_soc_architecture.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


def gen_cores_microarch() -> str:
  """Diagram 2: Three-panel hardware datapath & control schematics of all 3 cores."""
  d = BattenDiagram(
      width=704,
      height=706,
      font_mode="times",
      arrow_style="dart",
      title="Three Pluggable PyMTL3 RV64GC Core Microarchitectures",
      desc=(
          "Hardware datapath and control schematics for FsmProc (multi-cycle FSM), "
          "InOrderProc (5-stage pipeline), and OooProc (configurable W-wide superscalar OOO)."
      ),
  )

  # ==================================================================
  # Panel (a): FsmProc — 16-State Multi-Cycle FSM
  # ==================================================================
  a_ctrl = d.box(
      130, 8, 444, 22,
      "FsmProcCtrl  (16-State FSM · Trap Arb · val/rdy)",
      style="blue", sw=1.10, fs=10.6, bold=False,
  )

  A_TOP, A_ROW1_H = 50.0, 38.0
  A_ROW2_Y, A_ROW2_H = 98.0, 26.0

  a_pcmux = d.mux(16, 52, w=12, h=34, inputs=2, facing="right", sw=0.95)
  a_pc    = d.register(42, A_TOP, w=16, h=A_ROW1_H, label="PC", label_pos="bottom", sw=1.05, fs=10.0)
  a_imem  = d.box(74, A_TOP, 44, A_ROW1_H, "imem", style="green", sw=1.05, fs=10.4)
  a_ibuf  = d.register(134, A_TOP, w=16, h=A_ROW1_H, label="ibuf", label_pos="top", sw=1.05, fs=10.0)

  a_dec   = d.box(166, A_TOP, 54, A_ROW1_H, "RVC /\nDecode", style="paper", sw=0.95, fs=10.2)
  a_csr   = d.box(166, A_ROW2_Y, 54, A_ROW2_H, "CSRs", style="blue", sw=1.05, fs=10.2)
  a_rf    = d.array_box(236, A_TOP, 68, 44, "Int/FP RF\n32×64b", ticks=3, tick_len=3.5, style="green", sw=1.05, fs=10.2)

  a_alu   = d.alu(358, A_TOP, w=40, h=48, label="ALU\nM/D", style="paper", sw=1.00, fs=10.0)
  opmux_h = 28.0
  a_opmux = d.mux(330, a_alu.port("in_bot")[1] - opmux_h / 2.0, w=12, h=opmux_h, inputs=2, facing="right", sw=0.95)
  a_fpu   = d.box(358, A_ROW2_Y, 64, A_ROW2_H, "FPU / AMO", style="yellow_warm", sw=1.05, fs=10.0)

  a_tlb   = d.sram(446, A_TOP, 64, A_ROW1_H, "Sv39\nTLB", clk=True, style="green", sw=1.05, fs=10.2, bold=False)
  a_ptw   = d.box(446, A_ROW2_Y, 64, A_ROW2_H, "PTW", style="yellow_warm", sw=1.05, fs=10.2)

  a_lsu   = d.box(530, A_TOP, 56, A_ROW1_H, "LSU /\nAlign", style="yellow_warm", sw=1.05, fs=10.2)
  a_wbmux = d.mux(612, 88, w=13, h=44, inputs=3, facing="right", sw=0.95)

  d.wire([a_pcmux.port("out"), (a_pc.x, a_pcmux.port("out")[1])], sw=0.9, arrow_size="xs")
  d.wire([a_pc.right(), a_imem.left()], sw=0.9, arrow_size="xs")
  d.wire([a_imem.right(), a_ibuf.left()], sw=0.9, arrow_size="xs")
  d.wire([a_ibuf.right(), a_dec.left()], sw=0.9, arrow_size="xs")
  d.wire([a_dec.right(), (a_rf.x, a_dec.cy)], sw=0.9, arrow_size="xs")
  d.wire([a_dec.bottom(), a_csr.top()], sw=0.85, arrow_size="xs")

  rs1_y = a_alu.port("in_top")[1]
  d.wire([(a_rf.right_x, rs1_y), a_alu.port("in_top")], sw=0.9, arrow_size="xs")
  d.wire([(a_rf.right_x, a_opmux.port("in0")[1]), a_opmux.port("in0")], sw=0.9, arrow_size="xs")
  d.dot(349, rs1_y, r=1.7)
  d.wire([(349, rs1_y), (349, a_fpu.cy), a_fpu.left()], sw=0.85, arrow_size="xs")
  imm_in = a_opmux.port("in1")
  d.wire([(318, 108), (318, imm_in[1]), imm_in], sw=0.85, arrow_size="xs")
  d.text(318, 116, "imm", fs=9.4, color="black", anchor="middle")
  d.wire([a_opmux.port("out"), a_alu.port("in_bot")], sw=0.9, arrow_size="xs")

  d.wire([a_alu.port("out"), (434, a_alu.port("out")[1]), (434, a_tlb.cy), a_tlb.left()], sw=0.9, arrow_size="xs")
  d.wire([a_tlb.bottom(), a_ptw.top()], arrow_start=True, arrow_end=True, sw=0.85, arrow_size="xs")
  d.wire([a_tlb.right(), a_lsu.left()], sw=0.9, arrow_size="xs")
  d.wire([a_lsu.right(), (694, a_lsu.cy)], arrow_start=True, arrow_end=True, sw=0.95, arrow_size="xs",
         bit_width="64b", bit_width_pos=(638, a_lsu.cy), label="dmem", label_pos=(674, a_lsu.cy - 10.0), label_fs=10.0)

  d.wire([(a_lsu.cx, a_lsu.bottom_y), (a_lsu.cx, a_wbmux.port("in0")[1]), a_wbmux.port("in0")], sw=0.85, arrow_size="xs")
  d.dot(434, a_alu.port("out")[1], r=1.7)
  d.wire([(434, a_alu.port("out")[1]), (434, 130), (596, 130), (596, a_wbmux.port("in1")[1]), a_wbmux.port("in1")], sw=0.85, arrow_size="xs")
  d.wire([a_fpu.right(), (428, a_fpu.cy), (428, 136), (602, 136), (602, a_wbmux.port("in2")[1]), a_wbmux.port("in2")], sw=0.85, arrow_size="xs")

  wb_y_a = 154.0
  d.wire([a_wbmux.port("out"), (648, a_wbmux.port("out")[1]), (648, wb_y_a), (270, wb_y_a), a_rf.bottom()],
         sw=0.90, arrow_size="xs", label="wb_data", label_pos=(510, wb_y_a - 8.5), label_fs=9.6)
  d.dot(270, wb_y_a, r=1.7)
  d.wire([(270, wb_y_a), (193, wb_y_a), a_csr.bottom()], sw=0.85, arrow_size="xs")
  d.dot(193, wb_y_a, r=1.7)
  d.wire([(193, wb_y_a), (6, wb_y_a), (6, a_pcmux.port("in1")[1]), a_pcmux.port("in1")], sw=0.85, arrow_size="xs")

  d.dot(65, a_pc.cy, r=1.6)
  d.wire([(65, a_pc.cy), (65, 40), (6, 40), (6, a_pcmux.port("in0")[1]), a_pcmux.port("in0")],
         sw=0.85, arrow_size="xs", label="+2/4", label_pos=(49, 32.5), label_fs=9.4)

  d.ctrl_wire([(a_ctrl.x, a_ctrl.cy), (a_pcmux.cx, a_ctrl.cy), a_pcmux.port("sel_top")], sw=0.85,
              label="fsm_ctrl", label_pos=(82, a_ctrl.cy - 8.5), label_fs=9.5)
  d.ctrl_wire([(a_dec.cx, a_ctrl.bottom_y), a_dec.top()], sw=0.85)
  d.ctrl_wire([(a_rf.cx, a_ctrl.bottom_y), a_rf.top()], sw=0.85)
  d.ctrl_wire([(a_alu.cx, a_ctrl.bottom_y), (a_alu.cx, a_alu.port("ctrl_top")[1])], sw=0.85)
  d.ctrl_wire([(a_tlb.cx, a_ctrl.bottom_y), a_tlb.top()], sw=0.85)
  d.ctrl_wire([(a_lsu.cx, a_ctrl.bottom_y), a_lsu.top()], sw=0.85)

  d.subpanel_caption(352, 162, "(a) FsmProc — 16-State Multi-Cycle FSM (FsmProcCtrl / FsmProcDpath; 0.32 IPC)", fs=11.0)
  d.add_raw('<line x1="8" y1="183" x2="696" y2="183" stroke="#cccccc" stroke-width="0.75" stroke-dasharray="4,3"/>', layer="bg", bbox=(8, 183, 696, 183))

  # ==================================================================
  # Panel (b): InOrderProc — 5-Stage Pipelined Scalar
  # ==================================================================
  b_ctrl = d.box(
      172, 190, 360, 22,
      "InOrderProcCtrl  (Scoreboard · Bypass · Trap · val/rdy)",
      style="blue", sw=1.10, fs=10.4, bold=False,
  )

  rx_ifid, rx_idex, rx_exmem, rx_memwb = 152.0, 296.0, 472.0, 604.0
  reg_w, reg_y, reg_h = 13.0, 268.0, 118.0

  for sx, slbl in [(64, "IF"), (230, "ID"), (392, "EX"), (544, "MEM"), (658, "WB")]:
    d.text(sx, 220, slbl, fs=10.8, bold=True, color="black")
  for rx in (rx_ifid, rx_idex, rx_exmem, rx_memwb):
    d.stage_divider(rx + reg_w / 2.0, 214, 252, dashed=True, sw=0.8)

  r_ifid  = d.register(rx_ifid,  reg_y, w=reg_w, h=reg_h, label="IF/ID",  label_pos="top", sw=1.05, fs=9.6)
  r_idex  = d.register(rx_idex,  reg_y, w=reg_w, h=reg_h, label="ID/EX",  label_pos="top", sw=1.05, fs=9.6)
  r_exmem = d.register(rx_exmem, reg_y, w=reg_w, h=reg_h, label="EX/MEM", label_pos="top", sw=1.05, fs=9.6)
  r_memwb = d.register(rx_memwb, reg_y, w=reg_w, h=reg_h, label="MEM/WB", label_pos="top", sw=1.05, fs=9.6)

  B_TOP = 272.0
  b_pcmux = d.mux(20, 280, w=12, h=44, inputs=3, facing="right", sw=0.95)
  b_pc    = d.register(42, 280, w=14, h=44, label="PC", label_pos="top", sw=1.05, fs=9.8)
  b_ic    = d.sram(70, B_TOP, 68, 34, "L1 I$ 512B", clk=True, style="green", sw=1.05, fs=10.0, bold=False)
  b_itlb  = d.box(70, 316, 68, 22, "iTLB", style="green", sw=1.00, fs=10.0)
  b_bpu   = d.box(70, 346, 68, 34, "BPU\nBTB/GSh", style="blue", sw=1.05, fs=9.8)

  b_dec   = d.box(176, B_TOP, 48, 34, "RVC /\nDec", style="paper", sw=0.95, fs=10.0)
  b_imm   = d.box(176, 316, 48, 22, "ImmGen", style="paper", sw=0.95, fs=9.8)
  b_csr   = d.box(176, 346, 48, 34, "Priv\nCSRs", style="blue", sw=1.05, fs=10.0)
  b_rf    = d.array_box(234, B_TOP, 52, 66, "Int/FP\nRF", ticks=4, tick_len=3.2, style="green", sw=1.05, fs=10.2)

  b_alu   = d.alu(362, B_TOP, w=34, h=58, label="ALU", style="paper", sw=1.00, fs=10.2)
  byp_h   = 30.0
  b_byp_a = d.mux(334, b_alu.port("in_top")[1] - byp_h / 2.0, w=12, h=byp_h, inputs=3, facing="right", sw=0.95)
  b_byp_b = d.mux(334, b_alu.port("in_bot")[1] - byp_h / 2.0, w=12, h=byp_h, inputs=3, facing="right", sw=0.95)
  b_brcmp = d.box(410, B_TOP, 50, 28, "BrCmp", style="paper", sw=0.95, fs=10.0)
  b_mulfp = d.box(410, 326, 50, 36, "Mul /\nFPU", style="yellow_warm", sw=1.05, fs=10.0)

  b_dtlb  = d.sram(496, B_TOP, 44, 34, "dTLB", clk=True, style="green", sw=1.05, fs=10.0, bold=False)
  b_ptw   = d.box(496, 316, 44, 28, "PTW", style="yellow_warm", sw=1.05, fs=10.0)
  b_lsu   = d.box(548, B_TOP, 46, 48, "LSU /\nAMO", style="yellow_warm", sw=1.05, fs=10.0)

  b_align = d.box(626, B_TOP, 40, 34, "Load\nAlign", style="paper", sw=0.95, fs=9.8)
  b_wbmux = d.mux(676, 300, w=13, h=44, inputs=2, facing="right", sw=0.95)

  d.wire([b_pcmux.port("out"), b_pc.left()], sw=0.9, arrow_size="xs")
  d.wire([b_pc.right(), (62, b_pc.cy), (62, b_ic.cy), b_ic.left()], sw=0.9, arrow_size="xs")
  d.dot(62, b_pc.cy, r=1.6)
  d.wire([(62, b_pc.cy), (62, b_itlb.cy), b_itlb.left()], sw=0.85, arrow_size="xs")
  d.dot(62, b_itlb.cy, r=1.6)
  d.wire([(62, b_itlb.cy), (62, b_bpu.cy), b_bpu.left()], sw=0.85, arrow_size="xs")
  d.wire([b_itlb.top(), b_ic.bottom()], sw=0.85, arrow_size="xs")
  d.wire([b_ic.right(), (r_ifid.x, b_ic.cy)], sw=0.9, arrow_size="xs")
  d.wire([b_bpu.right(), (r_ifid.x, b_bpu.cy)], sw=0.85, arrow_size="xs")

  d.wire([(62, b_ic.cy), (62, 260), (12, 260), (12, b_pcmux.port("in0")[1]), b_pcmux.port("in0")],
         sw=0.85, arrow_size="xs", label="+2/4", label_pos=(38, 252.5), label_fs=9.2)
  d.wire([(b_bpu.cx, b_bpu.bottom_y), (b_bpu.cx, 394), (5, 394), (5, b_pcmux.port("in2")[1]), b_pcmux.port("in2")],
         sw=0.85, arrow_size="xs", label="pred", label_pos=(40, 385.5), label_fs=9.4)

  d.wire([(r_ifid.right_x, b_dec.cy), b_dec.left()], sw=0.9, arrow_size="xs")
  d.wire([(r_ifid.right_x, b_imm.cy), b_imm.left()], sw=0.85, arrow_size="xs")
  d.wire([(r_ifid.right_x, b_csr.cy), b_csr.left()], sw=0.85, arrow_size="xs")
  d.wire([b_dec.right(), (b_rf.x, b_dec.cy)], sw=0.9, arrow_size="xs")
  d.wire([(b_rf.right_x, b_byp_a.port("in0")[1]), (r_idex.x, b_byp_a.port("in0")[1])], sw=0.9, arrow_size="xs")
  d.wire([(b_rf.right_x, b_byp_b.port("in0")[1]), (r_idex.x, b_byp_b.port("in0")[1])], sw=0.9, arrow_size="xs")
  d.wire([b_csr.right(), (r_idex.x, b_csr.cy)], sw=0.85, arrow_size="xs")
  d.wire([b_imm.right(), (228, b_imm.cy), (228, 346), (r_idex.x, 346)], sw=0.85, arrow_size="xs")

  d.wire([(r_idex.right_x, b_byp_a.port("in0")[1]), b_byp_a.port("in0")], sw=0.9, arrow_size="xs")
  d.wire([(r_idex.right_x, b_byp_b.port("in0")[1]), b_byp_b.port("in0")], sw=0.9, arrow_size="xs")
  d.wire([b_byp_a.port("out"), b_alu.port("in_top")], sw=0.9, arrow_size="xs")
  d.wire([b_byp_b.port("out"), b_alu.port("in_bot")], sw=0.9, arrow_size="xs")
  d.dot(353, b_alu.port("in_bot")[1], r=1.6)
  d.wire([(353, b_alu.port("in_bot")[1]), (353, b_mulfp.cy), b_mulfp.left()], sw=0.85, arrow_size="xs")
  d.wire([b_alu.port("out"), (402, b_alu.port("out")[1]), (402, b_brcmp.cy), b_brcmp.left()], sw=0.85, arrow_size="xs")
  d.dot(402, b_alu.port("out")[1], r=1.6)
  d.wire([(402, b_alu.port("out")[1]), (r_exmem.x, b_alu.port("out")[1])], sw=0.9, arrow_size="xs")
  d.wire([b_mulfp.right(), (r_exmem.x, b_mulfp.cy)], sw=0.85, arrow_size="xs")

  redir_y = 242.0
  d.wire(
      [(b_brcmp.cx, b_brcmp.y), (b_brcmp.cx, redir_y), (5, redir_y), (5, b_pcmux.port("in1")[1]), b_pcmux.port("in1")],
      color="red_c", sw=1.0, arrow_size="xs",
      label="mispred redir", label_pos=(110, redir_y - 8.5), label_fs=9.4, label_color="red_c",
  )

  d.wire([(r_exmem.right_x, b_dtlb.cy), b_dtlb.left()], sw=0.9, arrow_size="xs")
  d.wire([b_dtlb.bottom(), b_ptw.top()], arrow_start=True, arrow_end=True, sw=0.85, arrow_size="xs")
  d.wire([b_dtlb.right(), (b_lsu.x, b_dtlb.cy)], sw=0.9, arrow_size="xs")
  d.wire([(b_lsu.right_x, b_align.cy), (r_memwb.x, b_align.cy)], sw=0.9, arrow_size="xs")
  d.wire([(b_lsu.cx, b_lsu.bottom_y), (b_lsu.cx, 342)], arrow_start=True, arrow_end=True, sw=0.85, arrow_size="xs",
         label="dmem", label_pos=(b_lsu.cx, 351), label_fs=9.4)
  d.wire([(r_exmem.right_x, 366), (r_memwb.x, 366)], sw=0.9, arrow_size="xs")

  d.wire([(r_memwb.right_x, b_align.cy), b_align.left()], sw=0.9, arrow_size="xs")
  d.wire([b_align.right(), (670, b_align.cy), (670, b_wbmux.port("in0")[1]), b_wbmux.port("in0")], sw=0.9, arrow_size="xs")
  d.wire([(r_memwb.right_x, 366), (670, 366), (670, b_wbmux.port("in1")[1]), b_wbmux.port("in1")], sw=0.9, arrow_size="xs")

  ex_byp_y, wb_byp_y = 396.0, 412.0
  d.dot(490, 366, r=1.7)
  d.wire([(490, 366), (490, ex_byp_y), (324, ex_byp_y), (324, b_byp_a.port("in1")[1]), b_byp_a.port("in1")],
         sw=0.85, arrow_size="xs", label="EX/MEM bypass", label_pos=(408, ex_byp_y - 8.5), label_fs=9.4)
  d.dot(324, b_byp_b.port("in1")[1], r=1.6)
  d.wire([(324, b_byp_b.port("in1")[1]), b_byp_b.port("in1")], sw=0.85, arrow_size="xs")

  d.wire([b_wbmux.port("out"), (696, b_wbmux.port("out")[1]), (696, wb_byp_y), (260, wb_byp_y), b_rf.bottom()],
         sw=0.90, arrow_size="xs", label="WB writeback & bypass", label_pos=(546, wb_byp_y - 8.5), label_fs=9.4)
  d.dot(316, wb_byp_y, r=1.6)
  d.wire([(316, wb_byp_y), (316, b_byp_a.port("in2")[1]), b_byp_a.port("in2")], sw=0.85, arrow_size="xs")
  d.dot(316, b_byp_b.port("in2")[1], r=1.6)
  d.wire([(316, b_byp_b.port("in2")[1]), b_byp_b.port("in2")], sw=0.85, arrow_size="xs")

  d.ctrl_wire([(b_rf.cx, b_ctrl.bottom_y), b_rf.top()], sw=0.85)
  d.ctrl_wire([(b_byp_a.cx, b_ctrl.bottom_y), b_byp_a.port("sel_top")], sw=0.85)
  d.ctrl_wire([(b_dtlb.cx, b_ctrl.bottom_y), b_dtlb.top()], sw=0.85)

  d.subpanel_caption(352, 421, "(b) InOrderProc — 5-Stage Pipelined Scalar (IF / ID / EX / MEM / WB; 0.78 IPC)", fs=11.0)
  d.add_raw('<line x1="8" y1="442" x2="696" y2="442" stroke="#cccccc" stroke-width="0.75" stroke-dasharray="4,3"/>', layer="bg", bbox=(8, 442, 696, 442))

  # ==================================================================
  # Panel (c): OooProc — Configurable W-Wide Superscalar OOO
  # ==================================================================
  for cx_h, hlbl in [
      (72,  "FetchFrontend"),
      (206, "DecodeRename"),
      (342, "Dispatch Structures"),
      (498, "ExecCluster & LSU"),
      (652, "CommitUnit"),
  ]:
    d.text(cx_h, 452, hlbl, fs=10.6, bold=True, color="black")

  sq_y, C_TOP = 474.0, 486.0

  c_pc   = d.register(14, 504, w=14, h=42, label="PC", label_pos="bottom", sw=1.05, fs=9.8)
  c_ic   = d.sram(40, C_TOP, 62, 34, "L1 I$ 1KB\n32B/cyc", clk=True, style="green", sw=1.05, fs=9.6, bold=False)
  c_itlb = d.box(40, 530, 62, 22, "iTLB", style="green", sw=1.00, fs=9.8)
  c_bpu  = d.box(40, 560, 62, 26, "BPU (W)", style="blue", sw=1.05, fs=9.8)

  c_fq   = d.array_box(114, C_TOP, 18, 72, "", ticks=4, tick_len=3.0, style="reg", sw=1.00)
  fq_cx, fq_by = c_fq.cx, c_fq.bottom_y
  d.add_raw(
      f'<path d="M {fq_cx - 4.5:.1f},{fq_by:.1f} L {fq_cx:.1f},{fq_by - 5.5:.1f} L {fq_cx + 4.5:.1f},{fq_by:.1f}" '
      f'fill="none" stroke="#2b5400" stroke-width="1.0"/>',
      layer="blocks", bbox=(fq_cx - 5, fq_by - 6, fq_cx + 5, fq_by),
  )
  d.text(fq_cx, fq_by + 9.0, "FQ", fs=9.6, color="black", anchor="middle")

  c_dec  = d.stacked_box(146, 498, 48, 46, "W× RVC\nDecode", copies=2, offset=3.0, style="paper", sw=0.95, fs=9.8)
  c_rat  = d.array_box(210, C_TOP, 52, 42, "RAT\nInt/FP", ticks=3, tick_len=3.0, style="blue", sw=1.05, fs=9.8)
  c_rf   = d.array_box(210, 542, 52, 48, "Int/FP\nRF", ticks=4, tick_len=3.0, style="green", sw=1.05, fs=10.0)

  c_rob  = d.array_box(294, C_TOP, 96, 32, "ROB (32-Entry)", ticks=3, tick_len=3.5, style="blue", sw=1.05, fs=10.0)
  c_iq   = d.array_box(294, 526, 96, 44, "Issue Queue\n(16-Entry Age)", ticks=4, tick_len=3.5, style="yellow_warm", sw=1.05, fs=9.8)
  c_sq   = d.array_box(294, 588, 96, 38, "StoreQ (8-Entry)", ticks=3, tick_len=3.5, style="green", sw=1.05, fs=10.0)

  alu_h = 38.0
  alu_y = c_iq.cy - alu_h * 0.78
  d.alu(444, alu_y - 3.5, w=36, h=alu_h, label="", style="paper", sw=0.85)
  c_alu  = d.alu(438, alu_y, w=36, h=alu_h, label="W×\nALU", style="paper", sw=1.00, fs=9.4)
  c_br   = d.box(496, c_alu.port("out")[1] - 13.0, 54, 26, "Br / Arb", style="paper", sw=0.95, fs=9.8)
  c_fpu  = d.box(438, 563, 56, 20, "FPU (FD)", style="yellow_warm", sw=1.05, fs=9.6)
  stlf_h = 28.0
  c_stlf = d.mux(422, c_sq.cy - stlf_h * (2.0 / 3.0), w=11, h=stlf_h, inputs=2, facing="right", sw=0.90)
  c_lsu  = d.box(446, 588, 54, 38, "OOO\nLSU", style="yellow_warm", sw=1.05, fs=9.8)
  c_dtlb = d.sram(512, 588, 52, 38, "dTLB\nPTW", clk=True, style="green", sw=1.05, fs=9.6, bold=False)

  c_com  = d.box(606, C_TOP, 86, 46, "Commit\n(W-Wide)", style="blue", sw=1.10, fs=10.2)
  c_csr  = d.box(606, 544, 86, 34, "Priv CSRs\n& Traps", style="blue", sw=1.05, fs=10.0)

  d.wire([c_pc.right(), (34, c_pc.cy), (34, c_ic.cy), c_ic.left()], sw=0.9, arrow_size="xs")
  d.dot(34, c_pc.cy, r=1.6)
  d.wire([(34, c_pc.cy), (34, c_itlb.cy), c_itlb.left()], sw=0.85, arrow_size="xs")
  d.dot(34, c_itlb.cy, r=1.6)
  d.wire([(34, c_itlb.cy), (34, c_bpu.cy), c_bpu.left()], sw=0.85, arrow_size="xs")
  d.wire([c_itlb.top(), c_ic.bottom()], sw=0.85, arrow_size="xs")
  d.wire([c_ic.right(), (c_fq.x, c_ic.cy)], sw=0.9, arrow_size="xs")
  d.wire([c_bpu.right(), (108, c_bpu.cy), (108, c_fq.y + c_fq.h - 10), (c_fq.x, c_fq.y + c_fq.h - 10)], sw=0.85, arrow_size="xs")

  d.wire([c_fq.right(), (c_dec.x, c_fq.cy)], sw=0.95, arrow_size="xs")
  d.wire([c_dec.right(), (202, c_dec.cy), (202, c_rat.cy), c_rat.left()], sw=0.9, arrow_size="xs")
  d.dot(202, c_dec.cy, r=1.6)
  d.wire([(202, c_dec.cy), (202, c_rf.cy), c_rf.left()], sw=0.9, arrow_size="xs")

  disp_x = 278.0
  d.wire([c_rat.right(), (disp_x, c_rat.cy)], arrow_end=False, sw=0.95)
  d.wire([c_rf.right(), (disp_x, c_rf.cy)], arrow_end=False, sw=0.95)
  d.wire([(disp_x, c_rob.cy), (disp_x, c_sq.cy)], arrow_end=False, sw=0.95)
  d.dot(disp_x, c_rat.cy, r=1.7)
  d.dot(disp_x, c_rf.cy, r=1.7)
  d.dot(disp_x, c_iq.cy, r=1.7)
  d.wire([(disp_x, c_rob.cy), c_rob.left()], sw=0.9, arrow_size="xs")
  d.wire([(disp_x, c_iq.cy), c_iq.left()], sw=0.95, arrow_size="xs", bit_width="W", bit_width_pos=(286, c_iq.cy), label_fs=9.4)
  d.wire([(disp_x, c_sq.cy), c_sq.left()], sw=0.9, arrow_size="xs")

  rob_com_y = C_TOP + 4.0
  rob_cdb_y = C_TOP + 20.0
  d.wire([(c_rob.right_x, rob_com_y), (c_com.x, rob_com_y)], sw=0.95, arrow_size="xs")

  iss_x = 410.0
  d.wire([c_iq.right(), (iss_x, c_iq.cy)], arrow_end=False, sw=0.95)
  d.wire([(iss_x, c_alu.port("in_top")[1]), (iss_x, c_stlf.port("in0")[1])], arrow_end=False, sw=0.95)
  d.dot(iss_x, c_iq.cy, r=1.8)
  d.dot(iss_x, c_fpu.cy, r=1.7)
  d.wire([(iss_x, c_alu.port("in_top")[1]), c_alu.port("in_top")], sw=0.90, arrow_size="xs")
  d.wire([(iss_x, c_alu.port("in_bot")[1]), c_alu.port("in_bot")], sw=0.90, arrow_size="xs")
  d.wire([(iss_x, c_fpu.cy), c_fpu.left()], sw=0.9, arrow_size="xs")
  d.wire([(iss_x, c_stlf.port("in0")[1]), c_stlf.port("in0")], sw=0.9, arrow_size="xs")

  d.wire([c_sq.right(), c_stlf.port("in1")], sw=0.9, arrow_size="xs")
  d.text(427, 629, "STLF", fs=9.2, color="black", anchor="middle")
  d.wire([c_stlf.port("out"), (c_lsu.x, c_stlf.port("out")[1])], sw=0.9, arrow_size="xs")
  d.wire([c_lsu.right(), c_dtlb.left()], arrow_start=True, arrow_end=True, sw=0.85, arrow_size="xs")

  cdb_x = 580.0
  d.wire([c_alu.port("out"), (c_br.x, c_alu.port("out")[1])], sw=0.9, arrow_size="xs")
  d.wire([c_br.right(), (cdb_x, c_br.cy)], arrow_end=False, sw=0.95)
  d.wire([c_fpu.right(), (cdb_x, c_fpu.cy)], arrow_end=False, sw=0.95)
  d.wire([c_dtlb.right(), (cdb_x, c_dtlb.cy)], arrow_end=False, sw=0.95)
  d.wire([(cdb_x, rob_cdb_y), (cdb_x, c_dtlb.cy)], arrow_end=False, sw=1.10)
  d.wire([(cdb_x, rob_cdb_y), (c_rob.right_x, rob_cdb_y)], sw=0.95, arrow_size="xs")
  d.dot(cdb_x, c_br.cy, r=1.8)
  d.dot(cdb_x, c_fpu.cy, r=1.8)
  d.text(594, 560, "W+3 CDB", fs=9.4, color="black", rotate=-90)

  d.wire([c_com.bottom(), c_csr.top()], arrow_start=True, arrow_end=True, sw=0.85, arrow_size="xs")

  wake_y = 644.0
  d.dot(cdb_x, c_dtlb.cy, r=1.8, color="ctrl_blue")
  d.ctrl_wire(
      [(cdb_x, c_dtlb.cy), (cdb_x, wake_y), (399, wake_y), (399, 565.6), (c_iq.right_x, 565.6)],
      sw=0.90, label="CDB wakeup", label_pos=(500, wake_y - 8.5), label_fs=9.4,
  )

  ret_y = 661.0
  d.wire(
      [(c_com.right_x, c_com.cy), (702, c_com.cy), (702, ret_y), (236, ret_y), c_rf.bottom()],
      sw=0.90, arrow_size="xs", label="W-wide retire & SQ drain", label_pos=(500, ret_y - 8.5), label_fs=9.4,
  )
  d.dot(342, ret_y, r=1.6)
  d.wire([(342, ret_y), c_sq.bottom()], sw=0.85, arrow_size="xs")

  d.wire(
      [(c_br.cx, c_br.y), (c_br.cx, sq_y), (c_pc.cx, sq_y), c_pc.top()],
      color="red_c", sw=1.0, arrow_size="xs",
      label="eager squash & RAT restore", label_pos=(336, sq_y - 8.5), label_fs=9.4, label_color="red_c",
  )
  d.dot(c_fq.cx, sq_y, r=1.6, color="red_c")
  d.wire([(c_fq.cx, sq_y), c_fq.top()], color="red_c", sw=0.85, arrow_size="xs")
  d.dot(c_rat.cx, sq_y, r=1.6, color="red_c")
  d.wire([(c_rat.cx, sq_y), c_rat.top()], color="red_c", sw=0.85, arrow_size="xs")
  d.wire([(c_com.cx, c_com.y), (c_com.cx, sq_y), (c_br.cx, sq_y)], color="red_c", arrow_end=False, sw=0.90)
  d.dot(c_br.cx, sq_y, r=1.6, color="red_c")

  d.subpanel_caption(352, 671, "(c) OooProc — Configurable W-Wide Superscalar OOO (W = 5; 1.59 IPC, 4.01× Linux Boot)", fs=11.0)

  out_svg = os.path.join(OUT_DIR, "cores_microarch.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


def gen_sim_translation_flow() -> str:
  """Diagram 3: Multi-backend PyMTL3 native, sim_rust, sim_cpp, and SystemVerilog flow."""
  d = BattenDiagram(
      width=692,
      height=246,
      font_mode="times",
      arrow_style="dart",
      title="PyMTL3 Multi-Backend Simulation and Translation Flow",
      desc=(
          "Single-source PyMTL3 RV64GC RTL (FsmProc, InOrderProc, OooProc) "
          "compiled across native Python, Rust Cranelift JIT, standalone "
          "C++17, and SystemVerilog."
      ),
  )

  for cx, hdr in [
      (78,  "PyMTL3 RV64GC RTL"),
      (264, "PyMTL3 Passes"),
      (434, "Execution / Target"),
      (631, "Verification"),
  ]:
    d.text(cx, 12, hdr, fs=10.8, bold=True, color="black")

  LANE_YS = [26.0, 80.0, 134.0, 188.0]
  LANE_H  = 44.0

  # Col 1: Single-Source PyMTL3 RTL with bespoke core micro-glyphs
  src_box = d.container(
      10, LANE_YS[0], 136, LANE_YS[3] + LANE_H - LANE_YS[0],
      title="",
      style="neutral", dashed=False, fill="white", stroke="black",
      sw=1.20,
  )

  # FsmProc: FSM state circle + loop + ALU
  c1_y = 36.0
  d.box(18, c1_y, 120, 38, "", style="green", sw=1.05)
  d.add_raw(
      f'<circle cx="31" cy="{c1_y + 11:.1f}" r="5.5" fill="#ffffff" stroke="#2b5400" stroke-width="0.8"/>'
      f'<path d="M 36.5,{c1_y + 11:.1f} L 40,{c1_y + 11:.1f} L 40,{c1_y + 25:.1f} L 36.5,{c1_y + 25:.1f}" '
      f'fill="none" stroke="#2b5400" stroke-width="0.75"/>',
      layer="blocks", bbox=(25, c1_y + 5, 41, c1_y + 32),
  )
  d.micro_alu(24, c1_y + 21, w=14, h=11, facing="down", fill="white", stroke="green_d", sw=0.75)
  d.text(90, c1_y + 19, "FsmProc\n16-State FSM", fs=9.8, bold=False, color="black", layer="blocks")

  # InOrderProc: 5-stage pipeline strip with 4 green-B reg bars
  c2_y = 82.0
  d.box(18, c2_y, 120, 38, "", style="green", sw=1.05)
  px0, py0 = 23.0, c2_y + 11.0
  parts = [f'<rect x="{px0}" y="{py0}" width="21" height="16" fill="#ffffff" stroke="#2b5400" stroke-width="0.75"/>']
  for k in range(1, 5):
    rx_k = px0 + k * 4.2
    parts.append(
        f'<rect x="{rx_k - 0.9:.1f}" y="{py0 - 1.5:.1f}" width="1.8" height="19" '
        f'fill="#ccf59f" stroke="#2b5400" stroke-width="0.55"/>'
    )
  d.add_raw('<g data-kind="micro-pipe">' + "".join(parts) + '</g>', layer="blocks", bbox=(px0, py0 - 2, px0 + 22, py0 + 18))
  d.text(90, c2_y + 19, "InOrderProc\n5-Stage Pipe", fs=9.8, bold=False, color="black", layer="blocks")

  # OooProc: ROB/IQ array + dual parallel ALUs
  c3_y = 128.0
  d.box(18, c3_y, 120, 38, "", style="green", sw=1.05)
  d.add_raw(
      f'<rect x="24" y="{c3_y + 6:.1f}" width="18" height="11" fill="#ccf59f" stroke="#2b5400" stroke-width="0.75"/>'
      f'<line x1="24" y1="{c3_y + 9.7:.1f}" x2="42" y2="{c3_y + 9.7:.1f}" stroke="#2b5400" stroke-width="0.55"/>'
      f'<line x1="24" y1="{c3_y + 13.3:.1f}" x2="42" y2="{c3_y + 13.3:.1f}" stroke="#2b5400" stroke-width="0.55"/>',
      layer="blocks", bbox=(24, c3_y + 6, 42, c3_y + 17),
  )
  d.micro_alu(23, c3_y + 21, w=9, h=10, facing="down", fill="white", stroke="green_d", sw=0.70)
  d.micro_alu(34, c3_y + 21, w=9, h=10, facing="down", fill="white", stroke="green_d", sw=0.70)
  d.text(90, c3_y + 19, "OooProc\n5-Wide OOO", fs=9.8, bold=False, color="black", layer="blocks")

  d.box(18, 174, 120, 32, "15 Units · 7 Structs\nval/rdy Contract", style="paper", sw=0.95, fs=9.4)
  d.text(78, 219, "0 Fallback · 0 SCCs", fs=9.4, italic=True, color="#222222")

  # Col 2: Rounded Yellow-Warm Tool Passes
  p_py   = d.tool_box(196, LANE_YS[0], 136, LANE_H, "DefaultPassGroup\nPure Python", style="yellow_warm", sw=1.05, fs=10.0, rx=5.0)
  p_rust = d.tool_box(196, LANE_YS[1], 136, LANE_H, "RustSim / Compiled\nCranelift JIT", style="yellow_warm", sw=1.05, fs=10.0, rx=5.0)
  p_cpp  = d.tool_box(196, LANE_YS[2], 136, LANE_H, "CppSim / Export\nFlat Arena C++17", style="yellow_warm", sw=1.05, fs=10.0, rx=5.0)
  p_sv   = d.tool_box(196, LANE_YS[3], 136, LANE_H, "VerilogTranslation\n32 RTL Modules", style="yellow_warm", sw=1.05, fs=10.0, rx=5.0)

  # Col 3: Execution / Target (3 disciplined Batten hues)
  t_py   = d.box(366, LANE_YS[0], 136, LANE_H, "LinuxSoCCL\nUnit & ISA Suites", style="paper", sw=1.00, fs=10.0)
  t_rust = d.box(366, LANE_YS[1], 136, LANE_H, "JIT LinuxSoCCL\nMicroarch Suites", style="blue", sw=1.05, fs=10.0)
  t_cpp  = d.box(366, LANE_YS[2], 136, LANE_H, "Standalone C++17\nLinux 7.3 Boot", style="blue", sw=1.05, fs=10.0)
  t_sv   = d.box(366, LANE_YS[3], 136, LANE_H, "SystemVerilog\nSynthesizable RTL", style="green", sw=1.05, fs=10.0)

  # Col 4: Verification Convergence
  v_par = d.container(
      578, LANE_YS[0], 106, LANE_YS[2] + LANE_H - LANE_YS[0],
      title="",
      style="frame_blue", dashed=True, fill="white", stroke="blue_d",
      sw=1.05,
  )
  d.text(631, 38.5, "Bit-Exact Parity", fs=10.0, bold=False, color="black")
  d.box(586, 50, 90, 33, "Cycle-Exact\nPC · minstret", style="blue", sw=1.00, fs=9.6)
  d.box(586, 92, 90, 33, "Priv & MMU\nCSRs · Sv39", style="blue", sw=1.00, fs=9.6)
  d.box(586, 134, 90, 33, "Linux 7.3\nUART · SBI", style="blue", sw=1.00, fs=9.6)

  v_lint = d.box(
      578, LANE_YS[3], 106, LANE_H,
      "Verilator\nLint-Clean",
      style="green", dashed=True, sw=1.05, fs=10.0,
  )

  # Single-source 1-to-4 rectilinear broadcast trunk (Col 1 -> Col 2)
  passes = [p_py, p_rust, p_cpp, p_sv]
  mid_y_src = src_box.cy
  trunk_x = 171.0
  d.wire([(src_box.right_x, mid_y_src), (trunk_x, mid_y_src)], arrow_end=False, sw=1.10)
  d.add_raw(
      f'<line x1="{trunk_x}" y1="{p_py.cy}" x2="{trunk_x}" y2="{p_sv.cy}" '
      f'stroke="#000000" stroke-width="1.05" stroke-linecap="square"/>',
      layer="wires", bbox=(trunk_x - 1, p_py.cy, trunk_x + 1, p_sv.cy),
  )
  d.dot(trunk_x, mid_y_src, r=2.2)
  for pnode in passes:
    d.wire([(trunk_x, pnode.cy), pnode.left()], sw=0.95, arrow_size="xs")

  # Col 2 -> Col 3 -> Col 4 with parity-collector spine
  targets = [t_py, t_rust, t_cpp, t_sv]
  wire_tags = ["0.4–1.8 kc/s", "197–333 kc/s", "1.3–8.6 Mc/s", "32 modules"]
  merge_x = 564.0
  for pnode, tnode, tag in zip(passes, targets, wire_tags):
    d.wire([pnode.right(), tnode.left()], sw=0.95, arrow_size="xs")
    if tnode is t_sv:
      d.wire([tnode.right(), v_lint.left()], sw=0.95, arrow_size="xs",
             label=tag, label_pos=(539, tnode.cy - 8.5), label_fs=9.4)
    else:
      d.wire([tnode.right(), (merge_x, tnode.cy)], arrow_end=False, sw=0.95,
             label=tag, label_pos=(533, tnode.cy - 8.5), label_fs=9.4)

  d.add_raw(
      f'<line x1="{merge_x}" y1="{t_py.cy}" x2="{merge_x}" y2="{t_cpp.cy}" '
      f'stroke="#000000" stroke-width="1.05" stroke-linecap="square"/>',
      layer="wires", bbox=(merge_x - 1, t_py.cy, merge_x + 1, t_cpp.cy),
  )
  d.dot(merge_x, t_rust.cy, r=2.2)
  d.wire([(merge_x, t_rust.cy), (v_par.x, t_rust.cy)], sw=1.05, arrow_size="xs")

  out_svg = os.path.join(OUT_DIR, "sim_translation_flow.svg")
  d.save(out_svg, auto_fit=True, pad=8)
  return out_svg


def gen_benchmarks_comparison() -> str:
  """Diagram 4: Authentic cb-plot 2-panel benchmark & simulation throughput figure."""
  d = BattenDiagram(
      width=716,
      height=236,
      font_mode="times",
      title="RV64GC Core Performance and Multi-Backend Simulation Throughput",
      desc=(
          "(a) Simulated IPC across 6 bare-metal benchmarks and suite average "
          "for FsmProc, InOrderProc, and 5-wide OooProc; (b) effective simulation "
          "throughput (IPS, log scale) across all 6 PyMTL3 backends."
      ),
  )

  # Authentic cb-plot progressive green ramp (grayscale-safe luminance ladder)
  series_meta = [
      ("FsmProc",       "#ffffff", "#000000"),
      ("InOrderProc",   "#ccf59f", "#000000"),
      ("OooProc (W=5)", "#5ca212", "#000000"),
  ]

  # Centered frameless horizontal legend at top
  leg_y = 6
  leg_x = 210
  leg_offsets = [0, 98, 214]
  for idx, (name, fill, stroke) in enumerate(series_meta):
    bx = leg_x + leg_offsets[idx]
    d.add_raw(
        f'<rect x="{bx}" y="{leg_y}" width="11" height="10" fill="{fill}" stroke="{stroke}" stroke-width="0.85"/>',
        layer="blocks", bbox=(bx, leg_y, bx + 11, leg_y + 10),
    )
    d.text(bx + 16, leg_y + 5.0, name, fs=10.4, anchor="start")

  # ==================================================================
  # Panel (a): Simulated Core IPC (Linear 0 .. 4.6) — Open L-Axes
  # ==================================================================
  ax0, ay0, aw, ah = 46, 30, 308, 146
  ax1, ay1 = ax0 + aw, ay0 + ah

  y_max_a = 4.6
  for tick in [0, 1, 2, 3, 4]:
    ty = ay1 - (tick / y_max_a) * ah
    if tick > 0:
      d.add_raw(
          f'<line x1="{ax0}" y1="{ty:.1f}" x2="{ax1}" y2="{ty:.1f}" stroke="#cccccc" stroke-width="0.65" stroke-dasharray="2.5,2"/>',
          layer="bg", bbox=(ax0, ty, ax1, ty),
      )
    d.add_raw(
        f'<line x1="{ax0 - 3}" y1="{ty:.1f}" x2="{ax0}" y2="{ty:.1f}" stroke="#000000" stroke-width="0.85"/>',
        layer="wires", bbox=(ax0 - 3, ty, ax0, ty),
    )
    d.text(ax0 - 6, ty, f"{tick}", fs=10.0, anchor="end")

  d.add_raw(
      f'<path d="M {ax0},{ay0} L {ax0},{ay1} L {ax1},{ay1}" fill="none" stroke="#000000" stroke-width="1.0"/>',
      layer="wires", bbox=(ax0, ay0, ax1, ay1),
  )
  d.text(14, ay0 + ah / 2, "Simulated IPC (inst/cyc)", fs=10.6, anchor="middle", rotate=-90)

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
  bar_w_a = 10.6
  for i, (lbl, v0, v1, v2) in enumerate(perf_data):
    cx = ax0 + (i + 0.5) * grp_w_a
    if i == n_a - 1:
      sep_x = ax0 + i * grp_w_a
      d.add_raw(
          f'<line x1="{sep_x:.1f}" y1="{ay0}" x2="{sep_x:.1f}" y2="{ay1}" stroke="#8c8c8c" stroke-width="0.80" stroke-dasharray="3,2"/>',
          layer="wires", bbox=(sep_x, ay0, sep_x, ay1),
      )
    vals = [v0, v1, v2]
    for j, val in enumerate(vals):
      bx = cx - 1.5 * bar_w_a + j * bar_w_a
      bh = (val / y_max_a) * ah
      by = ay1 - bh
      _, fill, stroke = series_meta[j]
      d.add_raw(
          f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w_a:.1f}" height="{bh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="0.80"/>',
          layer="blocks", bbox=(bx, by, bx + bar_w_a, ay1),
      )
      if j == 2:
        d.text(bx + bar_w_a / 2, by - 6.5, f"{val:.2f}", fs=9.2, anchor="middle", bold=(i == n_a - 1))
    d.text(cx, ay1 + 11.5, lbl, fs=9.8, anchor="middle", bold=(i == n_a - 1))

  d.text(
      ax0 + 10, ay0 + 12,
      "Linux 7.3 Boot Cycles:\n1.87B → 740M (2.53×) → 466M (4.01×)",
      fs=9.2, anchor="start", valign="top", color="black", mask=True, mask_pad=(3.0, 2.0),
  )
  d.subpanel_caption(ax0 + aw / 2, ay1 + 24, "(a) Simulated Core IPC & Linux Boot Cycles", fs=10.8)

  # ==================================================================
  # Panel (b): Effective Simulation Throughput (Log10 IPS) — Open L-Axes
  # ==================================================================
  bx0, by0, bw, bh_tot = 414, 30, 294, 146
  bx1, by1 = bx0 + bw, by0 + bh_tot

  log_min, log_max = math.log10(300.0), math.log10(22_000_000.0)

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
        f'<line x1="{bx0}" y1="{ty:.1f}" x2="{bx1}" y2="{ty:.1f}" stroke="#cccccc" stroke-width="0.65" stroke-dasharray="2.5,2"/>',
        layer="bg", bbox=(bx0, ty, bx1, ty),
    )
    d.add_raw(
        f'<line x1="{bx0 - 3}" y1="{ty:.1f}" x2="{bx0}" y2="{ty:.1f}" stroke="#000000" stroke-width="0.85"/>',
        layer="wires", bbox=(bx0 - 3, ty, bx0, ty),
    )
    d.text(bx0 - 6, ty, tick_lbl, fs=9.8, anchor="end")

  d.add_raw(
      f'<path d="M {bx0},{by0} L {bx0},{by1} L {bx1},{by1}" fill="none" stroke="#000000" stroke-width="1.0"/>',
      layer="wires", bbox=(bx0, by0, bx1, by1),
  )
  d.text(376, by0 + bh_tot / 2, "Throughput (IPS, log)", fs=10.6, anchor="middle", rotate=-90)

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
  bar_w_b = 11.6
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
          f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{bar_w_b:.1f}" height="{rh:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="0.80"/>',
          layer="blocks", bbox=(rx, ry, rx + bar_w_b, by1),
      )
      if j == best_j:
        if val >= 1_000_000:
          val_txt = f"{val/1_000_000:.2f}M"
        elif val >= 10_000:
          val_txt = f"{val/1_000:.0f}k"
        else:
          val_txt = f"{val/1_000:.1f}k"
        d.text(rx + bar_w_b / 2, ry - 6.5, val_txt, fs=9.2, anchor="middle", bold=(i == n_b - 1))
    d.text(cx, by1 + 11.5, lbl, fs=9.8, anchor="middle")

  d.text(
      bx0 + 10, by0 + 12,
      "Wall-Clock Linux Boot (CppSA):\nInOrder 152s < Fsm 223s < Ooo 289s",
      fs=9.2, anchor="start", valign="top", color="black", mask=True, mask_pad=(3.0, 2.0),
  )
  d.subpanel_caption(bx0 + bw / 2, by1 + 24, "(b) Effective Simulation Speed Across 6 Backends", fs=10.8)

  out_svg = os.path.join(OUT_DIR, "benchmarks_comparison.svg")
  d.save(out_svg, auto_fit=True, pad=6)
  return out_svg


def export_png(svg_path: str, dpi: int = 192) -> str:
  """Render SVG to high-DPI PNG using Inkscape CLI."""
  png_path = os.path.splitext(svg_path)[0] + ".png"
  inkscape = shutil.which("inkscape")
  if not inkscape:
    raise RuntimeError("Inkscape CLI not found on PATH; cannot export PNG.")
  subprocess.run(
      [
          inkscape,
          svg_path,
          "--export-type=png",
          f"--export-filename={png_path}",
          f"--export-dpi={dpi}",
          "--export-area-page",
          "--export-background=#ffffff",
          "--export-background-opacity=1.0",
      ],
      check=True,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
  )
  return png_path


def main() -> None:
  ap = argparse.ArgumentParser(description="Generate pymtl3-core SVG/PNG figures.")
  ap.add_argument("--png", action="store_true", help="Also render high-DPI PNGs via Inkscape.")
  ap.add_argument("--dpi", type=int, default=192, help="PNG export DPI (default 192 = 2x).")
  args = ap.parse_args()

  for fn in [
      gen_core_soc_architecture,
      gen_cores_microarch,
      gen_sim_translation_flow,
      gen_benchmarks_comparison,
  ]:
    svg_path = fn()
    print("Generated:", svg_path)
    if args.png:
      png_path = export_png(svg_path, dpi=args.dpi)
      print("Rendered: ", png_path)


if __name__ == "__main__":
  main()

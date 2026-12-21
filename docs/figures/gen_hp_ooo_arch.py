#!/usr/bin/env python3
"""
Generate publication-grade Batten-style microarchitecture diagram for
`HpOooProc` (`hp_ooo`: 10-wide RV64GCV supercore) ->
  docs/figures/hp_ooo_arch.svg
  docs/figures/hp_ooo_arch.png

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

import os
import sys

SKILL_SCRIPTS = "/Users/moyangwang/.gemini/config/plugins/cb-skills/skills/batten-draw/scripts"
sys.path.insert(0, SKILL_SCRIPTS)

from batten_svg import BattenDiagram


def build_hp_ooo_diagram(out_svg: str) -> None:
  d = BattenDiagram(
    width=766,
    height=410,
    font_mode="times",
    title="HpOooProc 10-Wide RV64GCV Supercore Microarchitecture",
    desc="10-wide superscalar OOO RV64GCV core with 192 KiB 6-way L1I, 128 KiB 8-way 2R L1D, 1.5 MiB 12-way Private L2, TAGE+Loop+iBTB, 512-ROB, 16-slot Checkpoint RAT, 112-IQ scheduler, 8 ALU, 2 FPU, and 512-bit RVV 1.0.",
  )

  # ------------------------------------------------------------------
  # 5-Column Supercore Layout (W <= 760px, medFs=11.0 -> fs/W >= 1.45%)
  # ------------------------------------------------------------------
  x_c1, w_c1 = 18,  128   # Front-End (18..146)
  x_c2, w_c2 = 176, 118   # Decode & Rename (176..294)
  x_c3, w_c3 = 324, 110   # 112-Entry Scheduler (324..434)
  x_c4, w_c4 = 460, 126   # 12-Wide Exec & Dual LSU (460..586)
  x_c5, w_c5 = 616, 124   # 512-ROB Commit & 512b RVV (616..740)

  y_top = 24
  y_bot = 322

  headers = [
    (x_c1 + w_c1 / 2, "1. Fetch (64 B/c)"),
    (x_c2 + w_c2 / 2, "2. 10W Dec / Ren"),
    (x_c3 + w_c3 / 2, "3. 112-IQ Sched"),
    (x_c4 + w_c4 / 2, "4. 12W Exec & LSU"),
    (x_c5 + w_c5 / 2, "5. Commit & RVV"),
  ]
  for cx, lbl in headers:
    d.text(cx, 12, lbl, fs=11.5, bold=True, anchor="middle", layer="annotations")

  # Stage dividers placed cleanly offset from every vertical bus track!
  for dx in (161, 309, 447, 601):
    d.stage_divider(dx, 20, y_bot + 2)

  # ------------------------------------------------------------------
  # Col 1: High-Bandwidth Fetch Front-End
  # ------------------------------------------------------------------
  l1i = d.sram(
    x_c1, y_top + 2, w_c1, 58,
    "192 KiB L1 I-Cache\n512×6W · 8R (64 B/c)\nStore-Snoop Coherent",
    clk=True, stack=2, fs=11.0, sw=1.0,
  )
  itlb = d.box(
    x_c1, l1i.bottom_y + 13, w_c1, 32,
    "Sv39 ITLB + Perm\n4K / 2M / 1G",
    style="control", fs=11.0, sw=0.95,
  )
  tage = d.box(
    x_c1, itlb.bottom_y + 10, w_c1, 86,
    "TageBranchPred\n4-Tbl TAGE (24b GHR)\n16-ent Loop Pred\n128-ent 2-Way BTB\n32-ent iBTB · 16-RAS",
    style="control", fs=11.0, sw=1.0,
  )
  fq = d.array_box(
    x_c1, tage.bottom_y + 12, w_c1, 52,
    "16-ent FetchQueue\nDecoupled Circular\n10W + TAGE Meta",
    style="reg", ticks=5, fs=11.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Col 2: 10-Wide Decode, Register Rename & 16-Checkpoint RAT
  # ------------------------------------------------------------------
  dec = d.stacked_box(
    x_c2, y_top + 2, w_c2, 56,
    "10× RVC + Dec\nRV64GC + VecDec\nIntra-Bundle RAW",
    copies=2, offset=3.0, style="neutral", fs=11.0, sw=1.0,
  )
  rat = d.array_box(
    x_c2, dec.bottom_y + 14, w_c2, 74,
    "HpRenameTable\nInt/FP RAT (32×9b)\n16-Slot BrChk Tbl\nO(32) 1-Cyc Restore",
    style="reg", ticks=5, fs=11.0, sw=1.0,
  )
  arf = d.sram(
    x_c2, rat.bottom_y + 12, w_c2, 60,
    "Int & FP ARF\nInt 32×64b (20R10W)\nFP 32×64b (30R10W)",
    clk=True, stack=2, fs=11.0, sw=1.0,
  )
  bypass = d.box(
    x_c2, arf.bottom_y + 14, w_c2, 48,
    "13-CDB + ROB30\nOperand Bypass &\n4-Bank RR Assign",
    style="neutral", fs=11.0, sw=0.95,
  )

  # ------------------------------------------------------------------
  # Col 3: Distributed 112-Entry Scheduler (12-Wide Scalar Issue)
  # ------------------------------------------------------------------
  int_iq = d.stacked_box(
    x_c3, y_top + 6, w_c3, 80,
    "4×16 IntIQ Banks\n64 Entries Total\n8-Wide Oldest-1st\n14-CDB Wakeup",
    copies=3, offset=3.0, style="reg", fs=11.0, sw=1.0,
  )
  mem_iq = d.array_box(
    x_c3, int_iq.bottom_y + 18, w_c3, 72,
    "HpMemIq\n32 Entries · 2-Iss\nUnres-Store Gate\n14-CDB Wakeup",
    style="reg", ticks=5, fs=11.0, sw=1.0,
  )
  fp_iq = d.array_box(
    x_c3, mem_iq.bottom_y + 16, w_c3, 64,
    "HpFpIq\n16 Entries · 2-Iss\n3-Src FMA Wake",
    style="reg", ticks=4, fs=11.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Col 4: 12-Wide Execution Cluster & Dual-Port OOO LSU
  # ------------------------------------------------------------------
  alu = d.stacked_box(
    x_c4, y_top + 4, w_c4, 56,
    "8× IntAluMulDiv\nRV64IM + 8-Lane\nOldest-Misp Arb",
    copies=3, offset=3.0, style="neutral", fs=11.0, sw=1.0,
  )
  lsu_top = d.box(
    x_c4, alu.bottom_y + 14, w_c4, 44,
    "2× AGU + 2× DTLB\nShared Sv39 PTW\nHead Split / RV64A",
    style="control", fs=11.0, sw=1.0,
  )
  l1d = d.sram(
    x_c4, lsu_top.bottom_y + 10, w_c4, 52,
    "128 KiB L1 D-Cache\n256×8W · 2R WT\n2 Loads/Cyc (1-Cyc)",
    clk=True, stack=2, fs=11.0, sw=1.0,
  )
  sq = d.array_box(
    x_c4, l1d.bottom_y + 13, w_c4, 40,
    "32-ent HpStoreQ\n2P STLF · MMIO Grd",
    style="reg", ticks=4, fs=11.0, sw=1.0,
  )
  fpu = d.stacked_box(
    x_c4, sq.bottom_y + 10, w_c4, 44,
    "2× IEEE-754 FPU\nFP32/64 FMA · Div",
    copies=2, offset=3.0, style="neutral", fs=11.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Col 5: 512-Entry ROB, 10-Wide Commit, & 512-Bit RVV 1.0 Engine
  # ------------------------------------------------------------------
  rob = d.array_box(
    x_c5, y_top + 2, w_c5, 68,
    "512-ent Circular ROB\nO(1) Reset & Squash\n30R Tag · 14 WB\n10-Wide Head Win",
    style="reg", ticks=6, fs=11.0, sw=1.0,
  )
  commit = d.box(
    x_c5, rob.bottom_y + 10, w_c5, 60,
    "10W Commit & CSR\nM/S/U Priv v1.12\nmisa.V · mstatus.VS\nBPU Train · mngr",
    style="neutral", fs=11.0, sw=1.0,
  )
  rvv_c = d.container(
    x_c5 - 2, commit.bottom_y + 10, w_c5 + 4, 132,
    title="512b RVV 1.0 (Zve64d)",
    style="highlight", dashed=False, fill="red_a", fs=11.0, sw=1.15,
    title_pos="top-center",
  )
  vrf = d.sram(
    x_c5 + 4, rvv_c.y + 19, w_c5 - 8, 44,
    "32×512b VRF (2 KiB)\nVLEN=512 · LMUL 1..8",
    clk=True, stack=2, fs=10.0, sw=0.95,
  )
  # Crisp white inner fill + red_d stroke for strong contrast inside red_a container
  vlanes = d.stacked_box(
    x_c5 + 4, vrf.bottom_y + 10, w_c5 - 8, 48,
    "8× FPU SIMD Lanes\n16 FP64 FLOPs/Cyc\nInt/Mask/Red/Sv39",
    copies=2, offset=2.5, style="neutral", fs=10.0, sw=0.95,
  )

  # ------------------------------------------------------------------
  # Bottom Feedback Rails, 1.5 MiB Private L2, & External 20-Port I/O
  # ------------------------------------------------------------------
  y_cdb = y_bot + 14   # Red 14-CDB wakeup / 13-CDB bypass rail (y=336)
  y_sqh = y_bot + 36   # Blue 1-cyc BrChk squash & TAGE train rail (y=358)
  y_l2  = y_bot + 56   # 1.5 MiB 12-Way Private Unified L2 Cache (y=378..412)
  y_ext = y_bot + 102  # External val/rdy interface pills (y=424)

  l2 = d.sram(
    x_c1 + 6, y_l2, 560, 32,
    "1.5 MiB Private Unified L2 Cache (HpL2Cache · 2048×12W · 64B Line · 1-Cyc Hit · MMIO/AMO Bypass)",
    clk=True, stack=2, fs=10.5, sw=1.0,
  )

  imem_p = d.auto_box(
    x_c1 + 36, y_ext, "imem (val/rdy 64b)",
    pad_x=7, pad_y=4.5, style="interface", fs=10.0, sw=0.95,
  )
  dmem_p = d.auto_box(
    x_c4 - 16, y_ext, "dmem (val/rdy 64b)",
    pad_x=7, pad_y=4.5, style="interface", fs=10.0, sw=0.95,
  )
  mngr_p = d.auto_box(
    x_c5 + 2, y_ext, "mngr2proc / proc2mngr",
    pad_x=6, pad_y=4.5, style="interface", fs=10.0, sw=0.95,
  )

  # ------------------------------------------------------------------
  # Forward Pipeline Data Wires (Zero Mask/Divider/Box Collisions)
  # ------------------------------------------------------------------
  # Col 1 internal — terminate at outer bottom of stacked SRAM back rect (+3.5)!
  d.wire([itlb.top(), (l1i.cx, l1i.bottom_y + 3.5)], arrow_end=True, arrow_size="xs", sw=0.95)
  d.wire([tage.bottom(), fq.top()], arrow_end=True, arrow_size="xs", sw=0.95)
  # L1I -> FetchQ along inner right pocket x=151
  d.wire(
    [(l1i.right_x + 3.5, l1i.cy + 10), (151, l1i.cy + 10),
     (151, fq.cy - 10), fq.right(-10)],
    arrow_end=True, arrow_size="xs", sw=0.95,
  )
  # L1I <-> Private L2 (I-channel) along far-left outer rail x=5, and L2 <-> imem
  d.wire(
    [l2.left(), (5, l2.cy), (5, l1i.cy), l1i.left()],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.95,
  )
  d.wire(
    [(imem_p.cx, l2.bottom_y + 3.5), imem_p.top()],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.95,
  )

  # Helper: tight white halo strictly behind corridor width labels
  def width_lbl(x_c, y_c, txt):
    hw = 9.0 if len(txt) >= 3 else 5.5
    d.add_raw(
      f'<rect x="{x_c - hw:.1f}" y="{y_c - 5.2:.1f}" width="{2 * hw:.1f}" height="10.4" fill="#ffffff" stroke="none"/>',
      layer="annotations",
    )
    d.text(x_c, y_c, txt, fs=9.5, bold=True, anchor="middle", layer="annotations")

  # Col 1 -> Col 2 (FetchQ -> Decode, 10W) along x=156 (5px left of divider 161)
  d.wire(
    [fq.right(10), (156, fq.cy + 10), (156, dec.cy), dec.left()],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  width_lbl(166.5, dec.cy - 9, "10W")

  # Col 2 internal
  d.wire([dec.bottom(), rat.top()], arrow_end=True, arrow_size="xs", sw=0.95)
  d.wire([rat.bottom(), arf.top()], arrow_end=True, arrow_size="xs", sw=0.95)
  d.wire([(arf.cx, arf.bottom_y + 3.5), bypass.top()], arrow_end=True, arrow_size="xs", sw=0.95)

  # Col 2 -> Col 3 (Dispatch fanout along x=302, 7px left of divider 309)
  bus_d = 302
  d.wire(
    [bypass.right(), (bus_d, bypass.cy), (bus_d, int_iq.cy), int_iq.left()],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  d.dot(bus_d, mem_iq.cy, r=2.0)
  d.wire([(bus_d, mem_iq.cy), mem_iq.left()], arrow_end=True, arrow_size="xs", sw=1.0)
  d.dot(bus_d, fp_iq.cy, r=2.0)
  d.wire([(bus_d, fp_iq.cy), fp_iq.left()], arrow_end=True, arrow_size="xs", sw=1.0)
  width_lbl(313.5, int_iq.cy - 9, "10W")

  # Col 3 -> Col 4 (12-wide issue: 8 ALU + 2 MEM + 2 FPU, offset from divider 447)
  d.wire(
    [(int_iq.right_x + 6, alu.cy), alu.left()],
    arrow_end=True, arrow_size="xs", sw=1.15,
  )
  width_lbl(449.5, alu.cy - 9, "8×")
  d.wire(
    [mem_iq.right(), (442, mem_iq.cy), (442, lsu_top.cy), lsu_top.left()],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  d.text(453.5, lsu_top.cy - 9, "2×", fs=9.5, bold=True, anchor="middle", layer="annotations")
  d.wire(
    [fp_iq.right(), (442, fp_iq.cy), (442, fpu.cy), fpu.left()],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  d.text(453.5, fpu.cy - 9, "2×", fs=9.5, bold=True, anchor="middle", layer="annotations")

  # Col 4 internal LSU links — terminate cleanly at SRAM outer edge (+3.5)!
  d.wire([lsu_top.bottom(), l1d.top()], arrow_start=True, arrow_end=True, arrow_size="xxs", sw=0.9)
  d.wire([(l1d.cx, l1d.bottom_y + 3.5), sq.top()], arrow_start=True, arrow_end=True, arrow_size="xxs", sw=0.9)

  # Col 4 -> Col 5:
  #   x=592: dmem (black) closer to Stage 4 -> ZERO crossings on L1D & StoreQ stubs!
  #   x=597: VecMem (black) connecting RVV <-> AGU/DTLB/PTW (single clean crossing at y=130)
  #   x=607: 14-CDB (red) connecting 8 ALU + L1D + 2 FPU -> ROB + wakeup rail (6px right of divider 601)
  bus_dm = 592
  bus_vm = 597
  bus_wb = 607

  # VecMem (RVV <-> AGU/DTLB/PTW) in crisp black at x=597
  d.wire(
    [rvv_c.left(14), (bus_vm, rvv_c.cy + 14), (bus_vm, lsu_top.cy + 10), lsu_top.right(10)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.95, color="black",
  )

  # dmem trunk serving AGU/PTW, L1 D-Cache, and StoreQ -> drops straight into Private L2 right edge at x=592
  d.wire(
    [lsu_top.right(-8), (bus_dm, lsu_top.cy - 8), (bus_dm, l2.cy), (l2.right_x + 3.5, l2.cy)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.95, color="black",
  )
  d.wire(
    [(dmem_p.cx, l2.bottom_y + 3.5), dmem_p.top()],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.95, color="black",
  )
  d.dot(bus_dm, l1d.cy + 10, r=1.8, color="black")
  d.wire([(l1d.right_x + 3.5, l1d.cy + 10), (bus_dm, l1d.cy + 10)], arrow_end=False, sw=0.9, color="black")
  d.dot(bus_dm, sq.cy, r=1.8, color="black")
  d.wire([sq.right(), (bus_dm, sq.cy)], arrow_end=False, sw=0.9, color="black")

  # 14-CDB red trunk (8 ALU + L1D/STLF + 2 FPU -> ROB & bottom wakeup rail)
  d.wire(
    [(alu.right_x + 6, alu.cy), (bus_wb, alu.cy), (bus_wb, rob.cy - 10), rob.left(-10)],
    arrow_end=True, arrow_size="xs", sw=1.15, color="red_c",
  )
  d.dot(bus_wb, alu.cy, r=2.0, color="red_c")
  d.dot(bus_wb, l1d.cy - 8, r=2.0, color="red_c")
  d.wire([(l1d.right_x + 3.5, l1d.cy - 8), (bus_wb, l1d.cy - 8)], arrow_end=False, sw=1.05, color="red_c")
  d.dot(bus_wb, fpu.cy, r=2.0, color="red_c")
  d.wire([(fpu.right_x + 3.0, fpu.cy), (bus_wb, fpu.cy), (bus_wb, alu.cy)],
         arrow_end=False, sw=1.05, color="red_c")

  # Col 5 internal (ROB -> Commit -> RVV & mngr)
  d.wire([rob.bottom(), commit.top()], arrow_end=True, arrow_size="xs", sw=1.1)
  d.wire([commit.bottom(), rvv_c.top()], arrow_start=True, arrow_end=True, arrow_size="xs",
         sw=1.0, color="red_c")

  # Right-edge wires with generous 7px clearance from RVV border (x=742)!
  d.wire(
    [mngr_p.right(), (756, mngr_p.cy), (756, commit.cy - 6), commit.right(-6)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=0.95,
  )

  # ------------------------------------------------------------------
  # Bottom Feedback Buses (Clean Wakeup Spine + True Control Targets)
  # ------------------------------------------------------------------
  # 1. Red 14-CDB Wakeup (feeds ALL 3 IQs via spine x=316!) + 13-CDB Bypass
  d.wire(
    [(bus_wb, fpu.cy), (bus_wb, y_cdb), (bypass.cx, y_cdb), bypass.bottom()],
    arrow_end=True, arrow_size="xs", sw=1.1, color="red_c",
  )
  # Red wakeup spine at x=316 tapping HpFpIq, HpMemIq, and 4x16 IntIQ!
  wake_x = 316
  d.dot(wake_x, y_cdb, r=2.0, color="red_c")
  d.wire(
    [(wake_x, y_cdb), (wake_x, int_iq.cy + 20), int_iq.left(20)],
    arrow_end=True, arrow_size="xs", sw=1.0, color="red_c",
  )
  d.dot(wake_x, mem_iq.cy + 16, r=1.8, color="red_c")
  d.wire([(wake_x, mem_iq.cy + 16), mem_iq.left(16)], arrow_end=True, arrow_size="xs", sw=0.95, color="red_c")
  d.dot(wake_x, fp_iq.cy + 14, r=1.8, color="red_c")
  d.wire([(wake_x, fp_iq.cy + 14), fp_iq.left(14)], arrow_end=True, arrow_size="xs", sw=0.95, color="red_c")

  # Place red CDB label cleanly BELOW y_cdb (between y_cdb and y_sqh — ZERO vertical wire crossings!)
  d.text(414, y_cdb + 11, "14-CDB Wakeup / 13-CDB Bypass (8 ALU, 2 FastLd, 1 SlowLd, 2 FPU, Split)",
         fs=9.8, color="red_d", anchor="middle", layer="annotations")

  # 2. Blue 1-Cyc BrChk Squash / 10W Commit ARF WB & TAGE Train
  #    Routes cleanly to TageBranchPred + FetchQueue (x=11) AND HpRenameTable + ARF (x=169)!
  d.wire(
    [commit.right(14), (749, commit.cy + 14), (749, y_sqh),
     (11, y_sqh), (11, tage.cy), tage.left()],
    arrow_end=True, arrow_size="xs", sw=0.95, color="ctrl_blue",
  )
  d.dot(11, fq.cy, r=1.8, color="ctrl_blue")
  d.wire([(11, fq.cy), fq.left()], arrow_end=True, arrow_size="xs", sw=0.9, color="ctrl_blue")

  # Stage 2 blue branch into HpRenameTable & Int/FP ARF (x=169, right of divider 161)
  d.dot(169, y_sqh, r=2.0, color="ctrl_blue")
  d.wire(
    [(169, y_sqh), (169, rat.cy), rat.left()],
    arrow_end=True, arrow_size="xs", sw=0.95, color="ctrl_blue",
  )
  d.dot(169, arf.cy, r=1.8, color="ctrl_blue")
  d.wire([(169, arf.cy), arf.left()], arrow_end=True, arrow_size="xs", sw=0.9, color="ctrl_blue")

  d.text(318, y_sqh + 11, "1-Cyc BrChk Squash / 10W Commit ARF WB & TAGE Train",
         fs=10.0, color="ctrl_blue", anchor="middle", layer="annotations")

  d.save(out_svg, auto_fit=True, pad=8)


if __name__ == "__main__":
  out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hp_ooo_arch.svg")
  build_hp_ooo_diagram(out)
  print("Wrote", out)

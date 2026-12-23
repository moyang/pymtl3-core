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
    height=396,
    font_mode="times",
    title="HpOooProc 10-Wide RV64GCV Supercore Microarchitecture",
    desc="10-wide superscalar OOO RV64GCV core with 192 KiB 6-way L1I, 128 KiB 8-way 2R L1D, 1.5 MiB 12-way Private L2, TAGE+Loop+iBTB, 512-ROB, 16-slot Checkpoint RAT, 112-IQ scheduler, 8 ALU, 2 FPU, and 512-bit RVV 1.0.",
  )

  # ------------------------------------------------------------------
  # 5-Column Integer-Snapped Supercore Grid (Zero 0.5-2px Drifts,
  # Terse 2-Line Leaf Labels Across Every Block)
  # ------------------------------------------------------------------
  x_c1, w_c1 = 18,  128   # Front-End (18..146)
  x_c2, w_c2 = 176, 118   # Decode & Rename (176..294)
  x_c3, w_c3 = 324, 110   # 112-Entry Scheduler (324..434)
  x_c4, w_c4 = 460, 126   # 12-Wide Exec & Dual LSU (460..586)
  x_c5, w_c5 = 616, 124   # 512-ROB Commit & 512b RVV (616..740)

  y_top = 26
  y_bot = 276

  headers = [
    (x_c1 + w_c1 // 2, "1. Fetch (64 B/c)"),
    (x_c2 + w_c2 // 2, "2. 10W Dec / Ren"),
    (x_c3 + w_c3 // 2, "3. 112-IQ Sched"),
    (x_c4 + w_c4 // 2, "4. 12W Exec & LSU"),
    (x_c5 + w_c5 // 2, "5. Commit & RVV"),
  ]
  for cx, lbl in headers:
    d.text(cx, 12, lbl, fs=11.5, bold=True, anchor="middle", layer="annotations")

  # Stage dividers cleanly offset from every vertical bus track
  for dx in (161, 309, 447, 601):
    d.stage_divider(dx, 20, y_bot + 4)

  # ------------------------------------------------------------------
  # Col 1: High-Bandwidth Fetch Front-End (y=26..276)
  # ------------------------------------------------------------------
  l1i = d.sram(
    x_c1, 26, w_c1, 46,
    "192 KiB L1 I-Cache\n512×6W · 8R (64 B/c)",
    clk=True, stack=2, fs=11.0, sw=1.0,
  )
  itlb = d.box(
    x_c1, 86, w_c1, 40,
    "Sv39 ITLB + Perm\n4K / 2M / 1G",
    style="control", fs=11.0, sw=1.0,
  )
  tage = d.box(
    x_c1, 140, w_c1, 66,
    "TAGE + Loop + iBTB\n24b GHR · BTB · RAS",
    style="control", fs=11.0, sw=1.0,
  )
  fq = d.array_box(
    x_c1, 220, w_c1, 56,
    "16-ent FetchQueue\n10W + TAGE Meta",
    style="reg", ticks=5, fs=11.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Col 2: 10-Wide Decode, Register Rename & 16-Checkpoint RAT (y=26..276)
  # ------------------------------------------------------------------
  dec = d.stacked_box(
    x_c2, 26, w_c2, 46,
    "10× RVC + Decode\nRV64GC + VecDec",
    copies=2, offset=3.5, style="neutral", fs=11.0, sw=1.0,
  )
  rat = d.array_box(
    x_c2, 86, w_c2, 54,
    "HpRenameTable\n16-BrChk · O(32) Rest",
    style="reg", ticks=5, fs=11.0, sw=1.0,
  )
  arf = d.sram(
    x_c2, 154, w_c2, 52,
    "Int & FP ARF\n20R10W · 30R10W",
    clk=True, stack=2, fs=11.0, sw=1.0,
  )
  bypass = d.box(
    x_c2, 220, w_c2, 56,
    "13-CDB + ROB30\nBypass & 4B Assign",
    style="neutral", fs=11.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Col 3: Distributed 112-Entry Scheduler (y=26..276)
  # ------------------------------------------------------------------
  int_iq = d.stacked_box(
    x_c3, 26, w_c3, 70,
    "4×16 IntIQ (64e)\n8-Iss · 14-CDB",
    copies=3, offset=3.5, style="reg", fs=11.0, sw=1.0,
  )
  mem_iq = d.array_box(
    x_c3, 114, w_c3, 72,
    "32-ent HpMemIq\n2-Iss · St-Gate",
    style="reg", ticks=5, fs=11.0, sw=1.0,
  )
  fp_iq = d.array_box(
    x_c3, 204, w_c3, 72,
    "16-ent HpFpIq\n2-Iss · 3-Src FMA",
    style="reg", ticks=4, fs=11.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Col 4: 12-Wide Execution Cluster & Dual-Port OOO LSU (y=26..276)
  # ------------------------------------------------------------------
  alu = d.stacked_box(
    x_c4, 26, w_c4, 46,
    "8× IntAluMulDiv\nRV64IM · BrArb",
    copies=3, offset=3.5, style="neutral", fs=11.0, sw=1.0,
  )
  lsu_top = d.box(
    x_c4, 86, w_c4, 40,
    "2× AGU + 2× DTLB\nSv39 PTW · RV64A",
    style="control", fs=11.0, sw=1.0,
  )
  l1d = d.sram(
    x_c4, 140, w_c4, 40,
    "128 KiB L1 D-Cache\n256×8W · 2R WT",
    clk=True, stack=2, fs=11.0, sw=1.0,
  )
  sq = d.array_box(
    x_c4, 192, w_c4, 34,
    "32-ent HpStoreQ\n2P STLF · MMIO",
    style="reg", ticks=4, fs=11.0, sw=1.0,
  )
  fpu = d.stacked_box(
    x_c4, 236, w_c4, 40,
    "2× IEEE-754 FPU\nFP32/64 FMA · Div",
    copies=2, offset=3.5, style="neutral", fs=11.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Col 5: 512-Entry ROB, 10-Wide Commit, & 512-Bit RVV 1.0 (y=26..276)
  # ------------------------------------------------------------------
  rob = d.array_box(
    x_c5, 26, w_c5, 46,
    "512-ent ROB\nO(1) Squash · 10W",
    style="reg", ticks=6, fs=11.0, sw=1.0,
  )
  commit = d.box(
    x_c5, 86, w_c5, 46,
    "10W Commit & CSR\nPriv v1.12 · BPU Trn",
    style="neutral", fs=11.0, sw=1.0,
  )
  rvv_c = d.container(
    x_c5, 140, w_c5, 136,
    title="512b RVV 1.0 (Zve64d)",
    style="highlight", dashed=False, fill="red_a", fs=10.5, sw=1.1,
    title_pos="top-center",
  )
  vrf = d.sram(
    x_c5 + 6, 162, w_c5 - 12, 44,
    "32×512b VRF (2 KiB)\nVLEN=512 · LMUL 1..8",
    clk=True, stack=2, fs=10.0, sw=1.0,
  )
  vlanes = d.stacked_box(
    x_c5 + 6, 220, w_c5 - 12, 44,
    "8× FPU SIMD Lanes\n16 FP64 FLOPs/Cyc",
    copies=2, offset=3.5, style="neutral", fs=10.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Bottom Feedback Rails, 1.5 MiB Private L2, & External 20-Port I/O
  # ------------------------------------------------------------------
  y_cdb = 294   # Red 14-CDB wakeup / 13-CDB bypass rail
  y_sqh = 316   # Blue 1-cyc BrChk squash & TAGE train rail
  y_l2  = 336   # 1.5 MiB 12-Way Private Unified L2 Cache (y=336..366)
  y_ext = 382   # External val/rdy interface pills (y=382..404)

  # Align L2 left edge with Col 1 (x=18) and right edge with Col 4 (x=586)
  l2 = d.sram(
    x_c1, y_l2, (x_c4 + w_c4) - x_c1, 30,
    "1.5 MiB Private Unified L2 Cache (2048×12W · 64B Line · 1-Cyc Hit · MMIO/AMO Bypass)",
    clk=True, stack=2, fs=10.5, sw=1.0,
  )

  imem_p = d.box(
    x_c1, y_ext, w_c1, 22,
    "imem (val/rdy 64b)",
    style="interface", fs=10.0, sw=1.0,
  )
  dmem_p = d.box(
    x_c4, y_ext, w_c4, 22,
    "dmem (val/rdy 64b)",
    style="interface", fs=10.0, sw=1.0,
  )
  mngr_p = d.box(
    x_c5, y_ext, w_c5, 22,
    "mngr2proc / proc2mngr",
    style="interface", fs=10.0, sw=1.0,
  )

  # ------------------------------------------------------------------
  # Forward Pipeline Data Wires (All Integer Coordinates)
  # ------------------------------------------------------------------
  # Col 1 internal
  d.wire([(itlb.cx, itlb.y), (l1i.cx, l1i.bottom_y + 4)], arrow_end=True, arrow_size="xs", sw=1.0)
  d.wire([(tage.cx, tage.bottom_y), (fq.cx, fq.y)], arrow_end=True, arrow_size="xs", sw=1.0)
  # L1I -> FetchQ along inner right pocket x=151
  d.wire(
    [(l1i.right_x + 4, l1i.cy + 8), (151, l1i.cy + 8),
     (151, fq.cy - 10), (fq.right_x, fq.cy - 10)],
    arrow_end=True, arrow_size="xs", sw=1.0,
  )
  # L1I <-> Private L2 (I-channel) along far-left outer rail x=5, and L2 <-> imem
  d.wire(
    [(l2.x, l2.cy), (5, l2.cy), (5, l1i.cy), (l1i.x, l1i.cy)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=1.0,
  )
  d.wire(
    [(imem_p.cx, l2.bottom_y + 4), (imem_p.cx, imem_p.y)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=1.0,
  )

  # Tight white halo strictly behind corridor width labels
  def width_lbl(x_c, y_c, txt):
    hw = 9 if len(txt) >= 3 else 6
    d.add_raw(
      f'<rect x="{x_c - hw}" y="{y_c - 5}" width="{2 * hw}" height="10" fill="#ffffff" stroke="none"/>',
      layer="annotations",
    )
    d.text(x_c, y_c, txt, fs=9.5, bold=True, anchor="middle", layer="annotations")

  # Col 1 -> Col 2 (FetchQ -> Decode, 10W) along x=156
  d.wire(
    [(fq.right_x, fq.cy + 10), (156, fq.cy + 10), (156, dec.cy), (dec.x, dec.cy)],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  width_lbl(166, int(dec.cy) - 9, "10W")

  # Col 2 internal
  d.wire([(dec.cx, dec.bottom_y + 3), (rat.cx, rat.y)], arrow_end=True, arrow_size="xs", sw=1.0)
  d.wire([(rat.cx, rat.bottom_y), (arf.cx, arf.y)], arrow_end=True, arrow_size="xs", sw=1.0)
  d.wire([(arf.cx, arf.bottom_y + 4), (bypass.cx, bypass.y)], arrow_end=True, arrow_size="xs", sw=1.0)

  # Col 2 -> Col 3 (Dispatch fanout along x=302)
  bus_d = 302
  d.wire(
    [(bypass.right_x, bypass.cy), (bus_d, bypass.cy), (bus_d, int_iq.cy), (int_iq.x, int_iq.cy)],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  d.dot(bus_d, mem_iq.cy, r=2.0)
  d.wire([(bus_d, mem_iq.cy), (mem_iq.x, mem_iq.cy)], arrow_end=True, arrow_size="xs", sw=1.0)
  d.dot(bus_d, fp_iq.cy, r=2.0)
  d.wire([(bus_d, fp_iq.cy), (fp_iq.x, fp_iq.cy)], arrow_end=True, arrow_size="xs", sw=1.0)
  width_lbl(314, int(int_iq.cy) - 9, "10W")

  # Col 3 -> Col 4 (12-wide issue: 8 ALU + 2 MEM + 2 FPU)
  d.wire(
    [(int_iq.right_x + 7, alu.cy), (alu.x, alu.cy)],
    arrow_end=True, arrow_size="xs", sw=1.15,
  )
  width_lbl(450, int(alu.cy) - 9, "8×")
  d.wire(
    [(mem_iq.right_x, mem_iq.cy), (442, mem_iq.cy), (442, lsu_top.cy), (lsu_top.x, lsu_top.cy)],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  d.text(454, int(lsu_top.cy) - 9, "2×", fs=9.5, bold=True, anchor="middle", layer="annotations")
  d.wire(
    [(fp_iq.right_x, fp_iq.cy), (442, fp_iq.cy), (442, fpu.cy), (fpu.x, fpu.cy)],
    arrow_end=True, arrow_size="xs", sw=1.1,
  )
  d.text(454, int(fpu.cy) - 9, "2×", fs=9.5, bold=True, anchor="middle", layer="annotations")

  # Col 4 internal LSU links
  d.wire([(lsu_top.cx, lsu_top.bottom_y), (l1d.cx, l1d.y)], arrow_start=True, arrow_end=True, arrow_size="xxs", sw=1.0)
  d.wire([(l1d.cx, l1d.bottom_y + 4), (sq.cx, sq.y)], arrow_start=True, arrow_end=True, arrow_size="xxs", sw=1.0)

  # Col 4 -> Col 5 vertical corridor tracks:
  #   x=592: dmem trunk (black) -> Private L2 right edge
  #   x=597: VecMem (black) -> RVV <-> AGU/DTLB/PTW
  #   x=607: 14-CDB (red) -> ROB + bottom wakeup rail
  bus_dm = 592
  bus_vm = 597
  bus_wb = 607

  # VecMem (RVV <-> AGU/DTLB/PTW)
  d.wire(
    [(rvv_c.x, rvv_c.cy + 10), (bus_vm, rvv_c.cy + 10), (bus_vm, lsu_top.cy + 8), (lsu_top.right_x, lsu_top.cy + 8)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=1.0, color="black",
  )

  # dmem trunk serving AGU/PTW, L1 D-Cache, and StoreQ -> Private L2 right edge
  d.wire(
    [(lsu_top.right_x, lsu_top.cy - 8), (bus_dm, lsu_top.cy - 8), (bus_dm, l2.cy), (l2.right_x + 4, l2.cy)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=1.0, color="black",
  )
  d.wire(
    [(dmem_p.cx, l2.bottom_y + 4), (dmem_p.cx, dmem_p.y)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=1.0, color="black",
  )
  d.dot(bus_dm, l1d.cy + 8, r=1.8, color="black")
  d.wire([(l1d.right_x + 4, l1d.cy + 8), (bus_dm, l1d.cy + 8)], arrow_end=False, sw=1.0, color="black")
  d.dot(bus_dm, sq.cy, r=1.8, color="black")
  d.wire([(sq.right_x, sq.cy), (bus_dm, sq.cy)], arrow_end=False, sw=1.0, color="black")

  # 14-CDB red trunk (8 ALU + L1D/STLF + 2 FPU -> ROB & bottom wakeup rail)
  d.wire(
    [(alu.right_x + 7, alu.cy), (bus_wb, alu.cy), (bus_wb, rob.cy), (rob.x, rob.cy)],
    arrow_end=True, arrow_size="xs", sw=1.15, color="red_c",
  )
  d.dot(bus_wb, alu.cy, r=2.0, color="red_c")
  d.dot(bus_wb, l1d.cy - 8, r=2.0, color="red_c")
  d.wire([(l1d.right_x + 3.5, l1d.cy - 8), (bus_wb, l1d.cy - 8)], arrow_end=False, sw=1.05, color="red_c")
  d.dot(bus_wb, fpu.cy, r=2.0, color="red_c")
  d.wire([(fpu.right_x + 3.5, fpu.cy), (bus_wb, fpu.cy), (bus_wb, alu.cy)],
         arrow_end=False, sw=1.05, color="red_c")

  # Col 5 internal (ROB -> Commit -> RVV & mngr)
  d.wire([(rob.cx, rob.bottom_y), (commit.cx, commit.y)], arrow_end=True, arrow_size="xs", sw=1.1)
  d.wire([(commit.cx, commit.bottom_y), (rvv_c.cx, rvv_c.y)], arrow_start=True, arrow_end=True, arrow_size="xs",
         sw=1.0, color="red_c")

  # Right-edge mngr interface wire
  d.wire(
    [(mngr_p.right_x, mngr_p.cy), (754, mngr_p.cy), (754, commit.cy - 6), (commit.right_x, commit.cy - 6)],
    arrow_start=True, arrow_end=True, arrow_size="xs", sw=1.0,
  )

  # ------------------------------------------------------------------
  # Bottom Feedback Buses
  # ------------------------------------------------------------------
  # 1. Red 14-CDB Wakeup (feeds ALL 3 IQs via spine x=316) + 13-CDB Bypass
  d.wire(
    [(bus_wb, fpu.cy), (bus_wb, y_cdb), (bypass.cx, y_cdb), (bypass.cx, bypass.bottom_y)],
    arrow_end=True, arrow_size="xs", sw=1.1, color="red_c",
  )
  wake_x = 316
  d.dot(wake_x, y_cdb, r=2.0, color="red_c")
  d.wire(
    [(wake_x, y_cdb), (wake_x, int_iq.cy + 18), (int_iq.x, int_iq.cy + 18)],
    arrow_end=True, arrow_size="xs", sw=1.0, color="red_c",
  )
  d.dot(wake_x, mem_iq.cy + 16, r=1.8, color="red_c")
  d.wire([(wake_x, mem_iq.cy + 16), (mem_iq.x, mem_iq.cy + 16)], arrow_end=True, arrow_size="xs", sw=1.0, color="red_c")
  d.dot(wake_x, fp_iq.cy + 16, r=1.8, color="red_c")
  d.wire([(wake_x, fp_iq.cy + 16), (fp_iq.x, fp_iq.cy + 16)], arrow_end=True, arrow_size="xs", sw=1.0, color="red_c")

  d.text(414, y_cdb + 11, "14-CDB Wakeup / 13-CDB Bypass (8 ALU, 2 FastLd, 1 SlowLd, 2 FPU, Split)",
         fs=9.8, color="red_d", anchor="middle", layer="annotations")

  # 2. Blue 1-Cyc BrChk Squash / 10W Commit ARF WB & TAGE Train
  d.wire(
    [(commit.right_x, commit.cy + 10), (748, commit.cy + 10), (748, y_sqh),
     (11, y_sqh), (11, tage.cy), (tage.x, tage.cy)],
    arrow_end=True, arrow_size="xs", sw=1.0, color="ctrl_blue",
  )
  d.dot(11, fq.cy, r=1.8, color="ctrl_blue")
  d.wire([(11, fq.cy), (fq.x, fq.cy)], arrow_end=True, arrow_size="xs", sw=1.0, color="ctrl_blue")

  d.dot(169, y_sqh, r=2.0, color="ctrl_blue")
  d.wire(
    [(169, y_sqh), (169, rat.cy), (rat.x, rat.cy)],
    arrow_end=True, arrow_size="xs", sw=1.0, color="ctrl_blue",
  )
  d.dot(169, arf.cy, r=1.8, color="ctrl_blue")
  d.wire([(169, arf.cy), (arf.x, arf.cy)], arrow_end=True, arrow_size="xs", sw=1.0, color="ctrl_blue")

  d.text(318, y_sqh + 11, "1-Cyc BrChk Squash / 10W Commit ARF WB & TAGE Train",
         fs=10.0, color="ctrl_blue", anchor="middle", layer="annotations")

  d.save(out_svg, auto_fit=True, pad=8)


if __name__ == "__main__":
  out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hp_ooo_arch.svg")
  build_hp_ooo_diagram(out)
  print("Wrote", out)

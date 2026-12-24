#!/usr/bin/env python3
"""
========================================================================
docs/figures/gen_hp_ooo_benchmarks.py
========================================================================
Generates the publication-grade 2-panel Batten `cb-plot` benchmark figure
comparing all four pluggable PyMTL3 RV64GC/RV64GCV cores (`fsm`,
`in-order`, `ooo`, `hp_ooo`) and 512-bit RVV 1.0 (`Zve64d`) speedups:

  - Panel (a): Standard 6-workload RV64GC bare-metal suite IPC across
    `FsmProc`, `InOrderProc`, `OooProc (W=5)`, and `HpOooProc (W=10)`.
  - Panel (b): 8-kernel Supercore & PassMark Single-Thread proxy cycle
    speedup vs. `FsmProc` baseline, comparing scalar `HpOooProc` vs.
    512-bit RVV 1.0 (`Zve64d`) on `HpOooProc`.

Usage:
  python3 docs/figures/gen_hp_ooo_benchmarks.py [--png] [--dpi 192]

Author : Moyang Wang (moyangwang@gmail.com)
"""

import argparse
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


def _snap2(v: float) -> int:
  return int(round(v / 2.0) * 2)


def gen_hp_ooo_benchmarks() -> str:
  """Generate 2-panel Batten cb-plot: 4-Core RV64GC IPC & 512-bit RVV Speedup."""
  d = BattenDiagram(
      width=740,
      height=262,
      font_mode="times",
      title="Four-Core RV64GC IPC Scaling and 512-Bit RVV 1.0 Super-Core Speedup",
      desc=(
          "(a) Measured Instructions Per Cycle across 6 bare-metal RV64GC "
          "workloads for FsmProc, InOrderProc, OooProc (W=5), and HpOooProc "
          "(W=10); (b) Measured cycle speedup over FsmProc across 8 Supercore "
          "kernels comparing scalar HpOooProc vs. 512-bit RVV 1.0 (Zve64d)."
      ),
  )

  # Authentic cbatten.gpl progressive green luminance ladder + blue_c accent for RVV 1.0
  series_4 = [
      ("FsmProc",          "#ffffff", "#000000"),  # white
      ("InOrderProc",      "#ccf59f", "#000000"),  # green_b
      ("OooProc (W=5)",    "#5ca212", "#000000"),  # green_c
      ("HpOooProc (W=10)", "#2b5400", "#000000"),  # green_d
  ]
  rvv_fill = "#1bb7df"  # blue_c

  # Top centered frameless horizontal legend (2px-aligned swatches)
  leg_y = 6
  leg_items = series_4 + [("HpOooProc + RVV 1.0", rvv_fill, "#000000")]
  leg_xs = [28, 126, 240, 376, 536]
  for (name, fill, stroke), bx in zip(leg_items, leg_xs):
    d.add_raw(
        f'<rect x="{bx}" y="{leg_y}" width="12" height="10" fill="{fill}" stroke="{stroke}" stroke-width="0.85"/>',
        layer="blocks", bbox=(bx, leg_y, bx + 12, leg_y + 10),
    )
    d.text(bx + 16, leg_y + 5.0, name, fs=11.0, anchor="start")

  # ==================================================================
  # Panel (a): 4-Core Standard RV64GC Suite IPC (Linear 0 .. 5.8)
  # ==================================================================
  ax0, ay0, aw, ah = 46, 32, 316, 156
  ax1, ay1 = ax0 + aw, ay0 + ah

  y_max_a = 5.8
  for tick in [0, 1, 2, 3, 4, 5]:
    ty = _snap2(ay1 - (tick / y_max_a) * ah)
    if tick > 0:
      d.add_raw(
          f'<line x1="{ax0}" y1="{ty}" x2="{ax1}" y2="{ty}" stroke="#cccccc" stroke-width="0.65" stroke-dasharray="2.5,2"/>',
          layer="bg", bbox=(ax0, ty, ax1, ty),
      )
    d.add_raw(
        f'<line x1="{ax0 - 4}" y1="{ty}" x2="{ax0}" y2="{ty}" stroke="#000000" stroke-width="0.85"/>',
        layer="wires", bbox=(ax0 - 4, ty, ax0, ty),
    )
    d.text(ax0 - 7, ty, f"{tick}", fs=10.6, anchor="end")

  d.add_raw(
      f'<path d="M {ax0},{ay0} L {ax0},{ay1} L {ax1},{ay1}" fill="none" stroke="#000000" stroke-width="1.0"/>',
      layer="wires", bbox=(ax0, ay0, ax1, ay1),
  )
  d.text(14, ay0 + ah / 2, "Simulated IPC (inst/cyc)", fs=11.2, anchor="middle", rotate=-90)

  # Exact verbatim measured values from build/benchmark_results.json
  perf_data = [
      ("Dhry",   0.290, 0.652, 1.195, 1.860),
      ("CoreM",  0.318, 0.795, 1.467, 2.482),
      ("MatMul", 0.294, 0.811, 1.947, 3.513),
      ("Qsort",  0.344, 0.845, 1.789, 2.384),
      ("DAXPY",  0.238, 0.703, 1.266, 2.107),
      ("ILP-5",  0.436, 1.000, 4.235, 5.178),
      ("Suite",  0.315, 0.784, 1.590, 2.450),
  ]
  n_a = len(perf_data)
  grp_w_a = aw / n_a
  bar_w_a = 8
  for i, (lbl, v0, v1, v2, v3) in enumerate(perf_data):
    cx = _snap2(ax0 + (i + 0.5) * grp_w_a)
    if i == n_a - 1:
      sep_x = _snap2(ax0 + i * grp_w_a)
      d.add_raw(
          f'<line x1="{sep_x}" y1="{ay0}" x2="{sep_x}" y2="{ay1}" stroke="#8c8c8c" stroke-width="0.80" stroke-dasharray="3,2"/>',
          layer="wires", bbox=(sep_x, ay0, sep_x, ay1),
      )
    vals = [v0, v1, v2, v3]
    for j, val in enumerate(vals):
      bx = cx - 2 * bar_w_a + j * bar_w_a
      bh = max(2, _snap2((val / y_max_a) * ah))
      by = ay1 - bh
      _, fill, stroke = series_4[j]
      d.add_raw(
          f'<rect x="{bx}" y="{by}" width="{bar_w_a}" height="{bh}" fill="{fill}" stroke="{stroke}" stroke-width="0.75"/>',
          layer="blocks", bbox=(bx, by, bx + bar_w_a, ay1),
      )
      if j == 3:
        lbl_x = bx + bar_w_a / 2 - (2.0 if lbl == "ILP-5" else 0.0)
        d.text(lbl_x, by - 7.5, f"{val:.2f}", fs=10.4, anchor="middle", bold=(i == n_a - 1))
    d.text(cx, ay1 + 12.5, lbl, fs=10.6, anchor="middle", bold=(i == n_a - 1))

  d.text(
      ax0 + 8, ay0 + 8,
      "HpOooProc: 2.595 DMIPS/MHz (6.42×)\nSuite 2.45 IPC (7.79× vs. FsmProc)",
      fs=10.4, anchor="start", valign="top", color="black", mask=True, mask_pad=(3.0, 2.0),
  )
  d.subpanel_caption(ax0 + aw / 2, ay1 + 29, "(a) Standard 6-Workload RV64GC Suite IPC", fs=11.4)

  # ==================================================================
  # Panel (b): 8-Kernel Supercore & 512-Bit RVV 1.0 Speedup vs FsmProc
  # ==================================================================
  bx0, by0, bw, bh_tot = 418, 32, 314, 156
  bx1, by1 = bx0 + bw, by0 + bh_tot

  y_max_b = 24.5
  for tick in [0, 5, 10, 15, 20]:
    ty = _snap2(by1 - (tick / y_max_b) * bh_tot)
    if tick > 0:
      d.add_raw(
          f'<line x1="{bx0}" y1="{ty}" x2="{bx1}" y2="{ty}" stroke="#cccccc" stroke-width="0.65" stroke-dasharray="2.5,2"/>',
          layer="bg", bbox=(bx0, ty, bx1, ty),
      )
    d.add_raw(
        f'<line x1="{bx0 - 4}" y1="{ty}" x2="{bx0}" y2="{ty}" stroke="#000000" stroke-width="0.85"/>',
        layer="wires", bbox=(bx0 - 4, ty, bx0, ty),
    )
    d.text(bx0 - 7, ty, f"{tick}×", fs=10.6, anchor="end")

  d.add_raw(
      f'<path d="M {bx0},{by0} L {bx0},{by1} L {bx1},{by1}" fill="none" stroke="#000000" stroke-width="1.0"/>',
      layer="wires", bbox=(bx0, by0, bx1, by1),
  )
  d.text(378, by0 + bh_tot / 2, "Cycle Speedup vs. FsmProc", fs=11.2, anchor="middle", rotate=-90)

  # Exact verbatim measured speedups from build/supercore_benchmarks.json
  # Columns: (label, OooProc W=5, HpOooProc Scalar, HpOooProc + 512b RVV 1.0)
  super_data = [
      ("ILP8",  9.85, 13.34, 13.38),
      ("fGEMM", 4.11,  8.09, 21.81),
      ("iGEMM", 4.74,  8.65, 16.51),
      ("Poly8", 2.98,  3.58,  4.70),
      ("Strm",  6.90, 12.23, 12.23),
      ("Prime", 7.95,  9.28,  9.28),
      ("ARX",   6.40,  6.45,  6.45),
      ("GMean*", 5.44,  8.11,  9.13),
  ]
  n_b = len(super_data)
  grp_w_b = bw / n_b
  bar_w_b = 10
  fills_b = [series_4[2][1], series_4[3][1], rvv_fill]
  for i, (lbl, v_ooo, v_hp, v_rvv) in enumerate(super_data):
    cx = _snap2(bx0 + (i + 0.5) * grp_w_b)
    if i == n_b - 1:
      sep_x = _snap2(bx0 + i * grp_w_b)
      d.add_raw(
          f'<line x1="{sep_x}" y1="{by0}" x2="{sep_x}" y2="{by1}" stroke="#8c8c8c" stroke-width="0.80" stroke-dasharray="3,2"/>',
          layer="wires", bbox=(sep_x, by0, sep_x, by1),
      )
    vals = [v_ooo, v_hp, v_rvv]
    for j, val in enumerate(vals):
      rx = cx - 15 + j * bar_w_b
      if rx % 2 != 0:
        rx += 1
      rh = max(2, _snap2((val / y_max_b) * bh_tot))
      ry = by1 - rh
      d.add_raw(
          f'<rect x="{rx}" y="{ry}" width="{bar_w_b}" height="{rh}" fill="{fills_b[j]}" stroke="#000000" stroke-width="0.75"/>',
          layer="blocks", bbox=(rx, ry, rx + bar_w_b, by1),
      )
      if j == 2:
        lbl_x = rx + bar_w_b / 2 - (3.0 if lbl == "ARX" else 0.0)
        lbl_txt = "9.13×" if lbl == "GMean*" else f"{val:.1f}×"
        d.text(lbl_x, ry - 7.5, lbl_txt, fs=10.2, anchor="middle", bold=(i in (1, n_b - 1)))
    d.text(cx, by1 + 12.5, lbl, fs=10.4, anchor="middle", bold=(i == n_b - 1))

  d.text(
      bx0 + 136, by0 + 6,
      "512b RVV 1.0 (8× FP64 FPU):\n21.8× fGEMM · 16.5× iGEMM\n9.13× 8-Kernel GMean*",
      fs=10.2, anchor="start", valign="top", color="black", mask=True, mask_pad=(3.0, 2.0),
  )
  d.subpanel_caption(bx0 + bw / 2, by1 + 29, "(b) Super-Core & 512-Bit RVV 1.0 Speedup", fs=11.4)
  d.text(
      bx0 + bw / 2, by1 + 46,
      "*8-kernel GMean includes fp64_daxpy (7.65× scalar, 2.92× 64b-bus RVV).",
      fs=9.6, italic=True, anchor="middle", color="#444444",
  )

  out_svg = os.path.join(OUT_DIR, "hp_ooo_benchmarks.svg")
  d.save(out_svg, auto_fit=True, pad=6)
  return out_svg


def export_png(svg_path: str, dpi: int = 192) -> str:
  png_path = os.path.splitext(svg_path)[0] + ".png"
  inkscape = shutil.which("inkscape")
  if inkscape:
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
  rsvg = shutil.which("rsvg-convert")
  if rsvg:
    zoom = dpi / 96.0
    subprocess.run(
        [rsvg, "-z", f"{zoom:.2f}", "-b", "white", svg_path, "-o", png_path],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return png_path
  raise RuntimeError("Neither Inkscape nor rsvg-convert found on PATH.")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--png", action="store_true")
  ap.add_argument("--dpi", type=int, default=192)
  args = ap.parse_args()
  svg = gen_hp_ooo_benchmarks()
  print("Generated:", svg)
  if args.png:
    print("Rendered: ", export_png(svg, dpi=args.dpi))


if __name__ == "__main__":
  main()

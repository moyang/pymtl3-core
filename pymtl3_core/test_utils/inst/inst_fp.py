"""
==========================================================================
inst_fp.py
==========================================================================
Batten-style RV64F / RV64D floating-point tests: enabling `mstatus.FS`,
`fmv.d.x`/`fmv.x.d`, `fld`/`fsd`, `fadd.d`, `fmul.d`, `fmadd.d`,
iterative `fdiv.d`/`fsqrt.d`, conversions, and comparisons.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import struct

def _f64_bits( val: float ) -> int:
  return struct.unpack( "<Q", struct.pack( "<d", val ) )[ 0 ]

#-------------------------------------------------------------------------
# gen_fp_arith_and_div_test
#-------------------------------------------------------------------------

def gen_fp_arith_and_div_test():
  b_1p5  = _f64_bits( 1.5  )
  b_2p5  = _f64_bits( 2.5  )
  b_4p0  = _f64_bits( 4.0  )
  b_6p25 = _f64_bits( 6.25 )
  b_9p0  = _f64_bits( 9.0  )
  b_3p0  = _f64_bits( 3.0  )
  b_10p0 = _f64_bits( 10.0 )

  return f"""
    # Enable FPU (mstatus.FS = Initial = 1 << 13)
    lui  x1, 2
    csrs mstatus, x1

    # Load 1.5 and 2.5 via mngr2proc -> fmv.d.x
    csrr    x2, mngr2proc < {b_1p5:#x}
    csrr    x3, mngr2proc < {b_2p5:#x}
    fmv.d.x f1, x2
    fmv.d.x f2, x3

    # 1.5 + 2.5 = 4.0
    fadd.d  f3, f1, f2
    fmv.x.d x4, f3
    csrw    proc2mngr, x4 > {b_4p0:#x}

    # 2.5 * 2.5 = 6.25
    fmul.d  f4, f2, f2
    fmv.x.d x5, f4
    csrw    proc2mngr, x5 > {b_6p25:#x}

    # fmadd: 2.5 * 4.0 + 0.0 -> 1.5 * 4.0 + 4.0 = 10.0
    fmadd.d f5, f1, f3, f3
    fmv.x.d x6, f5
    csrw    proc2mngr, x6 > {b_10p0:#x}

    # Iterative fdiv.d (10.0 / 2.5 = 4.0) & fsqrt.d (sqrt(9.0) = 3.0)
    fdiv.d  f6, f5, f2
    fmv.x.d x7, f6
    csrw    proc2mngr, x7 > {b_4p0:#x}

    csrr    x8, mngr2proc < {b_9p0:#x}
    fmv.d.x f7, x8
    fsqrt.d f8, f7
    fmv.x.d x9, f8
    csrw    proc2mngr, x9 > {b_3p0:#x}

    # Memory roundtrip (fsd / fld) and integer conversion (fcvt.l.d)
    la      x10, fp_buf
    fsd     f8, 0(x10)
    fld     f9, 0(x10)
    fcvt.l.d x11, f9, rtz
    csrw    proc2mngr, x11 > 3

    # Comparison (feq.d, flt.d)
    feq.d   x12, f8, f9
    csrw    proc2mngr, x12 > 1
    flt.d   x13, f1, f2
    csrw    proc2mngr, x13 > 1

    .data
    .align 3
  fp_buf:
    .dword 0
  """

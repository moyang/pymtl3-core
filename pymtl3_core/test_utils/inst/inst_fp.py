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

#-------------------------------------------------------------------------
# gen_fp_fflags_test
#-------------------------------------------------------------------------
# Verifies IEEE-754 accrued exception flags (fcsr.fflags: NV, DZ, OF, UF,
# NX), sticky accumulation, mstatus.FS dirty tracking for integer-dest FP
# ops, non-flagging bitwise ops on sNaN, and speculative wrong-path
# isolation across scalar, pipelined, and superscalar OOO cores.

def gen_fp_fflags_test():
  b_0p0     = _f64_bits( 0.0   )
  b_0p5     = _f64_bits( 0.5   )
  b_1p0     = _f64_bits( 1.0   )
  b_1p5     = _f64_bits( 1.5   )
  b_2p5     = _f64_bits( 2.5   )
  b_3p0     = _f64_bits( 3.0   )
  b_neg1    = _f64_bits( -1.0  )
  b_huge    = _f64_bits( 1e308 )
  b_min_sub = 0x0000000000000001
  b_snan    = 0x7FF0000000000001

  return f"""
    # Enable FPU (mstatus.FS = Initial = 1 << 13)
    lui   x1, 2
    csrs  mstatus, x1
    csrw  fflags, x0

    # Load test operands via mngr2proc
    csrr    x2, mngr2proc < {b_1p5:#x}
    csrr    x3, mngr2proc < {b_2p5:#x}
    csrr    x4, mngr2proc < {b_1p0:#x}
    csrr    x5, mngr2proc < {b_3p0:#x}
    csrr    x6, mngr2proc < {b_0p0:#x}
    csrr    x7, mngr2proc < {b_neg1:#x}
    csrr    x8, mngr2proc < {b_huge:#x}
    csrr    x9, mngr2proc < {b_min_sub:#x}
    csrr    x10, mngr2proc < {b_0p5:#x}
    csrr    x11, mngr2proc < {b_snan:#x}

    fmv.d.x f1, x2
    fmv.d.x f2, x3
    fmv.d.x f3, x4
    fmv.d.x f4, x5
    fmv.d.x f5, x6
    fmv.d.x f6, x7
    fmv.d.x f7, x8
    fmv.d.x f8, x9
    fmv.d.x f9, x10
    fmv.d.x f10, x11

    # 1. Exact add -> fflags == 0
    fadd.d  f11, f1, f2
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0

    # 2. Iterative 1.0 / 3.0 -> NX (0x01)
    fdiv.d  f12, f3, f4
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0x01

    # 3. Sticky accumulation: 1.0 / 0.0 -> DZ | NX (0x09)
    fdiv.d  f13, f3, f5
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0x09

    # 4. Clear & sqrt(-1.0) -> NV (0x10)
    csrw    fflags, x0
    fsqrt.d f14, f6
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0x10

    # 5. Clear & 1e308 * 1e308 -> OF | NX (0x05)
    csrw    fflags, x0
    fmul.d  f15, f7, f7
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0x05

    # 6. Clear & min_sub * 0.5 -> UF | NX (0x03)
    csrw    fflags, x0
    fmul.d  f16, f8, f9
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0x03

    # 7. Bitwise / classify ops on sNaN never raise flags
    csrw    fflags, x0
    fsgnj.d f17, f10, f10
    fclass.d x13, f10
    fmv.x.d x14, f10
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0

    # 8. FS dirty tracking: Clean(2) stays Clean on fmv.x.d, becomes
    #    Dirty(3) on fcvt.w.d(1.5) which sets NX without writing frf
    lui     x15, 6           # mask = 0x6000 (FS bits)
    csrc    mstatus, x15
    lui     x16, 4           # FS = Clean (2 << 13 = 0x4000)
    csrs    mstatus, x16
    fmv.x.d x14, f1
    csrr    x17, mstatus
    and     x17, x17, x15
    csrw    proc2mngr, x17 > 0x4000

    fcvt.w.d x18, f1, rne
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0x01
    csrr    x17, mstatus
    and     x17, x17, x15
    csrw    proc2mngr, x17 > 0x6000

    # 9. Speculative wrong-path FP ops behind a taken branch must NOT
    #    pollute architectural fflags on pipelined or OOO cores
    csrw    fflags, x0
    addi    x19, x0, 1
    mul     x19, x19, x19
    bne     x19, x0, skip_spec_fp
    fdiv.d  f20, f3, f5      # wrong-path DZ
    fsqrt.d f21, f6          # wrong-path NV
    fmul.d  f22, f7, f7      # wrong-path OF | NX
  skip_spec_fp:
    csrr    x12, fflags
    csrw    proc2mngr, x12 > 0
  """

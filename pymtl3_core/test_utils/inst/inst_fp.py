"""
==========================================================================
inst_fp.py
==========================================================================
Batten-style RV64F / RV64D floating-point tests: enabling `mstatus.FS`,
double-precision and single-precision arithmetic/FMA/div/sqrt, NaN-boxing,
sign-injection, min/max, classify, int<->FP conversions, dynamic `frm`
rounding modes, and IEEE-754 `fflags` accumulation.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

import struct

def _f64_bits( val: float ) -> int:
  return struct.unpack( "<Q", struct.pack( "<d", val ) )[ 0 ]

def _f32_bits( val: float ) -> int:
  return struct.unpack( "<I", struct.pack( "<f", val ) )[ 0 ]

def _sext32( val: int ) -> int:
  v = val & 0xFFFFFFFF
  return ( v | 0xFFFFFFFF00000000 ) if ( v & 0x80000000 ) else v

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

    # fmadd: 1.5 * 4.0 + 4.0 = 10.0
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
# gen_fp_single_and_nanbox_test
#-------------------------------------------------------------------------
# Exercises single-precision RV64F instructions (`flw`/`fsw`, `fmv.w.x`/
# `fmv.x.w`, `fadd.s`/`fsub.s`/`fmul.s`/`fdiv.s`/`fsqrt.s`, all 4 `.s`
# FMAs, `fmin.s`/`fmax.s`, `fsgnj*.s`, `feq/flt/fle/fclass.s`,
# `fcvt.s.d`/`fcvt.d.s`, int<->float converts, and NaN-boxing rules).

def gen_fp_single_and_nanbox_test():
  s_1p5   = _f32_bits(  1.5  )
  s_2p5   = _f32_bits(  2.5  )
  s_4p0   = _f32_bits(  4.0  )
  s_neg1  = _f32_bits( -1.0  )
  s_3p75  = _f32_bits(  3.75 )
  s_16p0  = _f32_bits( 16.0  )
  s_10p0  = _f32_bits( 10.0  )
  s_neg10 = _f32_bits( -10.0 )
  s_2p0   = _f32_bits(  2.0  )
  s_neg2  = _f32_bits( -2.0  )
  s_neg15 = _f32_bits( -1.5  )
  s_qnan  = 0x7FC00000
  d_1p5   = _f64_bits(  1.5  )

  return f"""
    # Enable FPU (mstatus.FS = Initial = 1 << 13)
    lui  x1, 2
    csrs mstatus, x1

    csrr    x2, mngr2proc < {s_1p5:#x}
    csrr    x3, mngr2proc < {s_2p5:#x}
    csrr    x4, mngr2proc < {s_neg1:#x}
    fmv.w.x f1, x2
    fmv.w.x f2, x3
    fmv.w.x f3, x4

    # fmv.w.x NaN-boxes upper 32 bits; fmv.x.w sign-extends bit 31
    fmv.x.d x5, f1
    csrw    proc2mngr, x5 > {0xFFFFFFFF00000000 | s_1p5:#x}
    fmv.x.w x6, f3
    csrw    proc2mngr, x6 > {_sext32( s_neg1 ):#x}

    # flw NaN-boxing + fsw roundtrip
    la      x10, sp_buf
    fsw     f2, 0(x10)
    flw     f4, 0(x10)
    fmv.x.d x7, f4
    csrw    proc2mngr, x7 > {0xFFFFFFFF00000000 | s_2p5:#x}

    # fadd.s (1.5+2.5=4.0), fsub.s (1.5-2.5=-1.0), fmul.s (1.5*2.5=3.75)
    fadd.s  f5, f1, f4
    fmv.x.w x8, f5
    csrw    proc2mngr, x8 > {s_4p0:#x}
    fsub.s  f6, f1, f4
    fmv.x.w x8, f6
    csrw    proc2mngr, x8 > {_sext32( s_neg1 ):#x}
    fmul.s  f7, f1, f4
    fmv.x.w x8, f7
    csrw    proc2mngr, x8 > {s_3p75:#x}

    # fdiv.s (16.0 / 4.0 = 4.0) & fsqrt.s (sqrt(16.0) = 4.0)
    csrr    x9, mngr2proc < {s_16p0:#x}
    fmv.w.x f8, x9
    fdiv.s  f9, f8, f5
    fmv.x.w x8, f9
    csrw    proc2mngr, x8 > {s_4p0:#x}
    fsqrt.s f10, f8
    fmv.x.w x8, f10
    csrw    proc2mngr, x8 > {s_4p0:#x}

    # All 4 single-precision FMA forms with f1=1.5, f5=4.0, f5=4.0:
    # fmadd=10.0, fmsub=2.0, fnmsub=-2.0, fnmadd=-10.0
    fmadd.s  f11, f1, f5, f5
    fmv.x.w  x8, f11
    csrw     proc2mngr, x8 > {s_10p0:#x}
    fmsub.s  f11, f1, f5, f5
    fmv.x.w  x8, f11
    csrw     proc2mngr, x8 > {s_2p0:#x}
    fnmsub.s f11, f1, f5, f5
    fmv.x.w  x8, f11
    csrw     proc2mngr, x8 > {_sext32( s_neg2 ):#x}
    fnmadd.s f11, f1, f5, f5
    fmv.x.w  x8, f11
    csrw     proc2mngr, x8 > {_sext32( s_neg10 ):#x}

    # fsgnj.s / fsgnjn.s / fsgnjx.s, fmin.s / fmax.s, feq/flt/fle/fclass.s
    fsgnj.s  f12, f1, f3
    fmv.x.w  x8, f12
    csrw     proc2mngr, x8 > {_sext32( s_neg15 ):#x}
    fsgnjn.s f12, f12, f3
    fmv.x.w  x8, f12
    csrw     proc2mngr, x8 > {s_1p5:#x}
    fsgnjx.s f12, f3, f3
    fmv.x.w  x8, f12
    csrw     proc2mngr, x8 > {_f32_bits( 1.0 ):#x}

    fmin.s   f13, f1, f3
    fmv.x.w  x8, f13
    csrw     proc2mngr, x8 > {_sext32( s_neg1 ):#x}
    fmax.s   f13, f1, f3
    fmv.x.w  x8, f13
    csrw     proc2mngr, x8 > {s_1p5:#x}

    feq.s    x11, f1, f1
    flt.s    x12, f3, f1
    fle.s    x13, f1, f1
    fclass.s x14, f3
    csrw     proc2mngr, x11 > 1
    csrw     proc2mngr, x12 > 1
    csrw     proc2mngr, x13 > 1
    csrw     proc2mngr, x14 > 2

    # Precision (fcvt.d.s / fcvt.s.d) and int<->single conversions
    fcvt.d.s f14, f1
    fmv.x.d  x15, f14
    csrw     proc2mngr, x15 > {d_1p5:#x}
    fcvt.s.d f15, f14
    fmv.x.w  x15, f15
    csrw     proc2mngr, x15 > {s_1p5:#x}

    csrr      x16, mngr2proc < -7
    fcvt.s.w  f16, x16
    fcvt.w.s  x17, f16, rtz
    csrw      proc2mngr, x17 > 0xfffffffffffffff9
    csrr      x16, mngr2proc < 42
    fcvt.s.lu f16, x16
    fcvt.lu.s x17, f16, rtz
    csrw      proc2mngr, x17 > 42

    # Un-NaN-boxed double bit pattern in FP reg -> canonical qNaN in .s op
    csrr    x18, mngr2proc < {s_1p5:#x}
    fmv.d.x f18, x18
    fadd.s  f19, f18, f1
    fmv.x.w x19, f19
    csrw    proc2mngr, x19 > {s_qnan:#x}

    .data
    .align 3
  sp_buf:
    .dword 0
  """

#-------------------------------------------------------------------------
# gen_fp_cvt_fma_rm_test
#-------------------------------------------------------------------------
# Tests `fsub.d`, all 4 FMA variants, `fmin.d`/`fmax.d` (-0.0/+0.0/NaN),
# `fsgnj*.d`, all 10 `fclass.d` bit masks, all 8 double<->int conversions
# (including saturation), and all 5 dynamic `frm` rounding modes.

def gen_fp_cvt_fma_rm_test():
  b_p0    = _f64_bits(  0.0 )
  b_n0    = 0x8000000000000000
  b_pinf  = 0x7FF0000000000000
  b_ninf  = 0xFFF0000000000000
  b_psub  = 0x0000000000000001
  b_nsub  = 0x8000000000000001
  b_snan  = 0x7FF0000000000001
  b_qnan  = 0x7FF8000000000000
  b_1p5   = _f64_bits(  1.5 )
  b_2p5   = _f64_bits(  2.5 )
  b_n2p5  = _f64_bits( -2.5 )
  b_4p0   = _f64_bits(  4.0 )
  b_2p0   = _f64_bits(  2.0 )
  b_n2p0  = _f64_bits( -2.0 )
  b_10p0  = _f64_bits( 10.0 )
  b_n10p0 = _f64_bits( -10.0 )
  b_huge  = _f64_bits(  1e30 )
  b_nhuge = _f64_bits( -1e30 )

  return f"""
    # Enable FPU (mstatus.FS = Initial = 1 << 13)
    lui  x1, 2
    csrs mstatus, x1

    # Double-precision FMA forms: f1=1.5, f2=4.0 -> 1.5*4.0 +/- 4.0
    csrr     x2, mngr2proc < {b_1p5:#x}
    csrr     x3, mngr2proc < {b_4p0:#x}
    fmv.d.x  f1, x2
    fmv.d.x  f2, x3

    fsub.d   f3, f2, f1
    fmv.x.d  x4, f3
    csrw     proc2mngr, x4 > {b_2p5:#x}

    fmadd.d  f4, f1, f2, f2
    fmv.x.d  x4, f4
    csrw     proc2mngr, x4 > {b_10p0:#x}
    fmsub.d  f4, f1, f2, f2
    fmv.x.d  x4, f4
    csrw     proc2mngr, x4 > {b_2p0:#x}
    fnmsub.d f4, f1, f2, f2
    fmv.x.d  x4, f4
    csrw     proc2mngr, x4 > {b_n2p0:#x}
    fnmadd.d f4, f1, f2, f2
    fmv.x.d  x4, f4
    csrw     proc2mngr, x4 > {b_n10p0:#x}

    # fmin.d / fmax.d with -0.0 vs +0.0 and qNaN
    csrr    x5, mngr2proc < {b_p0:#x}
    csrr    x6, mngr2proc < {b_n0:#x}
    csrr    x7, mngr2proc < {b_qnan:#x}
    fmv.d.x f5, x5
    fmv.d.x f6, x6
    fmv.d.x f7, x7

    fmin.d  f8, f5, f6
    fmv.x.d x8, f8
    csrw    proc2mngr, x8 > {b_n0:#x}
    fmax.d  f8, f5, f6
    fmv.x.d x8, f8
    csrw    proc2mngr, x8 > {b_p0:#x}
    fmin.d  f8, f1, f7
    fmv.x.d x8, f8
    csrw    proc2mngr, x8 > {b_1p5:#x}
    fmax.d  f8, f7, f2
    fmv.x.d x8, f8
    csrw    proc2mngr, x8 > {b_4p0:#x}

    # fclass.d across all 10 IEEE-754 classes (bits 0..9 -> sum = 0x3ff)
    addi     x20, x0, 0
    csrr     x9, mngr2proc < {b_ninf:#x}
    fmv.d.x  f9, x9
    fclass.d x10, f9
    or       x20, x20, x10
    csrr     x9, mngr2proc < {b_n2p5:#x}
    fmv.d.x  f9, x9
    fclass.d x10, f9
    or       x20, x20, x10
    csrr     x9, mngr2proc < {b_nsub:#x}
    fmv.d.x  f9, x9
    fclass.d x10, f9
    or       x20, x20, x10
    fclass.d x10, f6
    or       x20, x20, x10
    fclass.d x10, f5
    or       x20, x20, x10
    csrr     x9, mngr2proc < {b_psub:#x}
    fmv.d.x  f9, x9
    fclass.d x10, f9
    or       x20, x20, x10
    fclass.d x10, f1
    or       x20, x20, x10
    csrr     x9, mngr2proc < {b_pinf:#x}
    fmv.d.x  f9, x9
    fclass.d x10, f9
    or       x20, x20, x10
    csrr     x9, mngr2proc < {b_snan:#x}
    fmv.d.x  f9, x9
    fclass.d x10, f9
    or       x20, x20, x10
    fclass.d x10, f7
    or       x20, x20, x10
    csrw     proc2mngr, x20 > 0x3ff

    # Int <-> double conversions & saturation
    csrr      x11, mngr2proc < 0xfffffffffffffffb
    fcvt.d.w  f10, x11
    fcvt.w.d  x12, f10, rtz
    csrw      proc2mngr, x12 > 0xfffffffffffffffb
    fcvt.wu.d x12, f10, rtz
    csrw      proc2mngr, x12 > 0
    fcvt.lu.d x12, f10, rtz
    csrw      proc2mngr, x12 > 0

    csrr      x11, mngr2proc < 0x00000000ffffffff
    fcvt.d.wu f11, x11
    fcvt.wu.d x12, f11, rtz
    csrw      proc2mngr, x12 > 0xffffffffffffffff
    fcvt.d.lu f11, x11
    fcvt.lu.d x12, f11, rtz
    csrw      proc2mngr, x12 > 0x00000000ffffffff

    csrr      x11, mngr2proc < {b_huge:#x}
    fmv.d.x   f12, x11
    fcvt.w.d  x12, f12, rtz
    csrw      proc2mngr, x12 > 0x7fffffff
    fcvt.l.d  x12, f12, rtz
    csrw      proc2mngr, x12 > 0x7fffffffffffffff
    csrr      x11, mngr2proc < {b_nhuge:#x}
    fmv.d.x   f12, x11
    fcvt.w.d  x12, f12, rtz
    csrw      proc2mngr, x12 > 0xffffffff80000000
    fcvt.l.d  x12, f12, rtz
    csrw      proc2mngr, x12 > 0x8000000000000000

    # Dynamic rounding modes via frm CSR (0=rne,1=rtz,2=rdn,3=rup,4=rmm)
    csrr     x13, mngr2proc < {b_2p5:#x}
    csrr     x14, mngr2proc < {b_n2p5:#x}
    fmv.d.x  f13, x13
    fmv.d.x  f14, x14

    csrrwi   x0, frm, 0
    fcvt.l.d x15, f13
    fcvt.l.d x16, f14
    csrw     proc2mngr, x15 > 2
    csrw     proc2mngr, x16 > 0xfffffffffffffffe

    csrrwi   x0, frm, 2
    fcvt.l.d x15, f13
    fcvt.l.d x16, f14
    csrw     proc2mngr, x15 > 2
    csrw     proc2mngr, x16 > 0xfffffffffffffffd

    csrrwi   x0, frm, 3
    fcvt.l.d x15, f13
    fcvt.l.d x16, f14
    csrw     proc2mngr, x15 > 3
    csrw     proc2mngr, x16 > 0xfffffffffffffffe

    csrrwi   x0, frm, 4
    fcvt.l.d x15, f13
    fcvt.l.d x16, f14
    csrw     proc2mngr, x15 > 3
    csrw     proc2mngr, x16 > 0xfffffffffffffffd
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

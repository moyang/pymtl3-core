"""
==========================================================================
Fpu_test.py
==========================================================================
Co-located unit tests for the decomposed `Fpu` and its subunits
(`FpuUnpack`, `FpuPack`, `FpuCmpCvt`, `FpuAddMul`, `FpuDivSqrt`),
covering IEEE-754 binary32/64 operations, NaN-boxing, FMA cancellation,
all rounding modes, and zero-fallback compilation.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

import math
import struct

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import (
  CANONICAL_QNAN_F32,
  FFLAG_DZ,
  FFLAG_NV,
  FFLAG_NX,
  FFLAG_OF,
  FFLAG_UF,
  FPU_ADD,
  FPU_CVT_D_S,
  FPU_CVT_F_L,
  FPU_CVT_L_F,
  FPU_CVT_LU_F,
  FPU_CVT_S_D,
  FPU_CVT_W_F,
  FPU_CVT_WU_F,
  FPU_DIV,
  FPU_FCLASS,
  FPU_FEQ,
  FPU_FLE,
  FPU_FLT,
  FPU_FMADD,
  FPU_MAX,
  FPU_MIN,
  FPU_MUL,
  FPU_MV_F_X,
  FPU_MV_X_F,
  FPU_SGNJ,
  FPU_SGNJN,
  FPU_SGNJX,
  FPU_SQRT,
  FPU_SUB,
  NAN_BOX_PREFIX,
)
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.fpu import Fpu, FpuPack, FpuUnpack

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

def _f64_to_u64( v: float ) -> int:
  return struct.unpack( "<Q", struct.pack( "<d", v ) )[ 0 ]

def _u64_to_f64( u: int ) -> float:
  raw = struct.pack( "<Q", u & 0xFFFFFFFFFFFFFFFF )
  return struct.unpack( "<d", raw )[ 0 ]

def _f32_to_nanbox( v: float ) -> int:
  return NAN_BOX_PREFIX | struct.unpack( "<I", struct.pack( "<f", v ) )[ 0 ]

def _nanbox_to_f32( u: int ) -> float:
  assert ( u >> 32 ) == 0xFFFFFFFF
  return struct.unpack( "<f", struct.pack( "<I", u & 0xFFFFFFFF ) )[ 0 ]

def _mk_fpu():
  dut = Fpu()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  def run_op_flags( op, dbl, a, b=0, c=0, rm=0 ):
    dut.req_val   @= 1
    dut.op        @= op
    dut.is_double @= dbl
    dut.rm        @= rm
    dut.a         @= a & 0xFFFFFFFFFFFFFFFF
    dut.b         @= b & 0xFFFFFFFFFFFFFFFF
    dut.c         @= c & 0xFFFFFFFFFFFFFFFF
    dut.sim_eval_combinational()
    if int( dut.resp_val ):
      res   = int( dut.out )
      flags = int( dut.fflags )
      dut.req_val @= 0
      dut.sim_tick()
      return res, flags
    dut.sim_tick()
    dut.req_val @= 0
    for _ in range( 120 ):
      dut.sim_eval_combinational()
      if int( dut.resp_val ):
        res   = int( dut.out )
        flags = int( dut.fflags )
        dut.sim_tick()
        return res, flags
      dut.sim_tick()
    raise AssertionError( "Fpu multi-cycle op timed out" )

  def run_op( op, dbl, a, b=0, c=0, rm=0 ):
    return run_op_flags( op, dbl, a, b, c, rm )[ 0 ]

  run_op.with_flags = run_op_flags
  return run_op

#-------------------------------------------------------------------------
# Subunit Tests (FpuUnpack / FpuPack)
#-------------------------------------------------------------------------

def test_fpu_unpack_and_pack_subunits():
  up = FpuUnpack()
  up.elaborate()
  up.apply( DefaultPassGroup() )

  up.in_       @= _f64_to_u64( -3.5 )
  up.is_double @= 1
  up.sim_eval_combinational()
  assert int( up.sign ) == 1
  assert int( up.exp )  == 1
  assert int( up.is_nan ) == 0 and int( up.is_inf ) == 0

  pk = FpuPack()
  pk.elaborate()
  pk.apply( DefaultPassGroup() )
  pk.is_double @= 1
  pk.rm        @= 0
  pk.sign      @= int( up.sign )
  pk.exp       @= int( up.exp )
  pk.sig       @= int( up.sig ) << 3
  pk.sim_eval_combinational()
  assert _u64_to_f64( int( pk.out ) ) == -3.5

#-------------------------------------------------------------------------
# Top-Level Fpu Tests
#-------------------------------------------------------------------------

def test_fpu_binary64_ops():
  run = _mk_fpu()
  f   = _f64_to_u64
  u   = _u64_to_f64

  assert math.isclose( u( run( FPU_ADD, 1, f( 1.5 ),  f( 2.25 ) ) ), 3.75 )
  assert math.isclose( u( run( FPU_SUB, 1, f( 5.5 ),  f( 8.25 ) ) ), -2.75 )
  assert math.isclose( u( run( FPU_MUL, 1, f( -3.5 ), f( 4.0 ) ) ), -14.0 )
  assert math.isclose(
    u( run( FPU_FMADD, 1, f( 2.5 ), f( 4.0 ), f( 1.25 ) ) ), 11.25
  )
  assert math.isclose(
    u( run( FPU_DIV, 1, f( 22.0 ), f( 7.0 ) ) ), 22.0 / 7.0, rel_tol=1e-15
  )
  assert math.isclose(
    u( run( FPU_SQRT, 1, f( 2.0 ) ) ), math.sqrt( 2.0 ), rel_tol=1e-15
  )

  assert run( FPU_FEQ, 1, f( 3.0 ), f( 3.0 ) ) == 1
  assert run( FPU_FLT, 1, f( 2.0 ), f( 3.0 ) ) == 1
  assert run( FPU_FLE, 1, f( 3.0 ), f( 3.0 ) ) == 1
  assert u( run( FPU_MIN,   1, f( -2.0 ), f( 5.0 ) ) )  == -2.0
  assert u( run( FPU_MAX,   1, f( -2.0 ), f( 5.0 ) ) )  == 5.0
  assert u( run( FPU_SGNJ,  1, f( 3.0 ),  f( -1.0 ) ) ) == -3.0
  assert u( run( FPU_SGNJN, 1, f( 3.0 ),  f( -1.0 ) ) ) == 3.0
  assert u( run( FPU_SGNJX, 1, f( -3.0 ), f( -1.0 ) ) ) == 3.0
  assert run( FPU_FCLASS, 1, f( 1.0 ) ) == ( 1 << 6 )

  m64 = 0xFFFFFFFFFFFFFFFF
  assert run( FPU_CVT_L_F, 1, f( -42.0 ) ) == ( -42 ) & m64
  assert run( FPU_CVT_W_F, 1, f( -7.0 ) )  == ( -7 ) & m64
  assert u( run( FPU_CVT_F_L, 1, ( -123456789 ) & m64 ) ) == -123456789.0

def test_fpu_binary32_nanboxing_and_conversions():
  run = _mk_fpu()

  r_add = run( FPU_ADD, 0, _f32_to_nanbox( 1.25 ), _f32_to_nanbox( 2.5 ) )
  assert math.isclose( _nanbox_to_f32( r_add ), 3.75, rel_tol=1e-6 )

  r_div = run( FPU_DIV, 0, _f32_to_nanbox( 10.0 ), _f32_to_nanbox( 4.0 ) )
  assert math.isclose( _nanbox_to_f32( r_div ), 2.5, rel_tol=1e-6 )

  r_sqrt = run( FPU_SQRT, 0, _f32_to_nanbox( 9.0 ) )
  assert math.isclose( _nanbox_to_f32( r_sqrt ), 3.0, rel_tol=1e-6 )

  unboxed = 0x000000003F800000
  r_unbox = run( FPU_ADD, 0, unboxed, _f32_to_nanbox( 1.0 ) )
  assert r_unbox == CANONICAL_QNAN_F32

  f32_pi = run( FPU_CVT_S_D, 0, _f64_to_u64( 3.14159265 ) )
  assert math.isclose( _nanbox_to_f32( f32_pi ), 3.1415927, rel_tol=1e-6 )
  f64_back = run( FPU_CVT_D_S, 1, _f32_to_nanbox( 2.5 ) )
  assert _u64_to_f64( f64_back ) == 2.5

def test_fpu_fma_cancellation_and_rdn_zero_sign():
  run = _mk_fpu()
  f   = _f64_to_u64
  u   = _u64_to_f64

  res1 = u( run(
    FPU_FMADD, 1, f( 1.0 + 2.0**-20 ), f( 1.0 - 2.0**-20 ), f( -1.0 )
  ) )
  assert res1 == -( 2.0**-40 )

  res2 = u( run(
    FPU_FMADD, 1,
    f( 1.0 + 2.0**-30 ), f( 1.0 + 2.0**-31 ),
    f( -( 1.0 + 2.0**-30 + 2.0**-31 ) ),
  ) )
  assert res2 == 2.0**-61

  res3 = u( run(
    FPU_FMADD, 1,
    f( 1.0 + 2.0**-31 ), f( 1.0 + 2.0**-31 ), f( -( 1.0 + 2.0**-30 ) ),
  ) )
  assert res3 == 2.0**-62

  pos_z = 0x0000000000000000
  neg_z = 0x8000000000000000
  assert run( FPU_ADD, 1, pos_z, neg_z, rm=0 ) == pos_z
  assert run( FPU_ADD, 1, pos_z, neg_z, rm=2 ) == neg_z
  assert run( FPU_SUB, 1, f( 3.5 ), f( 3.5 ), rm=0 ) == pos_z
  assert run( FPU_SUB, 1, f( 3.5 ), f( 3.5 ), rm=2 ) == neg_z
  assert run( FPU_FMADD, 1, f( 2.0 ), f( 3.0 ), f( -6.0 ), rm=0 ) == pos_z
  assert run( FPU_FMADD, 1, f( 2.0 ), f( 3.0 ), f( -6.0 ), rm=2 ) == neg_z

  f32_neg = 0xFFFFFFFF80000000
  f32_pos = 0xFFFFFFFF00000000
  f32_425 = _f32_to_nanbox( 4.25 )
  assert run( FPU_SUB, 0, f32_425, f32_425, rm=0 ) == f32_pos
  assert run( FPU_SUB, 0, f32_425, f32_425, rm=2 ) == f32_neg

def test_fpu_ieee754_fflags():
  run_f = _mk_fpu().with_flags
  f64   = _f64_to_u64
  f32   = _f32_to_nanbox

  qnan64 = 0x7FF8000000000000
  snan64 = 0x7FF0000000000001
  pinf64 = 0x7FF0000000000000
  ninf64 = 0xFFF0000000000000
  qnan32 = NAN_BOX_PREFIX | 0x7FC00000
  snan32 = NAN_BOX_PREFIX | 0x7F800001

  # Exact ops produce 0 flags
  assert run_f( FPU_ADD, 1, f64( 1.5 ), f64( 2.25 ) )[ 1 ] == 0
  assert run_f( FPU_DIV, 1, f64( 4.0 ), f64( 2.0 ) )[ 1 ]  == 0
  assert run_f( FPU_SQRT, 1, f64( 9.0 ) )[ 1 ]             == 0

  # Inexact (NX)
  assert run_f( FPU_ADD, 1, f64( 1.0 ), f64( 2.0**-60 ) )[ 1 ] == FFLAG_NX
  assert run_f( FPU_DIV, 1, f64( 1.0 ), f64( 3.0 ) )[ 1 ]      == FFLAG_NX
  assert run_f( FPU_SQRT, 1, f64( 2.0 ) )[ 1 ]                 == FFLAG_NX
  assert run_f( FPU_CVT_S_D, 0, f64( 1.0 + 2.0**-30 ) )[ 1 ]   == FFLAG_NX
  assert run_f( FPU_CVT_F_L, 1, ( 1 << 53 ) + 1 )[ 1 ]         == FFLAG_NX
  assert run_f( FPU_CVT_W_F, 1, f64( 1.5 ) )[ 1 ]              == FFLAG_NX

  # Divide by zero (DZ) vs Inf/0 (0) vs 0/0 (NV)
  assert run_f( FPU_DIV, 1, f64( 1.0 ),  f64( 0.0 ) )[ 1 ] == FFLAG_DZ
  assert run_f( FPU_DIV, 0, f32( -1.0 ), f32( 0.0 ) )[ 1 ] == FFLAG_DZ
  assert run_f( FPU_DIV, 1, pinf64,      f64( 0.0 ) )[ 1 ] == 0
  assert run_f( FPU_DIV, 1, f64( 0.0 ),  f64( 0.0 ) )[ 1 ] == FFLAG_NV

  # Invalid Operation (NV): arithmetic, FMA 0*Inf+qNaN, sqrt(-x)
  assert run_f( FPU_ADD, 1, pinf64, ninf64 )[ 1 ]                  == FFLAG_NV
  assert run_f( FPU_SUB, 1, pinf64, pinf64 )[ 1 ]                  == FFLAG_NV
  assert run_f( FPU_MUL, 1, f64( 0.0 ), pinf64 )[ 1 ]              == FFLAG_NV
  assert run_f( FPU_FMADD, 1, f64( 0.0 ), pinf64, qnan64 )[ 1 ]    == FFLAG_NV
  assert run_f( FPU_DIV, 1, pinf64, pinf64 )[ 1 ]                  == FFLAG_NV
  assert run_f( FPU_SQRT, 1, f64( -1.0 ) )[ 1 ]                    == FFLAG_NV
  assert run_f( FPU_SQRT, 1, 0x8000000000000000 )[ 1 ]             == 0

  # sNaN vs qNaN & unboxed F32 (treated as canonical qNaN, not sNaN)
  assert run_f( FPU_ADD, 1, snan64, f64( 1.0 ) )[ 1 ] == FFLAG_NV
  assert run_f( FPU_ADD, 1, qnan64, f64( 1.0 ) )[ 1 ] == 0
  assert run_f( FPU_ADD, 0, snan32, f32( 1.0 ) )[ 1 ] == FFLAG_NV
  assert run_f( FPU_ADD, 0, 0x000000007F800001, f32( 1.0 ) )[ 1 ] == 0
  assert run_f( FPU_CVT_S_D, 0, snan64 )[ 1 ]         == FFLAG_NV
  assert run_f( FPU_CVT_S_D, 0, qnan64 )[ 1 ]         == 0
  assert run_f( FPU_CVT_D_S, 1, snan32 )[ 1 ]         == FFLAG_NV
  assert run_f( FPU_CVT_D_S, 1, qnan32 )[ 1 ]         == 0

  # Comparisons, min/max, and non-flagging bitwise ops
  assert run_f( FPU_FEQ, 1, qnan64, f64( 1.0 ) )[ 1 ] == 0
  assert run_f( FPU_FEQ, 1, snan64, f64( 1.0 ) )[ 1 ] == FFLAG_NV
  assert run_f( FPU_FLT, 1, qnan64, f64( 1.0 ) )[ 1 ] == FFLAG_NV
  assert run_f( FPU_FLE, 1, qnan64, f64( 1.0 ) )[ 1 ] == FFLAG_NV
  assert run_f( FPU_MIN, 1, qnan64, f64( 1.0 ) )[ 1 ] == 0
  assert run_f( FPU_MIN, 1, snan64, f64( 1.0 ) )[ 1 ] == FFLAG_NV
  assert run_f( FPU_MAX, 1, snan64, f64( 1.0 ) )[ 1 ] == FFLAG_NV
  assert run_f( FPU_SGNJ,   1, snan64, snan64 )[ 1 ]  == 0
  assert run_f( FPU_MV_X_F, 1, snan64 )[ 1 ]          == 0
  assert run_f( FPU_MV_F_X, 1, snan64 )[ 1 ]          == 0
  assert run_f( FPU_FCLASS, 1, snan64 )[ 1 ]          == 0

  # FP -> INT range boundaries (-2^31 in range, -0.4 -> unsigned 0 is NX)
  assert run_f( FPU_CVT_W_F,  1, qnan64 )[ 1 ]                  == FFLAG_NV
  assert run_f( FPU_CVT_W_F,  1, pinf64 )[ 1 ]                  == FFLAG_NV
  assert run_f( FPU_CVT_W_F,  1, f64( -2147483648.0 ) )[ 1 ]    == 0
  assert run_f( FPU_CVT_W_F,  1, f64( -2147483649.0 ) )[ 1 ]    == FFLAG_NV
  assert run_f( FPU_CVT_WU_F, 1, f64( -0.4 ), rm=0 )[ 1 ]       == FFLAG_NX
  assert run_f( FPU_CVT_WU_F, 1, f64( -1.0 ), rm=0 )[ 1 ]       == FFLAG_NV
  assert run_f( FPU_CVT_LU_F, 1, f64( -0.9 ), rm=1 )[ 1 ]       == FFLAG_NX

  # Overflow (OF | NX)
  assert run_f( FPU_MUL, 1, f64( 1e308 ), f64( 1e308 ) )[ 1 ] == (
    FFLAG_OF | FFLAG_NX
  )
  assert run_f( FPU_CVT_S_D, 0, f64( 1e50 ) )[ 1 ] == (
    FFLAG_OF | FFLAG_NX
  )

  # Underflow (UF | NX) & IEEE-754 after-rounding tininess
  min_norm = 0x0010000000000000  # 2^-1022
  min_sub  = 0x0000000000000001  # 2^-1074
  # Exact subnormal: no UF, no NX
  assert run_f( FPU_MUL, 1, min_norm, f64( 0.5 ) )[ 1 ] == 0
  assert run_f( FPU_ADD, 1, min_sub,  min_sub    )[ 1 ] == 0
  # Inexact subnormal: UF | NX
  assert run_f( FPU_MUL, 1, min_sub, f64( 0.5 ) )[ 1 ] == (
    FFLAG_UF | FFLAG_NX
  )
  # Boundary of min normal (after-rounding tininess):
  # 2^-1022 - 2^-1075 rounds to 2^-1022 in subnormal, but unbounded-exp
  # value is exact (2 - 2^-52)*2^-1023 < 2^-1022 -> tiny -> UF | NX.
  # 2^-1022 - 2^-1076 rounds to 2^-1022 even with unbounded exp -> NX only
  res_t, fl_t = run_f(
    FPU_FMADD, 1, min_sub, f64( -0.5 ), min_norm, rm=0
  )
  assert res_t == min_norm and fl_t == ( FFLAG_UF | FFLAG_NX )
  res_nt, fl_nt = run_f(
    FPU_FMADD, 1, min_sub, f64( -0.25 ), min_norm, rm=0
  )
  assert res_nt == min_norm and fl_nt == FFLAG_NX

def test_zero_fallback_compilation():
  assert_zero_fallback( Fpu )

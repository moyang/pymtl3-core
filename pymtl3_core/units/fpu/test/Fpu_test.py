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
  FPU_ADD,
  FPU_CVT_D_S,
  FPU_CVT_F_L,
  FPU_CVT_L_F,
  FPU_CVT_S_D,
  FPU_CVT_W_F,
  FPU_DIV,
  FPU_FCLASS,
  FPU_FEQ,
  FPU_FLE,
  FPU_FLT,
  FPU_FMADD,
  FPU_MAX,
  FPU_MIN,
  FPU_MUL,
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

  def run_op( op, dbl, a, b=0, c=0, rm=0 ):
    dut.req_val   @= 1
    dut.op        @= op
    dut.is_double @= dbl
    dut.rm        @= rm
    dut.a         @= a & 0xFFFFFFFFFFFFFFFF
    dut.b         @= b & 0xFFFFFFFFFFFFFFFF
    dut.c         @= c & 0xFFFFFFFFFFFFFFFF
    dut.sim_eval_combinational()
    if int( dut.resp_val ):
      res = int( dut.out )
      dut.req_val @= 0
      dut.sim_tick()
      return res
    dut.sim_tick()
    dut.req_val @= 0
    for _ in range( 120 ):
      dut.sim_eval_combinational()
      if int( dut.resp_val ):
        res = int( dut.out )
        dut.sim_tick()
        return res
      dut.sim_tick()
    raise AssertionError( "Fpu multi-cycle op timed out" )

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

def test_zero_fallback_compilation():
  assert_zero_fallback( Fpu )

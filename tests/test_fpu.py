"""
========================================================================
tests/test_fpu.py
========================================================================
Unit tests for `FpuRTL` (IEEE-754 binary32 & binary64 single-cycle and
multi-cycle iterative FDIV/FSQRT operations, NaN-boxing, conversions).

Author : Moyang Wang (moyangwang@gmail.com)
"""

import math

from pymtl3 import DefaultPassGroup
from rv64gc_linux.rtl.defs import (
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
)
from rv64gc_linux.rtl.fpu import FpuRTL

from conftest import f32_to_nanbox, f64_to_u64, nanbox_to_f32, u64_to_f64


def _mk_fpu():
  dut = FpuRTL()
  dut.elaborate()
  dut.apply(DefaultPassGroup())
  dut.sim_reset()

  def run_op(op, dbl, a, b=0, c=0, rm=0):
    dut.req_val   @= 1
    dut.op        @= op
    dut.is_double @= dbl
    dut.rm        @= rm
    dut.a         @= a & 0xFFFFFFFFFFFFFFFF
    dut.b         @= b & 0xFFFFFFFFFFFFFFFF
    dut.c         @= c & 0xFFFFFFFFFFFFFFFF
    dut.sim_eval_combinational()
    if int(dut.resp_val):
      res = int(dut.out)
      dut.req_val @= 0
      dut.sim_tick()
      return res
    # Multi-cycle iterative op (FDIV / FSQRT)
    dut.sim_tick()
    dut.req_val @= 0
    for _ in range(120):
      dut.sim_eval_combinational()
      if int(dut.resp_val):
        res = int(dut.out)
        dut.sim_tick()
        return res
      dut.sim_tick()
    raise AssertionError("FpuRTL multi-cycle op timed out")

  return run_op


def test_fpu_binary64_ops():
  run = _mk_fpu()

  assert math.isclose(u64_to_f64(run(FPU_ADD, 1, f64_to_u64(1.5), f64_to_u64(2.25))), 3.75)
  assert math.isclose(u64_to_f64(run(FPU_SUB, 1, f64_to_u64(5.5), f64_to_u64(8.25))), -2.75)
  assert math.isclose(u64_to_f64(run(FPU_MUL, 1, f64_to_u64(-3.5), f64_to_u64(4.0))), -14.0)
  assert math.isclose(
      u64_to_f64(run(FPU_FMADD, 1, f64_to_u64(2.5), f64_to_u64(4.0), f64_to_u64(1.25))),
      11.25,
  )
  assert math.isclose(u64_to_f64(run(FPU_DIV, 1, f64_to_u64(22.0), f64_to_u64(7.0))), 22.0 / 7.0, rel_tol=1e-15)
  assert math.isclose(u64_to_f64(run(FPU_SQRT, 1, f64_to_u64(2.0))), math.sqrt(2.0), rel_tol=1e-15)

  # Comparisons, min/max, sign injection, classify
  assert run(FPU_FEQ, 1, f64_to_u64(3.0), f64_to_u64(3.0)) == 1
  assert run(FPU_FLT, 1, f64_to_u64(2.0), f64_to_u64(3.0)) == 1
  assert run(FPU_FLE, 1, f64_to_u64(3.0), f64_to_u64(3.0)) == 1
  assert u64_to_f64(run(FPU_MIN, 1, f64_to_u64(-2.0), f64_to_u64(5.0))) == -2.0
  assert u64_to_f64(run(FPU_MAX, 1, f64_to_u64(-2.0), f64_to_u64(5.0))) == 5.0
  assert u64_to_f64(run(FPU_SGNJ,  1, f64_to_u64(3.0), f64_to_u64(-1.0))) == -3.0
  assert u64_to_f64(run(FPU_SGNJN, 1, f64_to_u64(3.0), f64_to_u64(-1.0))) == 3.0
  assert u64_to_f64(run(FPU_SGNJX, 1, f64_to_u64(-3.0), f64_to_u64(-1.0))) == 3.0
  assert run(FPU_FCLASS, 1, f64_to_u64(1.0)) == (1 << 6)  # +normal

  # Integer <-> Double conversions
  assert run(FPU_CVT_L_F, 1, f64_to_u64(-42.0)) == (-42) & 0xFFFFFFFFFFFFFFFF
  assert run(FPU_CVT_W_F, 1, f64_to_u64(-7.0)) == (-7) & 0xFFFFFFFFFFFFFFFF
  assert u64_to_f64(run(FPU_CVT_F_L, 1, (-123456789) & 0xFFFFFFFFFFFFFFFF)) == -123456789.0


def test_fpu_binary32_nanboxing_and_conversions():
  run = _mk_fpu()

  # Single-precision add, div, sqrt with proper NaN-boxing
  r_add = run(FPU_ADD, 0, f32_to_nanbox(1.25), f32_to_nanbox(2.5))
  assert math.isclose(nanbox_to_f32(r_add), 3.75, rel_tol=1e-6)

  r_div = run(FPU_DIV, 0, f32_to_nanbox(10.0), f32_to_nanbox(4.0))
  assert math.isclose(nanbox_to_f32(r_div), 2.5, rel_tol=1e-6)

  r_sqrt = run(FPU_SQRT, 0, f32_to_nanbox(9.0))
  assert math.isclose(nanbox_to_f32(r_sqrt), 3.0, rel_tol=1e-6)

  # Unboxed binary32 operand must be treated as canonical qNaN
  unboxed = 0x000000003F800000  # upper 32 bits != 0xFFFFFFFF
  assert run(FPU_ADD, 0, unboxed, f32_to_nanbox(1.0)) == CANONICAL_QNAN_F32

  # FCVT.S.D and FCVT.D.S
  f32_pi = run(FPU_CVT_S_D, 0, f64_to_u64(3.14159265))
  assert math.isclose(nanbox_to_f32(f32_pi), 3.1415927, rel_tol=1e-6)
  f64_back = run(FPU_CVT_D_S, 1, f32_to_nanbox(2.5))
  assert u64_to_f64(f64_back) == 2.5


def test_fpu_fma_cancellation_and_rdn_zero_sign():
  """Regression tests for FMA catastrophic cancellation normalization and
  IEEE-754 RDN (round toward -infinity) sign-of-zero semantics."""
  run = _mk_fpu()

  # 1. Catastrophic cancellation where product - c cancels the upper 64 bits
  #    and leaves bit 42 (or bits 63..43) of res_lo set:
  #    (1 + 2^-20) * (1 - 2^-20) + (-1.0) = -2^-40
  a = f64_to_u64(1.0 + 2.0**-20)
  b = f64_to_u64(1.0 - 2.0**-20)
  c = f64_to_u64(-1.0)
  res = u64_to_f64(run(FPU_FMADD, 1, a, b, c))
  assert res == -(2.0**-40), f"Expected -2^-40, got {res!r}"

  # Deeper cancellation: (1 + 2^-30) * (1 + 2^-31) + (-1 - 2^-30 - 2^-31) = 2^-61
  # (product low bits have bit 42+ non-zero while hi cancels completely)
  a2 = f64_to_u64(1.0 + 2.0**-30)
  b2 = f64_to_u64(1.0 + 2.0**-31)
  c2 = f64_to_u64(-(1.0 + 2.0**-30 + 2.0**-31))
  res2 = u64_to_f64(run(FPU_FMADD, 1, a2, b2, c2))
  assert res2 == 2.0**-61, f"Expected 2^-61, got {res2!r}"

  # Even deeper: (1 + 2^-32) * (1 + 2^-32) + (-1 - 2^-31) = 2^-64
  # In 106-bit product layout (bit 104 = 1.0), 2^-64 lands at bit 40 (< 42),
  # and (1 + 2^-31) * (1 + 2^-31) + (-1 - 2^-30) = 2^-62 lands right at bit 42!
  a3 = f64_to_u64(1.0 + 2.0**-31)
  b3 = f64_to_u64(1.0 + 2.0**-31)
  c3 = f64_to_u64(-(1.0 + 2.0**-30))
  res3 = u64_to_f64(run(FPU_FMADD, 1, a3, b3, c3))
  assert res3 == 2.0**-62, f"Expected 2^-62, got {res3!r}"

  # 2. IEEE-754 RDN (rm=2) exact-zero sign must be -0.0; RNE (rm=0) must be +0.0
  pos_zero = 0x0000000000000000
  neg_zero = 0x8000000000000000
  assert run(FPU_ADD, 1, pos_zero, neg_zero, rm=0) == pos_zero
  assert run(FPU_ADD, 1, pos_zero, neg_zero, rm=2) == neg_zero
  assert run(FPU_SUB, 1, f64_to_u64(3.5), f64_to_u64(3.5), rm=0) == pos_zero
  assert run(FPU_SUB, 1, f64_to_u64(3.5), f64_to_u64(3.5), rm=2) == neg_zero
  assert run(FPU_FMADD, 1, f64_to_u64(2.0), f64_to_u64(3.0), f64_to_u64(-6.0), rm=0) == pos_zero
  assert run(FPU_FMADD, 1, f64_to_u64(2.0), f64_to_u64(3.0), f64_to_u64(-6.0), rm=2) == neg_zero

  # Binary32 RDN exact zero must be NaN-boxed -0.0
  f32_neg_zero = 0xFFFFFFFF80000000
  f32_pos_zero = 0xFFFFFFFF00000000
  assert run(FPU_SUB, 0, f32_to_nanbox(4.25), f32_to_nanbox(4.25), rm=0) == f32_pos_zero
  assert run(FPU_SUB, 0, f32_to_nanbox(4.25), f32_to_nanbox(4.25), rm=2) == f32_neg_zero

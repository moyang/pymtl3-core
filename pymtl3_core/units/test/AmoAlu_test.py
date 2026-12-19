"""
==========================================================================
AmoAlu_test.py
==========================================================================
Co-located unit tests for `AmoAlu` covering all 9 RV64A AMO operations
in both 32-bit and 64-bit modes plus zero-fallback compilation.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import (
  AMO_ADD,
  AMO_AND,
  AMO_MAX,
  AMO_MAXU,
  AMO_MIN,
  AMO_MINU,
  AMO_OR,
  AMO_SWAP,
  AMO_XOR,
)
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.AmoAlu import AmoAlu

M64 = 0xFFFFFFFFFFFFFFFF

def test_amo_alu_64_and_32_bit():
  dut = AmoAlu()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )

  def ev( op, is_w32, old_v, src_v ):
    dut.amo_op  @= op
    dut.is_w32  @= is_w32
    dut.old_val @= old_v & M64
    dut.src_val @= src_v & M64
    dut.sim_eval_combinational()
    return int( dut.new_val )

  # 64-bit operations
  assert ev( AMO_SWAP, 0, 10, 99 )                == 99
  assert ev( AMO_ADD,  0, 10, 32 )                == 42
  assert ev( AMO_XOR,  0, 0xF0F0, 0x0FF0 )        == 0xFF00
  assert ev( AMO_AND,  0, 0xF0F0, 0x0FF0 )        == 0x00F0
  assert ev( AMO_OR,   0, 0xF000, 0x000F )        == 0xF00F
  assert ev( AMO_MIN,  0, ( -5 ) & M64, 3 )       == ( -5 ) & M64
  assert ev( AMO_MAX,  0, ( -5 ) & M64, 3 )       == 3
  assert ev( AMO_MINU, 0, ( -5 ) & M64, 3 )       == 3
  assert ev( AMO_MAXU, 0, ( -5 ) & M64, 3 )       == ( -5 ) & M64

  # 32-bit operations (zero-extended lower 32 bits for 4B store)
  assert ev( AMO_ADD,  1, 0x7FFFFFFF, 1 )         == 0x80000000
  assert ev( AMO_MIN,  1, 0xFFFFFFFB, 3 )         == 0xFFFFFFFB
  assert ev( AMO_MAX,  1, 0xFFFFFFFB, 3 )         == 3
  assert ev( AMO_MINU, 1, 0xFFFFFFFB, 3 )         == 3
  assert ev( AMO_MAXU, 1, 0xFFFFFFFB, 3 )         == 0xFFFFFFFB

def test_zero_fallback_compilation():
  assert_zero_fallback( AmoAlu )

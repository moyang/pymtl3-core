"""
==========================================================================
IntAluMulDiv_test.py
==========================================================================
Co-located unit tests for `IntAluMulDiv` covering RV64I (64-bit and
32-bit *W), RV64M multiply/divide/remainder edge cases, and zero-fallback
compilation under `sim_cpp` and `sim_rust`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import (
  ALU_ADD,
  ALU_ADDW,
  ALU_AND,
  ALU_DIV,
  ALU_DIVU,
  ALU_DIVUW,
  ALU_DIVW,
  ALU_MUL,
  ALU_MULH,
  ALU_MULHSU,
  ALU_MULHU,
  ALU_MULW,
  ALU_OR,
  ALU_PASS_B,
  ALU_REM,
  ALU_REMU,
  ALU_REMUW,
  ALU_REMW,
  ALU_SLL,
  ALU_SLLW,
  ALU_SLT,
  ALU_SLTU,
  ALU_SRA,
  ALU_SRAW,
  ALU_SRL,
  ALU_SRLW,
  ALU_SUB,
  ALU_SUBW,
  ALU_XOR,
)
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.IntAluMulDiv import IntAluMulDiv

#-------------------------------------------------------------------------
# Helper
#-------------------------------------------------------------------------

def _mk_alu():
  dut = IntAluMulDiv()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )

  def eval_op( op, a, b ):
    dut.op @= op
    dut.a  @= a & 0xFFFFFFFFFFFFFFFF
    dut.b  @= b & 0xFFFFFFFFFFFFFFFF
    dut.sim_eval_combinational()
    return int( dut.out )

  return eval_op

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_rv64i_alu_and_word_ops():
  ev  = _mk_alu()
  m64 = 0xFFFFFFFFFFFFFFFF

  assert ev( ALU_ADD,  10, 32 )              == 42
  assert ev( ALU_SUB,  10, 15 )              == ( -5 ) & m64
  assert ev( ALU_SLL,  1, 63 )               == ( 1 << 63 )
  assert ev( ALU_SRL,  1 << 63, 63 )         == 1
  assert ev( ALU_SRA,  ( -16 ) & m64, 2 )    == ( -4 ) & m64
  assert ev( ALU_SRA,  ( -1 ) & m64, 0 )     == m64
  assert ev( ALU_SLT,  ( -5 ) & m64, 3 )     == 1
  assert ev( ALU_SLT,  3, ( -5 ) & m64 )     == 0
  assert ev( ALU_SLTU, ( -5 ) & m64, 3 )     == 0
  assert ev( ALU_SLTU, 3, ( -5 ) & m64 )     == 1
  assert ev( ALU_XOR,  0xF0F0, 0x0FF0 )      == 0xFF00
  assert ev( ALU_OR,   0xF000, 0x000F )      == 0xF00F
  assert ev( ALU_AND,  0xF0F0, 0x0FF0 )      == 0x00F0
  assert ev( ALU_PASS_B, 123, 0xDEADBEEF )   == 0xDEADBEEF

  assert ev( ALU_ADDW, 0x7FFFFFFF, 1 )            == 0xFFFFFFFF80000000
  assert ev( ALU_SUBW, 0, 1 )                     == m64
  assert ev( ALU_SLLW, 1, 31 )                    == 0xFFFFFFFF80000000
  assert ev( ALU_SRLW, 0xFFFFFFFF80000000, 1 )    == 0x40000000
  assert ev( ALU_SRAW, 0x80000000, 4 )            == 0xFFFFFFFFF8000000

def test_rv64m_multiply_and_divide():
  ev  = _mk_alu()
  m64 = 0xFFFFFFFFFFFFFFFF

  a_s, b_s = -12345678901234567, 98765432109876543
  assert ev( ALU_MUL,  a_s, b_s ) == ( a_s * b_s ) & m64
  assert ev( ALU_MULH, a_s, b_s ) == ( ( a_s * b_s ) >> 64 ) & m64
  assert ev( ALU_MULH, -1, -1 )   == 0
  assert ev( ALU_MULH, -2, 3 )    == m64

  a_u, b_u = 0xFEDCBA9876543210, 0x0123456789ABCDEF
  assert ev( ALU_MULHU,  a_u, b_u ) == ( ( a_u * b_u ) >> 64 ) & m64
  assert ev( ALU_MULHSU, a_s, b_u ) == ( ( a_s * b_u ) >> 64 ) & m64
  assert ev( ALU_MULW,   0x40000, 0x2000 ) == 0xFFFFFFFF80000000

  assert ev( ALU_DIV,   ( -100 ) & m64, 7 ) == ( -14 ) & m64
  assert ev( ALU_REM,   ( -100 ) & m64, 7 ) == ( -2 ) & m64
  assert ev( ALU_DIVU,  1000, 13 )          == 76
  assert ev( ALU_REMU,  1000, 13 )          == 12
  assert ev( ALU_DIVW,  ( -100 ) & m64, 7 ) == ( -14 ) & m64
  assert ev( ALU_REMW,  ( -100 ) & m64, 7 ) == ( -2 ) & m64
  assert ev( ALU_DIVUW, 0x80000000, 2 )     == 0x40000000
  assert ev( ALU_REMUW, 0x80000003, 4 )     == 3

  # Division-by-zero & signed-overflow edge semantics
  assert ev( ALU_DIV,  123, 0 )                      == m64
  assert ev( ALU_DIVU, 123, 0 )                      == m64
  assert ev( ALU_REM,  123, 0 )                      == 123
  assert ev( ALU_REMU, 123, 0 )                      == 123
  assert ev( ALU_DIVW, 123, 0 )                      == m64
  assert ev( ALU_REMW, 0x80000005, 0 )               == 0xFFFFFFFF80000005
  assert ev( ALU_DIV,  0x8000000000000000, m64 )     == 0x8000000000000000
  assert ev( ALU_REM,  0x8000000000000000, m64 )     == 0
  assert ev( ALU_DIVW, 0x80000000, 0xFFFFFFFF )      == 0xFFFFFFFF80000000
  assert ev( ALU_REMW, 0x80000000, 0xFFFFFFFF )      == 0

def test_zero_fallback_compilation():
  assert_zero_fallback( IntAluMulDiv )

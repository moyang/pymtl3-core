"""
==========================================================================
RvcDecomp_test.py
==========================================================================
Co-located unit tests for `RvcDecomp` covering RV64C Quadrants 0, 1, 2,
reserved/illegal 16-bit encodings, and zero-fallback compilation.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.RvcDecomp import RvcDecomp

#-------------------------------------------------------------------------
# Helper
#-------------------------------------------------------------------------

def _mk_rvc():
  dut = RvcDecomp()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )

  def decomp( inst ):
    dut.inst_in @= inst & 0xFFFFFFFF
    dut.sim_eval_combinational()
    return int( dut.inst_out ), int( dut.is_compressed ), int( dut.illegal )

  return decomp

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_rvc_passthrough_and_quadrants():
  d = _mk_rvc()

  addi = 0x02A00093
  assert d( addi ) == ( addi, 0, 0 )

  # Q0: C.ADDI4SPN x8, x2, 4
  c_addi4spn = ( 0b000 << 13 ) | ( 1 << 6 ) | ( 0 << 2 ) | 0b00
  out, is_c, ill = d( c_addi4spn )
  assert ( is_c, ill ) == ( 1, 0 )
  assert out == ( ( 4 << 20 ) | ( 2 << 15 ) | ( 0 << 12 ) | ( 8 << 7 ) | 0x13 )

  # Q0: C.LD x9, 8(x8)
  c_ld = ( 0b011 << 13 ) | ( 1 << 10 ) | ( 0 << 7 ) | ( 1 << 2 ) | 0b00
  out, is_c, ill = d( c_ld )
  assert ( is_c, ill ) == ( 1, 0 )
  assert out == ( ( 8 << 20 ) | ( 8 << 15 ) | ( 3 << 12 ) | ( 9 << 7 ) | 0x03 )

  # Q1: C.LI x10, 5
  c_li = ( 0b010 << 13 ) | ( 10 << 7 ) | ( 5 << 2 ) | 0b01
  out, is_c, ill = d( c_li )
  assert ( is_c, ill ) == ( 1, 0 )
  assert out == (
    ( 5 << 20 ) | ( 0 << 15 ) | ( 0 << 12 ) | ( 10 << 7 ) | 0x13
  )

  # Q1: C.ADDIW x10, -1
  c_addiw = ( 0b001 << 13 ) | ( 1 << 12 ) | ( 10 << 7 ) | ( 0x1F << 2 ) | 0b01
  out, is_c, ill = d( c_addiw )
  assert ( is_c, ill ) == ( 1, 0 )
  assert out == (
    ( 0xFFF << 20 ) | ( 10 << 15 ) | ( 0 << 12 ) | ( 10 << 7 ) | 0x1B
  )

  # Q2: C.JR x1 / C.EBREAK / C.ADD x10, x11
  out, is_c, ill = d( 0x8082 )
  assert ( is_c, ill ) == ( 1, 0 )
  assert out == ( ( 1 << 15 ) | 0x67 )

  assert d( 0x9002 ) == ( 0x00100073, 1, 0 )

  c_add = ( 0b100 << 13 ) | ( 1 << 12 ) | ( 10 << 7 ) | ( 11 << 2 ) | 0b10
  out, is_c, ill = d( c_add )
  assert ( is_c, ill ) == ( 1, 0 )
  assert out == (
    ( 11 << 20 ) | ( 10 << 15 ) | ( 0 << 12 ) | ( 10 << 7 ) | 0x33
  )

def test_rvc_illegal_encodings():
  d = _mk_rvc()

  assert d( 0x0000 )[ 2 ] == 1
  assert d( ( 0b001 << 13 ) | ( 0 << 7 ) | ( 1 << 2 ) | 0b01 )[ 2 ] == 1
  assert d( ( 0b011 << 13 ) | ( 10 << 7 ) | 0b01 )[ 2 ] == 1
  assert d( ( 0b010 << 13 ) | ( 0 << 7 ) | ( 1 << 2 ) | 0b10 )[ 2 ] == 1
  assert d( ( 0b011 << 13 ) | ( 0 << 7 ) | ( 1 << 2 ) | 0b10 )[ 2 ] == 1
  assert d( ( 0b100 << 13 ) | 0b10 )[ 2 ] == 1

def test_zero_fallback_compilation():
  assert_zero_fallback( RvcDecomp )

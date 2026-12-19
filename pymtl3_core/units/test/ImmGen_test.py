"""
==========================================================================
ImmGen_test.py
==========================================================================
Co-located unit tests for `ImmGen` covering I, S, B, U, and J signed
64-bit immediate extraction and zero-fallback compilation.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import struct

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import assemble
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.ImmGen import ImmGen

M64 = 0xFFFFFFFFFFFFFFFF

def _asm32( line: str ) -> int:
  return struct.unpack( "<I", assemble( line ).get_sections()[ 0 ].data )[ 0 ]

def test_imm_gen_all_formats():
  dut = ImmGen()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )

  def ev( word ):
    dut.inst @= word
    dut.sim_eval_combinational()
    return (
      int( dut.imm_i ), int( dut.imm_s ), int( dut.imm_b ),
      int( dut.imm_u ), int( dut.imm_j ),
    )

  assert ev( _asm32( "addi x1, x2, -17" ) )[ 0 ]     == ( -17 ) & M64
  assert ev( _asm32( "sd x3, -24(x1)" ) )[ 1 ]       == ( -24 ) & M64
  assert ev( _asm32( "bne x1, x2, -32" ) )[ 2 ]      == ( -32 ) & M64
  assert ev( _asm32( "lui x1, 0x80001" ) )[ 3 ]      == 0xFFFFFFFF80001000
  assert ev( _asm32( "jal x1, -128" ) )[ 4 ]         == ( -128 ) & M64
  assert ev( _asm32( "jal x1, 256" ) )[ 4 ]          == 256

def test_zero_fallback_compilation():
  assert_zero_fallback( ImmGen )

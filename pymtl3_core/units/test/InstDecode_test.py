"""
==========================================================================
InstDecode_test.py
==========================================================================
Co-located unit tests for `InstDecode` covering RV64IMAFD, Zicsr,
Zifencei, BTB call/ret classification, lazy `mstatus.FS` FP trapping,
invalid `fcvt.s.d`/`fcvt.d.s` rs2 checks, and zero-fallback compilation.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import struct

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import (
  ALU_ADD,
  ALU_MUL,
  AMO_ADD,
  BTB_CALL,
  BTB_COND,
  BTB_RET,
  FPU_CVT_D_S,
  FPU_CVT_S_D,
  FPU_FMADD,
  assemble,
)
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.InstDecode import InstDecode

def _asm32( line: str ) -> int:
  return struct.unpack( "<I", assemble( line ).get_sections()[ 0 ].data )[ 0 ]

def _mk_dec():
  dut = InstDecode()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )

  def dec( word, rvc_ill=0, fs_on=1, frm=0 ):
    dut.inst        @= word
    dut.rvc_illegal @= rvc_ill
    dut.fs_on       @= fs_on
    dut.frm         @= frm
    dut.sim_eval_combinational()
    return dut

  return dec

def test_decode_integer_branch_mem_amo():
  d = _mk_dec()

  dut = d( _asm32( "mul x9, x7, x8" ) )
  assert int( dut.illegal ) == 0 and int( dut.is_serial ) == 0
  assert int( dut.alu_op ) == ALU_MUL
  assert ( int( dut.rd ), int( dut.rs1 ), int( dut.rs2 ) ) == ( 9, 7, 8 )
  assert ( int( dut.we_x ), int( dut.use_rs1_x ), int( dut.use_rs2_x ) ) == (
    1, 1, 1,
  )

  dut = d( _asm32( "ld x5, 16(x1)" ) )
  assert int( dut.is_load ) == 1 and int( dut.mem_size ) == 8
  assert int( dut.imm ) == 16 and int( dut.alu_op ) == ALU_ADD

  dut = d( _asm32( "jal x1, 64" ) )
  assert int( dut.is_jal ) == 1 and int( dut.br_type ) == BTB_CALL

  dut = d( _asm32( "ret" ) )
  assert int( dut.is_jalr ) == 1 and int( dut.br_type ) == BTB_RET

  dut = d( _asm32( "bne x3, x0, -32" ) )
  assert int( dut.is_br ) == 1 and int( dut.br_type ) == BTB_COND

  dut = d( _asm32( "amoadd.w x4, x5, (x1)" ) )
  assert int( dut.is_amo ) == 1 and int( dut.amo_op ) == AMO_ADD
  assert int( dut.is_w32 ) == 1 and int( dut.is_serial ) == 1

  dut = d( _asm32( "fence.i" ) )
  assert int( dut.is_fence_i ) == 1 and int( dut.is_serial ) == 1

  dut = d( _asm32( "csrw proc2mngr, x1" ) )
  assert int( dut.is_system ) == 1 and int( dut.is_serial ) == 1

def test_decode_fp_fs_off_and_invalid_rs2():
  d = _mk_dec()

  fma = _asm32( "fmadd.d f4, f1, f2, f3" )
  dut = d( fma, fs_on=1, frm=0 )
  assert int( dut.illegal ) == 0 and int( dut.is_fpu ) == 1
  assert int( dut.fpu_op ) == FPU_FMADD and int( dut.fpu_dbl ) == 1
  assert (
    int( dut.use_rs1_f ), int( dut.use_rs2_f ), int( dut.use_rs3_f ),
  ) == ( 1, 1, 1 )

  # Lazy FP trapping: fs_on=0 must flag illegal
  dut = d( fma, fs_on=0, frm=0 )
  assert int( dut.illegal ) == 1 and int( dut.is_serial ) == 1

  # Valid fcvt.s.d (rs2=1) and fcvt.d.s (rs2=0)
  dut = d( _asm32( "fcvt.s.d f1, f2" ), fs_on=1 )
  assert int( dut.illegal ) == 0 and int( dut.fpu_op ) == FPU_CVT_S_D
  dut = d( _asm32( "fcvt.d.s f1, f2" ), fs_on=1 )
  assert int( dut.illegal ) == 0 and int( dut.fpu_op ) == FPU_CVT_D_S

  # Invalid rs2=2 for fcvt.s.d must trap as illegal
  bad_cvt = (
    ( 0x20 << 25 ) | ( 2 << 20 ) | ( 2 << 15 ) |
    ( 7 << 12 ) | ( 1 << 7 ) | 0x53
  )
  dut = d( bad_cvt, fs_on=1 )
  assert int( dut.illegal ) == 1

  # Invalid dynamic rounding mode (frm=5) must trap as illegal
  dut = d( fma, fs_on=1, frm=5 )
  assert int( dut.illegal ) == 1

def test_zero_fallback_compilation():
  assert_zero_fallback( InstDecode )

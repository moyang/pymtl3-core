"""
==========================================================================
test_disasm.py
==========================================================================
Unit tests for `pymtl3_core.isa.disasm` (`disassemble_inst`,
`disassemble_inst_tiny`, `expand_rvc`) verifying RV64GC + Batten CSR
round-trip disassembly and strict 4-char ECE 4750 tiny mnemonics.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import struct

from pymtl3_core.isa import (
  assemble,
  disassemble_inst,
  disassemble_inst_tiny,
  expand_rvc,
)


def _asm_word( line: str ) -> int:
  img  = assemble( line )
  data = img.get_sections()[ 0 ].data
  if len( data ) == 2:
    return struct.unpack( "<H", data )[ 0 ]
  return struct.unpack( "<I", data )[ 0 ]


def test_disassemble_rv64gc_and_batten_csrs():
  cases = [
    ( "nop",                    "nop",                 "nop " ),
    ( "add x6, x5, x2",         "add x6, x5, x2",      "add " ),
    ( "addi x7, x2, 1",         "addi x7, x2, 1",      "addi" ),
    ( "ld x5, 0(x1)",           "ld x5, 0(x1)",        "ld  " ),
    ( "sd x5, 16(x1)",          "sd x5, 16(x1)",       "sd  " ),
    ( "mul x9, x7, x8",         "mul x9, x7, x8",      "mul " ),
    ( "divw x4, x5, x6",        "divw x4, x5, x6",     "divw" ),
    ( "bne x3, x0, -32",        "bne x3, x0, -32",     "bne " ),
    ( "csrr x1, mngr2proc",     "csrr x1, mngr2proc",  "csrr" ),
    ( "csrw proc2mngr, x11",    "csrw proc2mngr, x11", "csrw" ),
    ( "csrw stats_en, x1",      "csrw stats_en, x1",   "csrw" ),
    ( "amoadd.d x4, x5, (x1)",  "amoadd.d x4, x5, (x1)", "amo+" ),
    ( "fdiv.d f3, f1, f2",      "fdiv.d f3, f1, f2",   "fdiv" ),
    ( "fmadd.d f4, f1, f2, f3", "fmadd.d f4, f1, f2, f3", "fma " ),
    ( "fence.i",                "fence.i",             "fnci" ),
    ( "mret",                   "mret",                "mret" ),
  ]
  for asm_s, exp_full, exp_tiny in cases:
    w = _asm_word( asm_s )
    assert disassemble_inst( w )      == exp_full
    assert disassemble_inst_tiny( w ) == exp_tiny
    assert len( disassemble_inst_tiny( w ) ) == 4


def test_disassemble_rvc_expansion():
  w_addi = _asm_word( "c.addi x8, 5" )
  assert ( w_addi & 0x3 ) != 0x3
  assert ( expand_rvc( w_addi ) & 0x3 ) == 0x3
  assert disassemble_inst( w_addi )      == "addi x8, x8, 5"
  assert disassemble_inst_tiny( w_addi ) == "addi"

  w_ld = _asm_word( "c.ld x9, 8(x8)" )
  assert disassemble_inst( w_ld )      == "ld x9, 8(x8)"
  assert disassemble_inst_tiny( w_ld ) == "ld  "

  assert disassemble_inst( 0 )      == "ill"
  assert disassemble_inst_tiny( 0 ) == "ill!"

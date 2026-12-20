"""
==========================================================================
inst_alu.py
==========================================================================
Batten-style RV64I ALU instruction tests (register-register, 32-bit *W,
immediate, shift, `lui`, `auipc`, dependency chains, register aliasing,
`x0` invariants, and 64-bit corner values).

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

import random

from ..inst_utils import (
  gen_imm_src_eq_dest_test,
  gen_imm_value_test,
  gen_rr_all_same_test,
  gen_rr_dest_dep_test,
  gen_rr_src0_dep_test,
  gen_rr_src0_eq_dest_test,
  gen_rr_src0_eq_src1_test,
  gen_rr_src1_dep_test,
  gen_rr_src1_eq_dest_test,
  gen_rr_value_test,
  gen_rr_x0_dest_test,
)

def _sext32( val: int ) -> int:
  v = val & 0xFFFFFFFF
  if v & 0x80000000:
    return ( v | 0xFFFFFFFF00000000 ) & 0xFFFFFFFFFFFFFFFF
  return v

def _s64( val: int ) -> int:
  v = val & 0xFFFFFFFFFFFFFFFF
  return v - ( 1 << 64 ) if ( v & ( 1 << 63 ) ) else v

def _s32( val: int ) -> int:
  v = val & 0xFFFFFFFF
  return v - ( 1 << 32 ) if ( v & ( 1 << 31 ) ) else v

#-------------------------------------------------------------------------
# gen_add_deps_test
#-------------------------------------------------------------------------

def gen_add_deps_test():
  return [
    gen_rr_dest_dep_test( 4, "add", 1,  1,  2 ),
    gen_rr_dest_dep_test( 2, "add", 2,  1,  3 ),
    gen_rr_dest_dep_test( 1, "add", 3,  1,  4 ),
    gen_rr_dest_dep_test( 0, "add", 4,  1,  5 ),
    gen_rr_src0_dep_test( 2, "add", 7,  1,  8 ),
    gen_rr_src0_dep_test( 0, "add", 12, 1, 13 ),
    gen_rr_src1_dep_test( 2, "add", 1, 13, 14 ),
    gen_rr_src1_dep_test( 0, "add", 1, 18, 19 ),
  ]

#-------------------------------------------------------------------------
# gen_rv64i_rr_test
#-------------------------------------------------------------------------

def gen_rv64i_rr_test():
  m64 = 0xFFFFFFFFFFFFFFFF
  t   = gen_rr_value_test
  return [
    t( "add",  0x7fffffff00000001, 0x0000000100000002, 0x8000000000000003 ),
    t( "sub",  0x0000000000000005, 0x0000000000000009, ( -4 ) & m64 ),
    t( "sll",  0x0000000000000001, 40,                 0x0000010000000000 ),
    t( "slt",  ( -5 ) & m64,       3,                  1 ),
    t( "sltu", ( -5 ) & m64,       3,                  0 ),
    t( "xor",  0xaa55aa55aa55aa55, 0x0f0f0f0f0f0f0f0f, 0xa55aa55aa55aa55a ),
    t( "srl",  0x8000000000000000, 63,                 1 ),
    t( "sra",  0x8000000000000000, 63,                 m64 ),
    t( "or",   0xf000000000000001, 0x0f00000000000010, 0xff00000000000011 ),
    t( "and",  0xf0f0f0f0f0f0f0f0, 0x3c3c3c3c3c3c3c3c, 0x3030303030303030 ),
    # 32-bit *W ops sign-extend bit 31 to 64 bits
    t( "addw", 0x000000007fffffff, 1,                  0xffffffff80000000 ),
    t( "subw", 0x0000000000000000, 1,                  m64 ),
    t( "sllw", 0x0000000000000001, 31,                 0xffffffff80000000 ),
    t( "srlw", 0xffffffff80000000, 1,                  0x0000000040000000 ),
    t( "sraw", 0x0000000080000000, 1,                  0xffffffffc0000000 ),
  ]

#-------------------------------------------------------------------------
# gen_rv64i_imm_test
#-------------------------------------------------------------------------

def gen_rv64i_imm_test():
  m64 = 0xFFFFFFFFFFFFFFFF
  return [
    gen_imm_value_test( "addi",  0x100,              -1,  0xff ),
    gen_imm_value_test( "addiw", 0x7fffffff,          1,  0xffffffff80000000 ),
    gen_imm_value_test( "slti",  ( -10 ) & m64,      -5,  1 ),
    gen_imm_value_test( "sltiu", 5,                  10,  1 ),
    gen_imm_value_test( "xori",  0x55,              -1,   ( ~0x55 ) & m64 ),
    gen_imm_value_test( "ori",   0x100,            0x5a,  0x15a ),
    gen_imm_value_test( "andi",  0xfff,            0x0f,  0x0f ),
    gen_imm_value_test( "slli",  1,                  48,  0x0001000000000000 ),
    gen_imm_value_test( "srli",  0x8000000000000000, 60,  0x8 ),
    gen_imm_value_test( "srai",  0x8000000000000000, 60,  0xfffffffffffffff8 ),
    gen_imm_value_test( "slliw", 1,                  31,  0xffffffff80000000 ),
    gen_imm_value_test( "srliw", 0xffffffff80000000, 31,  1 ),
    gen_imm_value_test( "sraiw", 0x0000000080000000, 31,  m64 ),
    """
      lui   x1, 0x80001
      csrw  proc2mngr, x1 > 0xffffffff80001000
      auipc x2, 0
      auipc x3, 0
      sub   x4, x3, x2
      csrw  proc2mngr, x4 > 4
    """,
  ]

#-------------------------------------------------------------------------
# gen_reg_spec_and_x0_test
#-------------------------------------------------------------------------
# Classic Batten register-specifier aliasing tests (src0==src1, src0==dst,
# src1==dst, src0==src1==dst), hardwired x0 bypass-suppression tests, and
# high register indices (x30/x31).

def gen_reg_spec_and_x0_test():
  m64 = 0xFFFFFFFFFFFFFFFF
  return [
    gen_rr_src0_eq_src1_test( "add",  0x1122334455667788, 0x22446688aaccef10 ),
    gen_rr_src0_eq_src1_test( "sub",  0xdeadbeefcafebabe, 0 ),
    gen_rr_src0_eq_src1_test( "xor",  0x123456789abcdef0, 0 ),
    gen_rr_src0_eq_src1_test( "and",  0x0f0f0f0f0f0f0f0f, 0x0f0f0f0f0f0f0f0f ),
    gen_rr_src0_eq_dest_test( "add",  0x100, 0x234, 0x334 ),
    gen_rr_src0_eq_dest_test( "sub",  0x100, 0x234, ( -0x134 ) & m64 ),
    gen_rr_src1_eq_dest_test( "add",  0x500, 0x025, 0x525 ),
    gen_rr_src1_eq_dest_test( "sub",  0x500, 0x025, 0x4db ),
    gen_rr_all_same_test    ( "add",  0x0000000100000002, 0x0000000200000004 ),
    gen_rr_all_same_test    ( "addw", 0x0000000040000000, 0xffffffff80000000 ),
    gen_imm_src_eq_dest_test( "addi",  0x1000, -1, 0x0fff ),
    gen_imm_src_eq_dest_test( "addiw", 0x7fffffff, 1, 0xffffffff80000000 ),
    gen_imm_src_eq_dest_test( "slli",  0x123, 8, 0x12300 ),
    # Writing to x0 must never forward non-zero values to back-to-back ops
    gen_rr_x0_dest_test( "add", 0xdeadbeef, 0xcafebabe ),
    gen_rr_x0_dest_test( "or",  0xffffffffffffffff, 1 ),
    """
      # Back-to-back x0 writes from lui / auipc / addi must stay 0
      lui   x0, 0x12345
      add   x5, x0, x0
      auipc x0, 1
      addi  x6, x0, 7
      addi  x0, x6, 99
      add   x7, x0, x6
      csrw  proc2mngr, x5 > 0
      csrw  proc2mngr, x7 > 7

      # High register indices (x29..x31) back-to-back forwarding chain
      csrr  x30, mngr2proc < 0x1000000000000005
      csrr  x31, mngr2proc < 0x2000000000000003
      add   x29, x30, x31
      sub   x31, x29, x30
      xor   x30, x29, x31
      csrw  proc2mngr, x29 > 0x3000000000000008
      csrw  proc2mngr, x31 > 0x2000000000000003
      csrw  proc2mngr, x30 > 0x100000000000000b
    """,
  ]

#-------------------------------------------------------------------------
# gen_shift_and_word_edge_test
#-------------------------------------------------------------------------
# Tests 6-bit vs 5-bit shift-amount masking, zero shifts, upper-32-bit
# garbage masking in `*W` ops, and signed/unsigned 64-bit comparison
# boundary cases (INT64_MIN, INT64_MAX, UINT64_MAX).

def gen_shift_and_word_edge_test():
  m64  = 0xFFFFFFFFFFFFFFFF
  smin = 0x8000000000000000
  smax = 0x7FFFFFFFFFFFFFFF
  t    = gen_rr_value_test
  return [
    # Shift masking: 64-bit uses low 6 bits; 32-bit *W uses low 5 bits
    t( "sll",  0x123456789abcdef0, 0,   0x123456789abcdef0 ),
    t( "sll",  0x123456789abcdef0, 64,  0x123456789abcdef0 ),
    t( "sll",  0x0000000000000001, 65,  2 ),
    t( "srl",  smin,               64,  smin ),
    t( "srl",  smin,               127, 1 ),
    t( "sra",  smin,               127, m64 ),
    t( "sra",  smax,               63,  0 ),
    t( "sllw", 0xdeadbeef00000001, 32,  1 ),
    t( "sllw", 0xdeadbeef00000001, 63,  0xffffffff80000000 ),
    t( "srlw", 0xdeadbeef80000000, 33,  0x0000000040000000 ),
    t( "sraw", 0x1234567880000000, 63,  m64 ),
    t( "sraw", 0xffffffff7fffffff, 31,  0 ),
    # Upper 32 bits ignored by addw / subw / addiw / s*iw
    t( "addw", 0x1234567800000005, 0xdeadbeef00000007, 12 ),
    t( "subw", 0x5555555500000000, 0xaaaaaaaa00000001, m64 ),
    gen_imm_value_test( "addiw", 0xdeadbeef7fffffff, 1, 0xffffffff80000000 ),
    gen_imm_value_test( "slliw", 0xdeadbeef00000001, 0, 1 ),
    gen_imm_value_test( "srliw", 0xffffffff80000000, 0, 0xffffffff80000000 ),
    gen_imm_value_test( "sraiw", 0x0000000080000000, 0, 0xffffffff80000000 ),
    # Signed vs unsigned 64-bit comparison extremes
    t( "slt",  smin, smax, 1 ),
    t( "slt",  smax, smin, 0 ),
    t( "slt",  smin, smin, 0 ),
    t( "slt",  m64,  0,    1 ),
    t( "sltu", smin, smax, 0 ),
    t( "sltu", smax, smin, 1 ),
    t( "sltu", 0,    m64,  1 ),
    t( "sltu", m64,  m64,  0 ),
    gen_imm_value_test( "slti",  smin, -2048, 1 ),
    gen_imm_value_test( "slti",  smax,  2047, 0 ),
    gen_imm_value_test( "sltiu", 0,    -1,    1 ),
    gen_imm_value_test( "sltiu", m64,  -1,    0 ),
  ]

#-------------------------------------------------------------------------
# gen_random_alu_test
#-------------------------------------------------------------------------
# Deterministic pseudo-random coverage across all 15 RV64I register-
# register ALU ops using 64-bit `mngr2proc`/`proc2mngr` streams.

def gen_random_alu_test():
  rng = random.Random( 0xdeadbeef )
  m64 = 0xFFFFFFFFFFFFFFFF
  ops = [
    ( "add",  lambda a, b: ( a + b ) & m64 ),
    ( "sub",  lambda a, b: ( a - b ) & m64 ),
    ( "sll",  lambda a, b: ( a << ( b & 63 ) ) & m64 ),
    ( "slt",  lambda a, b: 1 if _s64( a ) < _s64( b ) else 0 ),
    ( "sltu", lambda a, b: 1 if a < b else 0 ),
    ( "xor",  lambda a, b: a ^ b ),
    ( "srl",  lambda a, b: a >> ( b & 63 ) ),
    ( "sra",  lambda a, b: ( _s64( a ) >> ( b & 63 ) ) & m64 ),
    ( "or",   lambda a, b: a | b ),
    ( "and",  lambda a, b: a & b ),
    ( "addw", lambda a, b: _sext32( a + b ) ),
    ( "subw", lambda a, b: _sext32( a - b ) ),
    ( "sllw", lambda a, b: _sext32( ( a & 0xFFFFFFFF ) << ( b & 31 ) ) ),
    ( "srlw", lambda a, b: _sext32( ( a & 0xFFFFFFFF ) >> ( b & 31 ) ) ),
    ( "sraw", lambda a, b: _sext32( _s32( a ) >> ( b & 31 ) ) ),
  ]
  asm = []
  for _ in range( 4 ):
    for mnem, fn in ops:
      a = rng.getrandbits( 64 )
      b = rng.getrandbits( 64 )
      asm.append( gen_rr_value_test( mnem, a, b, fn( a, b ) ) )
  return asm

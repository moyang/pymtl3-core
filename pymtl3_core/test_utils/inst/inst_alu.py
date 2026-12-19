"""
==========================================================================
inst_alu.py
==========================================================================
Batten-style RV64I ALU instruction tests (register-register, 32-bit *W,
immediate, shift, `lui`, `auipc`, dependency chains, and 64-bit corner
values).

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import random

from ..inst_utils import (
  gen_imm_value_test,
  gen_rr_dest_dep_test,
  gen_rr_src0_dep_test,
  gen_rr_src1_dep_test,
  gen_rr_value_test,
)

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
# gen_random_alu_test
#-------------------------------------------------------------------------

def gen_random_alu_test():
  rng = random.Random( 0xdeadbeef )
  m64 = 0xFFFFFFFFFFFFFFFF
  asm = []
  for _ in range( 20 ):
    a = rng.getrandbits( 64 )
    b = rng.getrandbits( 64 )
    asm.append( gen_rr_value_test( "add", a, b, ( a + b ) & m64 ) )
    asm.append( gen_rr_value_test( "xor", a, b, a ^ b ) )
  return asm

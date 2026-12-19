"""
==========================================================================
inst_muldiv.py
==========================================================================
Batten-style RV64M multiply/divide/remainder tests (64-bit, 32-bit *W,
high-half products, divide-by-zero, and signed overflow corner cases).

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from ..inst_utils import gen_rr_value_test

#-------------------------------------------------------------------------
# gen_mul_test
#-------------------------------------------------------------------------

def gen_mul_test():
  m64 = 0xFFFFFFFFFFFFFFFF
  t   = gen_rr_value_test
  return [
    t( "mul",    7,                  6,            42 ),
    t( "mul",    ( -7 ) & m64,       6,            ( -42 ) & m64 ),
    t( "mulh",   ( -1 ) & m64,       ( -1 ) & m64, 0 ),
    t( "mulhu",  ( -1 ) & m64,       ( -1 ) & m64, ( -2 ) & m64 ),
    t( "mulhsu", ( -1 ) & m64,       2,            ( -1 ) & m64 ),
    t( "mulw",   0x0000000080000000, 1,            0xffffffff80000000 ),
  ]

#-------------------------------------------------------------------------
# gen_div_rem_test
#-------------------------------------------------------------------------

def gen_div_rem_test():
  m64  = 0xFFFFFFFFFFFFFFFF
  smin = 0x8000000000000000
  t    = gen_rr_value_test
  return [
    t( "div",   100,                7,    14 ),
    t( "rem",   100,                7,    2 ),
    t( "div",   ( -100 ) & m64,     7,    ( -14 ) & m64 ),
    t( "rem",   ( -100 ) & m64,     7,    ( -2 ) & m64 ),
    t( "divu",  100,                7,    14 ),
    t( "remu",  100,                7,    2 ),
    # RISC-V div-by-zero and signed overflow edge cases
    t( "div",   42,                 0,    m64 ),
    t( "rem",   42,                 0,    42 ),
    t( "divu",  42,                 0,    m64 ),
    t( "remu",  42,                 0,    42 ),
    t( "div",   smin,               m64,  smin ),
    t( "rem",   smin,               m64,  0 ),
    t( "divw",  0xffffffffffffff9c, 7,    ( -14 ) & m64 ),
    t( "remw",  0xffffffffffffff9c, 7,    ( -2 ) & m64 ),
    t( "divuw", 0x0000000080000000, 2,    0x0000000040000000 ),
    t( "remuw", 17,                 5,    2 ),
  ]

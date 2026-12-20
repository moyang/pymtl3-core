"""
==========================================================================
inst_muldiv.py
==========================================================================
Batten-style RV64M multiply/divide/remainder tests (64-bit, 32-bit *W,
high-half products, divide-by-zero, signed overflow, dependency chains,
and randomized 64-bit/32-bit `mngr2proc`/`proc2mngr` coverage).

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

import random

from ..inst_utils import gen_rr_value_test

def _u64( v: int ) -> int:
  return v & 0xFFFFFFFFFFFFFFFF

def _s64( v: int ) -> int:
  u = _u64( v )
  return u - ( 1 << 64 ) if ( u & ( 1 << 63 ) ) else u

def _u32( v: int ) -> int:
  return v & 0xFFFFFFFF

def _s32( v: int ) -> int:
  u = _u32( v )
  return u - ( 1 << 32 ) if ( u & ( 1 << 31 ) ) else u

def _sext32( v: int ) -> int:
  u = _u32( v )
  return _u64( u | 0xFFFFFFFF00000000 ) if ( u & 0x80000000 ) else u

def _trunc_div_rem( a: int, b: int ):
  q = abs( a ) // abs( b )
  if ( a < 0 ) ^ ( b < 0 ):
    q = -q
  return q, a - q * b

def _ref_div( a: int, b: int ) -> int:
  sa, sb = _s64( a ), _s64( b )
  if sb == 0:
    return 0xFFFFFFFFFFFFFFFF
  if sa == -( 1 << 63 ) and sb == -1:
    return 0x8000000000000000
  return _u64( _trunc_div_rem( sa, sb )[ 0 ] )

def _ref_rem( a: int, b: int ) -> int:
  sa, sb = _s64( a ), _s64( b )
  if sb == 0:
    return _u64( a )
  if sa == -( 1 << 63 ) and sb == -1:
    return 0
  return _u64( _trunc_div_rem( sa, sb )[ 1 ] )

def _ref_divu( a: int, b: int ) -> int:
  ua, ub = _u64( a ), _u64( b )
  return 0xFFFFFFFFFFFFFFFF if ub == 0 else ( ua // ub )

def _ref_remu( a: int, b: int ) -> int:
  ua, ub = _u64( a ), _u64( b )
  return ua if ub == 0 else ( ua % ub )

def _ref_divw( a: int, b: int ) -> int:
  sa, sb = _s32( a ), _s32( b )
  if sb == 0:
    return 0xFFFFFFFFFFFFFFFF
  if sa == -( 1 << 31 ) and sb == -1:
    return 0xFFFFFFFF80000000
  return _sext32( _trunc_div_rem( sa, sb )[ 0 ] )

def _ref_remw( a: int, b: int ) -> int:
  sa, sb = _s32( a ), _s32( b )
  if sb == 0:
    return _sext32( a )
  if sa == -( 1 << 31 ) and sb == -1:
    return 0
  return _sext32( _trunc_div_rem( sa, sb )[ 1 ] )

def _ref_divuw( a: int, b: int ) -> int:
  ua, ub = _u32( a ), _u32( b )
  return 0xFFFFFFFFFFFFFFFF if ub == 0 else _sext32( ua // ub )

def _ref_remuw( a: int, b: int ) -> int:
  ua, ub = _u32( a ), _u32( b )
  return _sext32( ua ) if ub == 0 else _sext32( ua % ub )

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

#-------------------------------------------------------------------------
# gen_muldiv_edges_and_deps_test
#-------------------------------------------------------------------------
# Tests 64x64 high-half multiply corners (`mulh`/`mulhu`/`mulhsu`),
# 32-bit `*W` overflow/div-by-zero/upper-garbage masking, and back-to-back
# mul/div dependency chains with register aliasing.

def gen_muldiv_edges_and_deps_test():
  m64    = 0xFFFFFFFFFFFFFFFF
  smin64 = 0x8000000000000000
  smax64 = 0x7FFFFFFFFFFFFFFF
  t      = gen_rr_value_test
  return [
    # High-half multiply extremes
    t( "mulh",   smin64, smin64, 0x4000000000000000 ),
    t( "mulh",   smin64, m64,    0x0000000000000000 ),
    t( "mulh",   smax64, smax64, 0x3fffffffffffffff ),
    t( "mulhu",  smin64, smin64, 0x4000000000000000 ),
    t( "mulhu",  smin64, m64,    0x7fffffffffffffff ),
    t( "mulhsu", smin64, m64,    0x8000000000000000 ),
    t( "mulhsu", smax64, m64,    0x7ffffffffffffffe ),
    t( "mulhsu", m64,    m64,    m64 ),
    # 32-bit *W overflow, div-by-zero, and upper-32-bit garbage masking
    t( "mulw",   0xdeadbeef00010000, 0xcafebabe00008000, 0xffffffff80000000 ),
    t( "divw",   0x1234567880000000, 0x00000000ffffffff, 0xffffffff80000000 ),
    t( "remw",   0x1234567880000000, 0x00000000ffffffff, 0 ),
    t( "divw",   0x1234567880000005, 0xdeadbeef00000000, m64 ),
    t( "remw",   0x1234567880000005, 0xdeadbeef00000000, 0xffffffff80000005 ),
    t( "divuw",  0xdeadbeef80000000, 0x1122334400000000, m64 ),
    t( "remuw",  0xdeadbeef80000005, 0x1122334400000000, 0xffffffff80000005 ),
    t( "divuw",  0xdeadbeefffffffff, 0x1122334400000002, 0x000000007fffffff ),
    t( "remuw",  0xdeadbeefffffffff, 0x1122334400000002, 1 ),
    # Back-to-back dependency chain + rd == rs1 aliasing
    """
      csrr x1, mngr2proc < 12345
      csrr x2, mngr2proc < 6789
      mul  x3, x1, x2
      div  x4, x3, x1
      rem  x5, x3, x2
      mul  x4, x4, x4
      div  x4, x4, x2
      add  x6, x4, x5
      csrw proc2mngr, x3 > 83810205
      csrw proc2mngr, x6 > 6789
    """,
  ]

#-------------------------------------------------------------------------
# gen_random_muldiv_test
#-------------------------------------------------------------------------
# Deterministic pseudo-random coverage across all 13 RV64M instructions.

def gen_random_muldiv_test():
  rng = random.Random( 0x64004d00 )
  ops = [
    ( "mul",    lambda a, b: _u64( a * b ) ),
    ( "mulh",   lambda a, b: _u64( ( _s64( a ) * _s64( b ) ) >> 64 ) ),
    ( "mulhsu", lambda a, b: _u64( ( _s64( a ) * _u64( b ) ) >> 64 ) ),
    ( "mulhu",  lambda a, b: _u64( ( _u64( a ) * _u64( b ) ) >> 64 ) ),
    ( "mulw",   lambda a, b: _sext32( _u32( a ) * _u32( b ) ) ),
    ( "div",    _ref_div   ),
    ( "divu",   _ref_divu  ),
    ( "rem",    _ref_rem   ),
    ( "remu",   _ref_remu  ),
    ( "divw",   _ref_divw  ),
    ( "divuw",  _ref_divuw ),
    ( "remw",   _ref_remw  ),
    ( "remuw",  _ref_remuw ),
  ]
  asm = []
  for _ in range( 3 ):
    for mnem, fn in ops:
      a = rng.getrandbits( 64 )
      # Mix small and full-width divisors for multi-digit quotients
      b = (
        rng.getrandbits( 16 ) if ( rng.random() < 0.5 )
        else rng.getrandbits( 64 )
      )
      asm.append( gen_rr_value_test( mnem, a, b, fn( a, b ) ) )
  return asm

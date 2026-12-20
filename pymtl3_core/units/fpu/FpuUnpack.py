"""
==========================================================================
FpuUnpack.py
==========================================================================
Combinational IEEE-754 binary32 (RISC-V NaN-boxed) and binary64 operand
unpacker and subnormal normalizer.

Outputs a normalized 53-bit significand (implicit leading 1 at bit 52)
and signed 16-bit two's-complement unbiased exponent, plus special-value
classification flags (`is_nan`, `is_inf`, `is_zero`, `is_sub`).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# FpuUnpack
#-------------------------------------------------------------------------

class FpuUnpack( Component ):

  def construct( s ):
    s.in_       = InPort ( Bits64 )
    s.is_double = InPort ( Bits1  )

    s.box_ok    = OutPort( Bits1  )
    s.sign      = OutPort( Bits1  )
    s.raw_exp   = OutPort( Bits16 )
    s.raw_frac  = OutPort( Bits64 )
    s.is_nan    = OutPort( Bits1  )
    s.is_snan   = OutPort( Bits1  )
    s.is_inf    = OutPort( Bits1  )
    s.is_zero   = OutPort( Bits1  )
    s.is_sub    = OutPort( Bits1  )
    s.sig       = OutPort( Bits64 )
    s.exp       = OutPort( Bits16 )

    @update
    def up_unpack():
      v   = s.in_
      dbl = s.is_double

      box_ok = ( dbl == b1( 1 ) ) | ( v[ 32:64 ] == b32( 0xFFFFFFFF ) )
      sign   = (
        v[ 63:64 ] if dbl == b1( 1 )
        else ( v[ 31:32 ] if box_ok else b1( 0 ) )
      )
      rexp = (
        concat( b5( 0 ), v[ 52:63 ] ) if dbl == b1( 1 )
        else concat( b8( 0 ), v[ 23:31 ] )
      )
      rfrac = (
        concat( b12( 0 ), v[ 0:52 ] ) if dbl == b1( 1 )
        else ( concat( b41( 0 ), v[ 0:23 ] ) << b64( 29 ) )
      )
      max_e = b16( 2047 ) if dbl == b1( 1 ) else b16( 255 )
      bias  = b16( 1023 ) if dbl == b1( 1 ) else b16( 127 )

      is_nan  = ( ~box_ok ) | ( ( rexp == max_e ) & ( rfrac != b64( 0 ) ) )
      is_snan = box_ok & is_nan & ( ( rfrac & b64( 1 << 51 ) ) == b64( 0 ) )
      is_inf  = box_ok & ( rexp == max_e )  & ( rfrac == b64( 0 ) )
      is_zero = box_ok & ( rexp == b16( 0 ) ) & ( rfrac == b64( 0 ) )
      is_sub  = box_ok & ( rexp == b16( 0 ) ) & ( rfrac != b64( 0 ) )

      sig = rfrac if is_sub else ( rfrac | b64( 1 << 52 ) )
      exp = ( b16( 1 ) - bias ) if is_sub else ( rexp - bias )
      if is_sub:
        for _ in range( 52 ):
          if ( sig & b64( 1 << 52 ) ) == b64( 0 ):
            sig = sig << b64( 1 )
            exp = exp - b16( 1 )

      s.box_ok   @= box_ok
      s.sign     @= sign
      s.raw_exp  @= rexp
      s.raw_frac @= rfrac
      s.is_nan   @= is_nan
      s.is_snan  @= is_snan
      s.is_inf   @= is_inf
      s.is_zero  @= is_zero
      s.is_sub   @= is_sub
      s.sig      @= sig
      s.exp      @= exp

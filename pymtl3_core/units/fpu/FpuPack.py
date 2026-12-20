"""
==========================================================================
FpuPack.py
==========================================================================
Unified combinational IEEE-754 binary32 (NaN-boxed) and binary64 rounder
and packer supporting all five RISC-V rounding modes (`RNE`, `RTZ`,
`RDN`, `RUP`, `RMM`), subnormal gradual underflow, and overflow clamping.

Inputs a normalized 56-bit significand (`sig[55] == 1`, `sig[2:0] == GRS`)
with signed 16-bit unbiased exponent `exp`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ...isa.defs import (
  FFLAG_NX,
  FFLAG_OF,
  FFLAG_UF,
  NAN_BOX_PREFIX,
)

#-------------------------------------------------------------------------
# FpuPack
#-------------------------------------------------------------------------

class FpuPack( Component ):

  def construct( s ):
    s.is_double = InPort ( Bits1  )
    s.rm        = InPort ( Bits3  )
    s.sign      = InPort ( Bits1  )
    s.exp       = InPort ( Bits16 )
    s.sig       = InPort ( Bits64 )

    s.out       = OutPort( Bits64 )
    s.fflags    = OutPort( Bits5  )

    @update
    def up_pack():
      psig = s.sig
      ps   = s.sign
      pe   = s.exp
      pdbl = s.is_double
      prm  = s.rm

      s.fflags @= b5( 0 )

      ovf_max_fin = (
        ( prm == b3( 1 ) ) |
        ( ( prm == b3( 2 ) ) & ( ps == b1( 0 ) ) ) |
        ( ( prm == b3( 3 ) ) & ( ps == b1( 1 ) ) )
      )
      uf_min_sub = ( psig != b64( 0 ) ) & (
        ( ( prm == b3( 2 ) ) & ( ps == b1( 1 ) ) ) |
        ( ( prm == b3( 3 ) ) & ( ps == b1( 0 ) ) )
      )

      if pdbl == b1( 1 ):
        biased = pe + b16( 1023 )
        inf64  = ( zext( ps, 64 ) << b64( 63 ) ) | b64( 0x7FF0000000000000 )
        max64  = ( zext( ps, 64 ) << b64( 63 ) ) | b64( 0x7FEFFFFFFFFFFFFF )

        if ( biased[ 15:16 ] == b1( 0 ) ) & ( biased >= b16( 2047 ) ):
          s.out    @= max64 if ovf_max_fin else inf64
          s.fflags @= b5( FFLAG_OF | FFLAG_NX )
        elif ( biased[ 15:16 ] == b1( 1 ) ) | ( biased == b16( 0 ) ):
          sub_sh = zext( b16( 1 ) - biased, 64 )
          if sub_sh >= b64( 57 ):
            s.out @= (
              ( zext( ps, 64 ) << b64( 63 ) ) |
              ( b64( 1 ) if uf_min_sub else b64( 0 ) )
            )
            if psig != b64( 0 ):
              s.fflags @= b5( FFLAG_UF | FFLAG_NX )
          else:
            lost = psig & ( ( b64( 1 ) << sub_sh ) - b64( 1 ) )
            ss   = ( psig >> sub_sh ) | (
              b64( 1 ) if lost != b64( 0 ) else b64( 0 )
            )
            grs  = ss & b64( 7 )
            lsb  = ( ss >> b64( 3 ) ) & b64( 1 )
            if prm == b3( 0 ):
              rnd = (
                b64( 1 ) if ( grs > b64( 4 ) ) |
                ( ( grs == b64( 4 ) ) & ( lsb == b64( 1 ) ) ) else b64( 0 )
              )
            elif prm == b3( 1 ):
              rnd = b64( 0 )
            elif prm == b3( 2 ):
              rnd = (
                b64( 1 ) if ( ps == b1( 1 ) ) & ( grs != b64( 0 ) )
                else b64( 0 )
              )
            elif prm == b3( 3 ):
              rnd = (
                b64( 1 ) if ( ps == b1( 0 ) ) & ( grs != b64( 0 ) )
                else b64( 0 )
              )
            else:
              rnd = b64( 1 ) if grs >= b64( 4 ) else b64( 0 )
            frac = ( ss >> b64( 3 ) ) + rnd
            if ( frac & b64( 1 << 52 ) ) != b64( 0 ):
              s.out @= ( zext( ps, 64 ) << b64( 63 ) ) | b64( 1 << 52 )
              # IEEE-754 / RISC-V after-rounding tininess check
              grs_u = psig & b64( 7 )
              lsb_u = ( psig >> b64( 3 ) ) & b64( 1 )
              if prm == b3( 0 ):
                rnd_u = (
                  b64( 1 ) if ( grs_u > b64( 4 ) ) |
                  ( ( grs_u == b64( 4 ) ) & ( lsb_u == b64( 1 ) ) )
                  else b64( 0 )
                )
              elif prm == b3( 1 ):
                rnd_u = b64( 0 )
              elif prm == b3( 2 ):
                rnd_u = (
                  b64( 1 ) if ( ps == b1( 1 ) ) & ( grs_u != b64( 0 ) )
                  else b64( 0 )
                )
              elif prm == b3( 3 ):
                rnd_u = (
                  b64( 1 ) if ( ps == b1( 0 ) ) & ( grs_u != b64( 0 ) )
                  else b64( 0 )
                )
              else:
                rnd_u = b64( 1 ) if grs_u >= b64( 4 ) else b64( 0 )
              m53_u  = ( psig >> b64( 3 ) ) + rnd_u
              tiny_u = ( biased != b16( 0 ) ) | (
                ( m53_u & b64( 1 << 53 ) ) == b64( 0 )
              )
              if grs != b64( 0 ):
                s.fflags @= (
                  b5( FFLAG_UF | FFLAG_NX ) if tiny_u else b5( FFLAG_NX )
                )
            else:
              s.out @= (
                ( zext( ps, 64 ) << b64( 63 ) ) |
                ( frac & b64( 0x000FFFFFFFFFFFFF ) )
              )
              if grs != b64( 0 ):
                s.fflags @= b5( FFLAG_UF | FFLAG_NX )
        else:
          grs = psig & b64( 7 )
          lsb = ( psig >> b64( 3 ) ) & b64( 1 )
          if prm == b3( 0 ):
            rnd = (
              b64( 1 ) if ( grs > b64( 4 ) ) |
              ( ( grs == b64( 4 ) ) & ( lsb == b64( 1 ) ) ) else b64( 0 )
            )
          elif prm == b3( 1 ):
            rnd = b64( 0 )
          elif prm == b3( 2 ):
            rnd = (
              b64( 1 ) if ( ps == b1( 1 ) ) & ( grs != b64( 0 ) )
              else b64( 0 )
            )
          elif prm == b3( 3 ):
            rnd = (
              b64( 1 ) if ( ps == b1( 0 ) ) & ( grs != b64( 0 ) )
              else b64( 0 )
            )
          else:
            rnd = b64( 1 ) if grs >= b64( 4 ) else b64( 0 )
          m53  = ( psig >> b64( 3 ) ) + rnd
          fexp = biased
          if ( m53 & b64( 1 << 53 ) ) != b64( 0 ):
            m53  = m53 >> b64( 1 )
            fexp = fexp + b16( 1 )
          if fexp >= b16( 2047 ):
            s.out    @= max64 if ovf_max_fin else inf64
            s.fflags @= b5( FFLAG_OF | FFLAG_NX )
          else:
            s.out @= (
              ( zext( ps, 64 ) << b64( 63 ) ) |
              ( concat( b53( 0 ), fexp[ 0:11 ] ) << b64( 52 ) ) |
              ( m53 & b64( 0x000FFFFFFFFFFFFF ) )
            )
            if grs != b64( 0 ):
              s.fflags @= b5( FFLAG_NX )
      else:
        biased = pe + b16( 127 )
        box_s  = b64( NAN_BOX_PREFIX ) | ( zext( ps, 64 ) << b64( 31 ) )
        inf32  = box_s | b64( 0x7F800000 )
        max32  = box_s | b64( 0x7F7FFFFF )

        if ( biased[ 15:16 ] == b1( 0 ) ) & ( biased >= b16( 255 ) ):
          s.out    @= max32 if ovf_max_fin else inf32
          s.fflags @= b5( FFLAG_OF | FFLAG_NX )
        elif ( biased[ 15:16 ] == b1( 1 ) ) | ( biased == b16( 0 ) ):
          sub_sh = zext( b16( 1 ) - biased, 64 ) + b64( 29 )
          if sub_sh >= b64( 57 ):
            s.out @= box_s | ( b64( 1 ) if uf_min_sub else b64( 0 ) )
            if psig != b64( 0 ):
              s.fflags @= b5( FFLAG_UF | FFLAG_NX )
          else:
            lost = psig & ( ( b64( 1 ) << sub_sh ) - b64( 1 ) )
            ss   = ( psig >> sub_sh ) | (
              b64( 1 ) if lost != b64( 0 ) else b64( 0 )
            )
            grs  = ss & b64( 7 )
            lsb  = ( ss >> b64( 3 ) ) & b64( 1 )
            if prm == b3( 0 ):
              rnd = (
                b64( 1 ) if ( grs > b64( 4 ) ) |
                ( ( grs == b64( 4 ) ) & ( lsb == b64( 1 ) ) ) else b64( 0 )
              )
            elif prm == b3( 1 ):
              rnd = b64( 0 )
            elif prm == b3( 2 ):
              rnd = (
                b64( 1 ) if ( ps == b1( 1 ) ) & ( grs != b64( 0 ) )
                else b64( 0 )
              )
            elif prm == b3( 3 ):
              rnd = (
                b64( 1 ) if ( ps == b1( 0 ) ) & ( grs != b64( 0 ) )
                else b64( 0 )
              )
            else:
              rnd = b64( 1 ) if grs >= b64( 4 ) else b64( 0 )
            frac = ( ss >> b64( 3 ) ) + rnd
            if ( frac & b64( 1 << 23 ) ) != b64( 0 ):
              s.out @= box_s | b64( 1 << 23 )
              # IEEE-754 / RISC-V after-rounding tininess check
              st32_u = (
                b64( 1 ) if ( psig & b64( 0x1FFFFFFF ) ) != b64( 0 )
                else b64( 0 )
              )
              s27_u  = ( psig >> b64( 29 ) ) | st32_u
              grs_u  = s27_u & b64( 7 )
              lsb_u  = ( s27_u >> b64( 3 ) ) & b64( 1 )
              if prm == b3( 0 ):
                rnd_u = (
                  b64( 1 ) if ( grs_u > b64( 4 ) ) |
                  ( ( grs_u == b64( 4 ) ) & ( lsb_u == b64( 1 ) ) )
                  else b64( 0 )
                )
              elif prm == b3( 1 ):
                rnd_u = b64( 0 )
              elif prm == b3( 2 ):
                rnd_u = (
                  b64( 1 ) if ( ps == b1( 1 ) ) & ( grs_u != b64( 0 ) )
                  else b64( 0 )
                )
              elif prm == b3( 3 ):
                rnd_u = (
                  b64( 1 ) if ( ps == b1( 0 ) ) & ( grs_u != b64( 0 ) )
                  else b64( 0 )
                )
              else:
                rnd_u = b64( 1 ) if grs_u >= b64( 4 ) else b64( 0 )
              m24_u  = ( s27_u >> b64( 3 ) ) + rnd_u
              tiny_u = ( biased != b16( 0 ) ) | (
                ( m24_u & b64( 1 << 24 ) ) == b64( 0 )
              )
              if grs != b64( 0 ):
                s.fflags @= (
                  b5( FFLAG_UF | FFLAG_NX ) if tiny_u else b5( FFLAG_NX )
                )
            else:
              s.out @= box_s | ( frac & b64( 0x7FFFFF ) )
              if grs != b64( 0 ):
                s.fflags @= b5( FFLAG_UF | FFLAG_NX )
        else:
          st32 = (
            b64( 1 ) if ( psig & b64( 0x1FFFFFFF ) ) != b64( 0 )
            else b64( 0 )
          )
          s27  = ( psig >> b64( 29 ) ) | st32
          grs  = s27 & b64( 7 )
          lsb  = ( s27 >> b64( 3 ) ) & b64( 1 )
          if prm == b3( 0 ):
            rnd = (
              b64( 1 ) if ( grs > b64( 4 ) ) |
              ( ( grs == b64( 4 ) ) & ( lsb == b64( 1 ) ) ) else b64( 0 )
            )
          elif prm == b3( 1 ):
            rnd = b64( 0 )
          elif prm == b3( 2 ):
            rnd = (
              b64( 1 ) if ( ps == b1( 1 ) ) & ( grs != b64( 0 ) )
              else b64( 0 )
            )
          elif prm == b3( 3 ):
            rnd = (
              b64( 1 ) if ( ps == b1( 0 ) ) & ( grs != b64( 0 ) )
              else b64( 0 )
            )
          else:
            rnd = b64( 1 ) if grs >= b64( 4 ) else b64( 0 )
          m24  = ( s27 >> b64( 3 ) ) + rnd
          fexp = biased
          if ( m24 & b64( 1 << 24 ) ) != b64( 0 ):
            m24  = m24 >> b64( 1 )
            fexp = fexp + b16( 1 )
          if fexp >= b16( 255 ):
            s.out    @= max32 if ovf_max_fin else inf32
            s.fflags @= b5( FFLAG_OF | FFLAG_NX )
          else:
            s.out @= (
              box_s |
              ( concat( b56( 0 ), fexp[ 0:8 ] ) << b64( 23 ) ) |
              ( m24 & b64( 0x7FFFFF ) )
            )
            if grs != b64( 0 ):
              s.fflags @= b5( FFLAG_NX )

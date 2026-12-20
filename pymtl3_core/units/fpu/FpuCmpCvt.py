"""
==========================================================================
FpuCmpCvt.py
==========================================================================
Combinational RV64FD bitwise move, sign-injection, compare, min/max,
classify, and float/double/integer conversion unit.

Handles:
  - `FMV.X.{W,D}`, `FMV.{W,D}.X`, `FSGNJ/N/X.{S,D}`
  - `FEQ`, `FLT`, `FLE`, `FMIN`, `FMAX`, `FCLASS`
  - `FCVT.S.D`, `FCVT.D.S`, `FCVT.{W,WU,L,LU}.{S,D}`,
    `FCVT.{S,D}.{W,WU,L,LU}`

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ...isa.defs import (
  CANONICAL_QNAN_F32,
  CANONICAL_QNAN_F64,
  FFLAG_NV,
  FFLAG_NX,
  FPU_CVT_D_S,
  FPU_CVT_F_L,
  FPU_CVT_F_LU,
  FPU_CVT_F_W,
  FPU_CVT_F_WU,
  FPU_CVT_L_F,
  FPU_CVT_LU_F,
  FPU_CVT_S_D,
  FPU_CVT_W_F,
  FPU_CVT_WU_F,
  FPU_FCLASS,
  FPU_FEQ,
  FPU_FLE,
  FPU_FLT,
  FPU_MAX,
  FPU_MIN,
  FPU_MV_F_X,
  FPU_MV_X_F,
  FPU_SGNJ,
  FPU_SGNJN,
  FPU_SGNJX,
  NAN_BOX_PREFIX,
)

#-------------------------------------------------------------------------
# FpuCmpCvt
#-------------------------------------------------------------------------

class FpuCmpCvt( Component ):

  def construct( s ):
    s.op        = InPort ( Bits5  )
    s.is_double = InPort ( Bits1  )
    s.rm        = InPort ( Bits3  )
    s.a         = InPort ( Bits64 )
    s.b         = InPort ( Bits64 )

    # Pre-unpacked operand fields from FpuUnpack
    s.a_box_ok   = InPort ( Bits1  )
    s.a_sign     = InPort ( Bits1  )
    s.a_raw_frac = InPort ( Bits64 )
    s.a_is_nan   = InPort ( Bits1  )
    s.a_is_snan  = InPort ( Bits1  )
    s.a_is_inf   = InPort ( Bits1  )
    s.a_is_zero  = InPort ( Bits1  )
    s.a_is_sub   = InPort ( Bits1  )
    s.a_sig      = InPort ( Bits64 )
    s.a_exp      = InPort ( Bits16 )

    s.b_sign     = InPort ( Bits1  )
    s.b_is_nan   = InPort ( Bits1  )
    s.b_is_snan  = InPort ( Bits1  )
    s.b_is_zero  = InPort ( Bits1  )

    s.match         = OutPort( Bits1  )
    s.direct_res    = OutPort( Bits64 )
    s.direct_fflags = OutPort( Bits5  )
    s.use_pack      = OutPort( Bits1  )
    s.pack_dbl      = OutPort( Bits1  )
    s.pack_sign     = OutPort( Bits1  )
    s.pack_exp      = OutPort( Bits16 )
    s.pack_sig      = OutPort( Bits64 )

    @update
    def up_cmp_cvt():
      op  = s.op
      dbl = s.is_double
      rm  = s.rm
      a   = s.a
      b   = s.b

      qnan = (
        b64( CANONICAL_QNAN_F64 )
        if dbl == b1( 1 ) else b64( CANONICAL_QNAN_F32 )
      )

      s.match         @= b1( 0 )
      s.direct_res    @= b64( 0 )
      s.direct_fflags @= b5( 0 )
      s.use_pack      @= b1( 0 )
      s.pack_dbl      @= dbl
      s.pack_sign     @= b1( 0 )
      s.pack_exp      @= b16( 0 )
      s.pack_sig      @= b64( 0 )

      # Moves & Sign Injection

      if op == b5( FPU_MV_X_F ):
        s.match      @= b1( 1 )
        s.direct_res @= a if dbl == b1( 1 ) else sext( a[ 0:32 ], 64 )

      elif op == b5( FPU_MV_F_X ):
        s.match      @= b1( 1 )
        s.direct_res @= (
          a if dbl == b1( 1 )
          else ( b64( NAN_BOX_PREFIX ) | zext( trunc( a, 32 ), 64 ) )
        )

      elif (
        ( op == b5( FPU_SGNJ  ) ) |
        ( op == b5( FPU_SGNJN ) ) |
        ( op == b5( FPU_SGNJX ) )
      ):
        s.match @= b1( 1 )
        if op == b5( FPU_SGNJ ):
          ns = s.b_sign
        elif op == b5( FPU_SGNJN ):
          ns = ~s.b_sign
        else:
          ns = s.a_sign ^ s.b_sign
        if dbl == b1( 1 ):
          s.direct_res @= (
            ( a & b64( 0x7FFFFFFFFFFFFFFF ) ) |
            ( zext( ns, 64 ) << b64( 63 ) )
          )
        else:
          av = a if s.a_box_ok else b64( CANONICAL_QNAN_F32 )
          s.direct_res @= (
            b64( NAN_BOX_PREFIX ) |
            ( av & b64( 0x7FFFFFFF ) ) |
            ( zext( ns, 64 ) << b64( 31 ) )
          )

      # Comparisons & Min / Max

      elif (
        ( op == b5( FPU_FEQ ) ) | ( op == b5( FPU_FLT ) ) |
        ( op == b5( FPU_FLE ) ) | ( op == b5( FPU_MIN ) ) |
        ( op == b5( FPU_MAX ) )
      ):
        s.match @= b1( 1 )
        amag = (
          ( a & b64( 0x7FFFFFFFFFFFFFFF ) )
          if dbl == b1( 1 ) else ( a & b64( 0x7FFFFFFF ) )
        )
        bmag = (
          ( b & b64( 0x7FFFFFFFFFFFFFFF ) )
          if dbl == b1( 1 ) else ( b & b64( 0x7FFFFFFF ) )
        )
        both_zero = s.a_is_zero & s.b_is_zero
        if both_zero:
          a_eq_b = b1( 1 )
          a_lt_b = b1( 0 )
        elif s.a_sign != s.b_sign:
          a_eq_b = b1( 0 )
          a_lt_b = b1( 1 ) if s.a_sign == b1( 1 ) else b1( 0 )
        else:
          a_eq_b = b1( 1 ) if amag == bmag else b1( 0 )
          if s.a_sign == b1( 0 ):
            a_lt_b = b1( 1 ) if amag < bmag else b1( 0 )
          else:
            a_lt_b = b1( 1 ) if amag > bmag else b1( 0 )

        if op == b5( FPU_FEQ ):
          s.direct_res @= (
            b64( 0 ) if ( s.a_is_nan | s.b_is_nan ) else zext( a_eq_b, 64 )
          )
          if s.a_is_snan | s.b_is_snan:
            s.direct_fflags @= b5( FFLAG_NV )
        elif op == b5( FPU_FLT ):
          s.direct_res @= (
            b64( 0 ) if ( s.a_is_nan | s.b_is_nan ) else zext( a_lt_b, 64 )
          )
          if s.a_is_nan | s.b_is_nan:
            s.direct_fflags @= b5( FFLAG_NV )
        elif op == b5( FPU_FLE ):
          s.direct_res @= (
            b64( 0 ) if ( s.a_is_nan | s.b_is_nan )
            else zext( a_lt_b | a_eq_b, 64 )
          )
          if s.a_is_nan | s.b_is_nan:
            s.direct_fflags @= b5( FFLAG_NV )
        elif op == b5( FPU_MIN ):
          if s.a_is_snan | s.b_is_snan:
            s.direct_fflags @= b5( FFLAG_NV )
          if s.a_is_nan & s.b_is_nan:
            s.direct_res @= qnan
          elif s.a_is_nan:
            s.direct_res @= b
          elif s.b_is_nan:
            s.direct_res @= a
          elif both_zero:
            s.direct_res @= a if s.a_sign == b1( 1 ) else b
          else:
            s.direct_res @= a if a_lt_b == b1( 1 ) else b
        else:
          if s.a_is_snan | s.b_is_snan:
            s.direct_fflags @= b5( FFLAG_NV )
          if s.a_is_nan & s.b_is_nan:
            s.direct_res @= qnan
          elif s.a_is_nan:
            s.direct_res @= b
          elif s.b_is_nan:
            s.direct_res @= a
          elif both_zero:
            s.direct_res @= a if s.a_sign == b1( 0 ) else b
          else:
            s.direct_res @= b if a_lt_b == b1( 1 ) else a

      # Classify

      elif op == b5( FPU_FCLASS ):
        s.match @= b1( 1 )
        if s.a_is_nan:
          is_qnan = ( ~s.a_box_ok ) | (
            ( s.a_raw_frac & b64( 1 << 51 ) ) != b64( 0 )
          )
          s.direct_res @= b64( 1 << 9 ) if is_qnan else b64( 1 << 8 )
        elif s.a_is_inf:
          s.direct_res @= (
            b64( 1 << 0 ) if s.a_sign == b1( 1 ) else b64( 1 << 7 )
          )
        elif s.a_is_zero:
          s.direct_res @= (
            b64( 1 << 3 ) if s.a_sign == b1( 1 ) else b64( 1 << 4 )
          )
        elif s.a_is_sub:
          s.direct_res @= (
            b64( 1 << 2 ) if s.a_sign == b1( 1 ) else b64( 1 << 5 )
          )
        else:
          s.direct_res @= (
            b64( 1 << 1 ) if s.a_sign == b1( 1 ) else b64( 1 << 6 )
          )

      # FCVT.S.D & FCVT.D.S

      elif op == b5( FPU_CVT_S_D ):
        s.match @= b1( 1 )
        d_sign  = a[ 63:64 ]
        d_rexp  = concat( b5( 0 ), a[ 52:63 ] )
        d_rfrac = concat( b12( 0 ), a[ 0:52 ] )
        d_nan   = ( d_rexp == b16( 2047 ) ) & ( d_rfrac != b64( 0 ) )
        d_snan  = d_nan & ( ( d_rfrac & b64( 1 << 51 ) ) == b64( 0 ) )
        d_inf   = ( d_rexp == b16( 2047 ) ) & ( d_rfrac == b64( 0 ) )
        d_zero  = ( d_rexp == b16( 0 ) )    & ( d_rfrac == b64( 0 ) )
        if d_nan:
          s.direct_res @= b64( CANONICAL_QNAN_F32 )
          if d_snan:
            s.direct_fflags @= b5( FFLAG_NV )
        elif d_inf:
          s.direct_res @= (
            b64( NAN_BOX_PREFIX ) |
            ( zext( d_sign, 64 ) << b64( 31 ) ) | b64( 0x7F800000 )
          )
        elif d_zero:
          s.direct_res @= (
            b64( NAN_BOX_PREFIX ) | ( zext( d_sign, 64 ) << b64( 31 ) )
          )
        else:
          s.use_pack  @= b1( 1 )
          s.pack_dbl  @= b1( 0 )
          s.pack_sign @= d_sign
          s.pack_exp  @= (
            ( d_rexp - b16( 1023 ) )
            if d_rexp != b16( 0 ) else b16( 0xFC02 )
          )
          s.pack_sig  @= ( d_rfrac | b64( 1 << 52 ) ) << b64( 3 )

      elif op == b5( FPU_CVT_D_S ):
        s.match @= b1( 1 )
        f_ok    = a[ 32:64 ] == b32( 0xFFFFFFFF )
        f_sign  = a[ 31:32 ]
        f_rexp  = concat( b8( 0 ), a[ 23:31 ] )
        f_rfrac = concat( b41( 0 ), a[ 0:23 ] )
        f_nan   = ( ~f_ok ) | (
          ( f_rexp == b16( 255 ) ) & ( f_rfrac != b64( 0 ) )
        )
        f_snan  = f_ok & ( f_rexp == b16( 255 ) ) & \
                  ( f_rfrac != b64( 0 ) ) & \
                  ( ( f_rfrac & b64( 1 << 22 ) ) == b64( 0 ) )
        f_inf   = f_ok & ( f_rexp == b16( 255 ) ) & ( f_rfrac == b64( 0 ) )
        f_zero  = f_ok & ( f_rexp == b16( 0 ) )   & ( f_rfrac == b64( 0 ) )
        f_sub   = f_ok & ( f_rexp == b16( 0 ) )   & ( f_rfrac != b64( 0 ) )
        if f_nan:
          s.direct_res @= b64( CANONICAL_QNAN_F64 )
          if f_snan:
            s.direct_fflags @= b5( FFLAG_NV )
        elif f_inf:
          s.direct_res @= (
            ( zext( f_sign, 64 ) << b64( 63 ) ) | b64( 0x7FF0000000000000 )
          )
        elif f_zero:
          s.direct_res @= zext( f_sign, 64 ) << b64( 63 )
        else:
          fs = f_rfrac << b64( 29 )
          fe = b16( 0xFF82 ) if f_sub else ( f_rexp - b16( 127 ) )
          if f_sub:
            for _ in range( 23 ):
              if ( fs & b64( 1 << 52 ) ) == b64( 0 ):
                fs = fs << b64( 1 )
                fe = fe - b16( 1 )
          else:
            fs = fs | b64( 1 << 52 )
          s.use_pack  @= b1( 1 )
          s.pack_dbl  @= b1( 1 )
          s.pack_sign @= f_sign
          s.pack_exp  @= fe
          s.pack_sig  @= fs << b64( 3 )

      # INT -> FP

      elif (
        ( op == b5( FPU_CVT_F_W  ) ) | ( op == b5( FPU_CVT_F_WU ) ) |
        ( op == b5( FPU_CVT_F_L  ) ) | ( op == b5( FPU_CVT_F_LU ) )
      ):
        s.match @= b1( 1 )
        is_sgn = ( op == b5( FPU_CVT_F_W ) ) | ( op == b5( FPU_CVT_F_L ) )
        is_w   = ( op == b5( FPU_CVT_F_W ) ) | ( op == b5( FPU_CVT_F_WU ) )
        if is_w:
          iv = sext( a[ 0:32 ], 64 ) if is_sgn else zext( trunc( a, 32 ), 64 )
        else:
          iv = a
        if iv == b64( 0 ):
          s.direct_res @= b64( 0 ) if dbl == b1( 1 ) else b64( NAN_BOX_PREFIX )
        else:
          is_neg = is_sgn & ( iv[ 63:64 ] == b1( 1 ) )
          mag    = ( ~iv + b64( 1 ) ) if is_neg else iv
          lz     = b16( 0 )
          for _ in range( 64 ):
            if mag[ 63:64 ] == b1( 0 ):
              mag = mag << b64( 1 )
              lz  = lz + b16( 1 )
          sticky = (
            b64( 1 ) if ( mag & b64( 0xFF ) ) != b64( 0 ) else b64( 0 )
          )
          s.use_pack  @= b1( 1 )
          s.pack_dbl  @= dbl
          s.pack_sign @= b1( 1 ) if is_neg else b1( 0 )
          s.pack_exp  @= b16( 63 ) - lz
          s.pack_sig  @= ( mag >> b64( 8 ) ) | sticky

      # FP -> INT

      elif (
        ( op == b5( FPU_CVT_W_F  ) ) | ( op == b5( FPU_CVT_WU_F ) ) |
        ( op == b5( FPU_CVT_L_F  ) ) | ( op == b5( FPU_CVT_LU_F ) )
      ):
        s.match @= b1( 1 )
        is_sgn = ( op == b5( FPU_CVT_W_F ) ) | ( op == b5( FPU_CVT_L_F ) )
        is_w   = ( op == b5( FPU_CVT_W_F ) ) | ( op == b5( FPU_CVT_WU_F ) )
        if is_w:
          max_pos = b64( 0x7FFFFFFF ) if is_sgn else b64( 0xFFFFFFFF )
          min_neg = b64( 0xFFFFFFFF80000000 ) if is_sgn else b64( 0 )
        else:
          max_pos = (
            b64( 0x7FFFFFFFFFFFFFFF )
            if is_sgn else b64( 0xFFFFFFFFFFFFFFFF )
          )
          min_neg = b64( 0x8000000000000000 ) if is_sgn else b64( 0 )

        sat_pos = sext( max_pos[ 0:32 ], 64 ) if is_w else max_pos
        if s.a_is_nan:
          s.direct_res    @= sat_pos
          s.direct_fflags @= b5( FFLAG_NV )
        elif s.a_is_inf:
          s.direct_res    @= min_neg if s.a_sign == b1( 1 ) else sat_pos
          s.direct_fflags @= b5( FFLAG_NV )
        elif s.a_is_zero:
          s.direct_res @= b64( 0 )
        elif ( s.a_exp[ 15:16 ] == b1( 0 ) ) & \
             ( zext( s.a_exp, 64 ) >= b64( 64 ) ):
          s.direct_res    @= min_neg if s.a_sign == b1( 1 ) else sat_pos
          s.direct_fflags @= b5( FFLAG_NV )
        else:
          if ( s.a_exp[ 15:16 ] == b1( 0 ) ) & \
             ( zext( s.a_exp, 64 ) >= b64( 52 ) ):
            int_mag = s.a_sig << ( zext( s.a_exp, 64 ) - b64( 52 ) )
            grs_c   = b64( 0 )
          else:
            rsh = zext( b16( 52 ) - s.a_exp, 64 )
            if rsh >= b64( 56 ):
              int_mag = b64( 0 )
              grs_c   = b64( 1 )
            elif rsh == b64( 0 ):
              int_mag = s.a_sig
              grs_c   = b64( 0 )
            else:
              int_mag = s.a_sig >> rsh
              g_b     = ( s.a_sig >> ( rsh - b64( 1 ) ) ) & b64( 1 )
              if rsh == b64( 1 ):
                r_b = b64( 0 )
                s_b = b64( 0 )
              elif rsh == b64( 2 ):
                r_b = s.a_sig & b64( 1 )
                s_b = b64( 0 )
              else:
                r_b  = ( s.a_sig >> ( rsh - b64( 2 ) ) ) & b64( 1 )
                mask = ( b64( 1 ) << ( rsh - b64( 2 ) ) ) - b64( 1 )
                s_b  = b64( 1 ) if ( s.a_sig & mask ) != b64( 0 ) else b64( 0 )
              grs_c = ( g_b << b64( 2 ) ) | ( r_b << b64( 1 ) ) | s_b

          lsb_c = int_mag & b64( 1 )
          if rm == b3( 0 ):
            inc_c = (
              b64( 1 ) if ( grs_c > b64( 4 ) ) |
              ( ( grs_c == b64( 4 ) ) & ( lsb_c == b64( 1 ) ) ) else b64( 0 )
            )
          elif rm == b3( 1 ):
            inc_c = b64( 0 )
          elif rm == b3( 2 ):
            inc_c = (
              b64( 1 ) if ( s.a_sign == b1( 1 ) ) & ( grs_c != b64( 0 ) )
              else b64( 0 )
            )
          elif rm == b3( 3 ):
            inc_c = (
              b64( 1 ) if ( s.a_sign == b1( 0 ) ) & ( grs_c != b64( 0 ) )
              else b64( 0 )
            )
          else:
            inc_c = b64( 1 ) if grs_c >= b64( 4 ) else b64( 0 )

          ovf_inc = (
            ( int_mag == b64( 0xFFFFFFFFFFFFFFFF ) ) & ( inc_c == b64( 1 ) )
          )
          mag64   = int_mag + inc_c

          if s.a_sign == b1( 1 ):
            neg_ovf = (
              ovf_inc |
              ( is_w & ( mag64 > b64( 0x80000000 ) ) ) |
              ( ( ~is_w ) & ( mag64 > b64( 0x8000000000000000 ) ) )
            )
            if ( ~ovf_inc ) & ( mag64 == b64( 0 ) ):
              s.direct_res @= b64( 0 )
              if grs_c != b64( 0 ):
                s.direct_fflags @= b5( FFLAG_NX )
            elif ~is_sgn:
              s.direct_res    @= b64( 0 )
              s.direct_fflags @= b5( FFLAG_NV )
            elif neg_ovf:
              s.direct_res    @= min_neg
              s.direct_fflags @= b5( FFLAG_NV )
            else:
              s.direct_res @= ~mag64 + b64( 1 )
              if grs_c != b64( 0 ):
                s.direct_fflags @= b5( FFLAG_NX )
          else:
            if ovf_inc | ( mag64 > max_pos ):
              s.direct_res    @= sat_pos
              s.direct_fflags @= b5( FFLAG_NV )
            elif is_w:
              s.direct_res @= sext( mag64[ 0:32 ], 64 )
              if grs_c != b64( 0 ):
                s.direct_fflags @= b5( FFLAG_NX )
            else:
              s.direct_res @= mag64
              if grs_c != b64( 0 ):
                s.direct_fflags @= b5( FFLAG_NX )

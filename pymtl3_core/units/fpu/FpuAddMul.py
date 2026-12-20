"""
==========================================================================
FpuAddMul.py
==========================================================================
Combinational IEEE-754 `FADD`/`FSUB`, `FMUL`, and true single-rounded
fused multiply-add (`FMADD`, `FMSUB`, `FNMSUB`, `FNMADD`) unit.

Uses 32x32 partial products for the exact 106-bit significand product so
every internal signal remains <= 64 bits for `sim_cpp`, `sim_rust`, and
Verilog translation.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ...isa.defs import (
  CANONICAL_QNAN_F32,
  CANONICAL_QNAN_F64,
  FFLAG_NV,
  FPU_ADD,
  FPU_FMADD,
  FPU_FMSUB,
  FPU_FNMADD,
  FPU_FNMSUB,
  FPU_MUL,
  FPU_SUB,
  NAN_BOX_PREFIX,
)

#-------------------------------------------------------------------------
# FpuAddMul
#-------------------------------------------------------------------------

class FpuAddMul( Component ):

  def construct( s ):
    s.op        = InPort ( Bits5  )
    s.is_double = InPort ( Bits1  )
    s.rm        = InPort ( Bits3  )

    s.a_sign    = InPort ( Bits1  )
    s.a_is_nan  = InPort ( Bits1  )
    s.a_is_snan = InPort ( Bits1  )
    s.a_is_inf  = InPort ( Bits1  )
    s.a_is_zero = InPort ( Bits1  )
    s.a_sig     = InPort ( Bits64 )
    s.a_exp     = InPort ( Bits16 )

    s.b_sign    = InPort ( Bits1  )
    s.b_is_nan  = InPort ( Bits1  )
    s.b_is_snan = InPort ( Bits1  )
    s.b_is_inf  = InPort ( Bits1  )
    s.b_is_zero = InPort ( Bits1  )
    s.b_sig     = InPort ( Bits64 )
    s.b_exp     = InPort ( Bits16 )

    s.c_sign    = InPort ( Bits1  )
    s.c_is_nan  = InPort ( Bits1  )
    s.c_is_snan = InPort ( Bits1  )
    s.c_is_inf  = InPort ( Bits1  )
    s.c_is_zero = InPort ( Bits1  )
    s.c_sig     = InPort ( Bits64 )
    s.c_exp     = InPort ( Bits16 )

    s.match         = OutPort( Bits1  )
    s.direct_res    = OutPort( Bits64 )
    s.direct_fflags = OutPort( Bits5  )
    s.use_pack      = OutPort( Bits1  )
    s.pack_sign     = OutPort( Bits1  )
    s.pack_exp      = OutPort( Bits16 )
    s.pack_sig      = OutPort( Bits64 )

    @update
    def up_add_mul():
      op  = s.op
      dbl = s.is_double
      rm  = s.rm

      qnan = (
        b64( CANONICAL_QNAN_F64 )
        if dbl == b1( 1 ) else b64( CANONICAL_QNAN_F32 )
      )

      s.match         @= b1( 0 )
      s.direct_res    @= b64( 0 )
      s.direct_fflags @= b5( 0 )
      s.use_pack      @= b1( 0 )
      s.pack_sign     @= b1( 0 )
      s.pack_exp      @= b16( 0 )
      s.pack_sig      @= b64( 0 )

      # FADD / FSUB

      if ( op == b5( FPU_ADD ) ) | ( op == b5( FPU_SUB ) ):
        s.match @= b1( 1 )
        eff_bs  = ( s.b_sign ^ b1( 1 ) ) if op == b5( FPU_SUB ) else s.b_sign
        a_inf_w = (
          ( ( zext( s.a_sign, 64 ) << b64( 63 ) ) | b64( 0x7FF0000000000000 ) )
          if dbl == b1( 1 ) else
          ( b64( NAN_BOX_PREFIX ) | ( zext( s.a_sign, 64 ) << b64( 31 ) ) |
            b64( 0x7F800000 ) )
        )
        b_inf_w = (
          ( ( zext( eff_bs, 64 ) << b64( 63 ) ) | b64( 0x7FF0000000000000 ) )
          if dbl == b1( 1 ) else
          ( b64( NAN_BOX_PREFIX ) | ( zext( eff_bs, 64 ) << b64( 31 ) ) |
            b64( 0x7F800000 ) )
        )

        if s.a_is_nan | s.b_is_nan:
          s.direct_res @= qnan
          if s.a_is_snan | s.b_is_snan:
            s.direct_fflags @= b5( FFLAG_NV )
        elif s.a_is_inf & s.b_is_inf:
          if s.a_sign != eff_bs:
            s.direct_res    @= qnan
            s.direct_fflags @= b5( FFLAG_NV )
          else:
            s.direct_res @= a_inf_w
        elif s.a_is_inf:
          s.direct_res @= a_inf_w
        elif s.b_is_inf:
          s.direct_res @= b_inf_w
        elif s.a_is_zero & s.b_is_zero:
          zs = (
            ( s.a_sign | eff_bs ) if rm == b3( 2 ) else ( s.a_sign & eff_bs )
          )
          s.direct_res @= (
            ( zext( zs, 64 ) << b64( 63 ) ) if dbl == b1( 1 )
            else ( b64( NAN_BOX_PREFIX ) | ( zext( zs, 64 ) << b64( 31 ) ) )
          )
        elif s.a_is_zero:
          s.use_pack  @= b1( 1 )
          s.pack_sign @= eff_bs
          s.pack_exp  @= s.b_exp
          s.pack_sig  @= s.b_sig << b64( 3 )
        elif s.b_is_zero:
          s.use_pack  @= b1( 1 )
          s.pack_sign @= s.a_sign
          s.pack_exp  @= s.a_exp
          s.pack_sig  @= s.a_sig << b64( 3 )
        else:
          sa      = s.a_sig << b64( 3 )
          sb      = s.b_sig << b64( 3 )
          diff_ab = s.a_exp - s.b_exp
          a_ge_b  = ( diff_ab[ 15:16 ] == b1( 0 ) ) & (
            ( diff_ab != b16( 0 ) ) | ( sa >= sb )
          )
          if a_ge_b:
            lg_s = s.a_sign; lg_e = s.a_exp; lg_m = sa
            sm_s = eff_bs;   sm_m = sb
            sh   = zext( s.a_exp - s.b_exp, 64 )
          else:
            lg_s = eff_bs;   lg_e = s.b_exp; lg_m = sb
            sm_s = s.a_sign; sm_m = sa
            sh   = zext( s.b_exp - s.a_exp, 64 )

          if sh >= b64( 60 ):
            sm_al = b64( 1 ) if sm_m != b64( 0 ) else b64( 0 )
          elif sh == b64( 0 ):
            sm_al = sm_m
          else:
            lost  = sm_m & ( ( b64( 1 ) << sh ) - b64( 1 ) )
            sm_al = ( sm_m >> sh ) | (
              b64( 1 ) if lost != b64( 0 ) else b64( 0 )
            )

          if lg_s == sm_s:
            sum_m = lg_m + sm_al
            if ( sum_m & b64( 1 << 56 ) ) != b64( 0 ):
              st_bit      = sum_m & b64( 1 )
              s.pack_sig @= ( sum_m >> b64( 1 ) ) | st_bit
              s.pack_exp @= lg_e + b16( 1 )
            else:
              s.pack_sig @= sum_m
              s.pack_exp @= lg_e
            s.pack_sign @= lg_s
            s.use_pack  @= b1( 1 )
          else:
            diff_m = lg_m - sm_al
            if diff_m == b64( 0 ):
              zs_d = b1( 1 ) if rm == b3( 2 ) else b1( 0 )
              s.direct_res @= (
                ( zext( zs_d, 64 ) << b64( 63 ) ) if dbl == b1( 1 )
                else ( b64( NAN_BOX_PREFIX ) |
                       ( zext( zs_d, 64 ) << b64( 31 ) ) )
              )
            else:
              ne = lg_e
              for _ in range( 56 ):
                if ( diff_m & b64( 1 << 55 ) ) == b64( 0 ):
                  diff_m = diff_m << b64( 1 )
                  ne     = ne - b16( 1 )
              s.pack_sign @= lg_s
              s.pack_exp  @= ne
              s.pack_sig  @= diff_m
              s.use_pack  @= b1( 1 )

      # FMUL & Fused Multiply-Add (FMADD / FMSUB / FNMSUB / FNMADD)

      elif (
        ( op == b5( FPU_MUL    ) ) | ( op == b5( FPU_FMADD  ) ) |
        ( op == b5( FPU_FMSUB  ) ) | ( op == b5( FPU_FNMSUB ) ) |
        ( op == b5( FPU_FNMADD ) )
      ):
        s.match   @= b1( 1 )
        is_fma    = op != b5( FPU_MUL )
        neg_prod  = ( op == b5( FPU_FNMSUB ) ) | ( op == b5( FPU_FNMADD ) )
        neg_c     = ( op == b5( FPU_FMSUB  ) ) | ( op == b5( FPU_FNMADD ) )
        prod_sign = s.a_sign ^ s.b_sign ^ ( b1( 1 ) if neg_prod else b1( 0 ) )
        eff_cs    = s.c_sign ^ ( b1( 1 ) if neg_c else b1( 0 ) )

        ab_inf_zero = (
          ( s.a_is_inf & s.b_is_zero ) | ( s.a_is_zero & s.b_is_inf )
        )
        ab_nan  = s.a_is_nan | s.b_is_nan | ab_inf_zero
        ab_inf  = ( ~ab_nan ) & ( s.a_is_inf  | s.b_is_inf  )
        ab_zero = ( ~ab_nan ) & ( s.a_is_zero | s.b_is_zero )

        p_inf_w = (
          ( ( zext( prod_sign, 64 ) << b64( 63 ) ) |
            b64( 0x7FF0000000000000 ) )
          if dbl == b1( 1 ) else
          ( b64( NAN_BOX_PREFIX ) | ( zext( prod_sign, 64 ) << b64( 31 ) ) |
            b64( 0x7F800000 ) )
        )
        c_inf_w = (
          ( ( zext( eff_cs, 64 ) << b64( 63 ) ) | b64( 0x7FF0000000000000 ) )
          if dbl == b1( 1 ) else
          ( b64( NAN_BOX_PREFIX ) | ( zext( eff_cs, 64 ) << b64( 31 ) ) |
            b64( 0x7F800000 ) )
        )

        if ab_nan | ( is_fma & s.c_is_nan ):
          s.direct_res @= qnan
          if (
            s.a_is_snan | s.b_is_snan |
            ( is_fma & s.c_is_snan ) | ab_inf_zero
          ):
            s.direct_fflags @= b5( FFLAG_NV )
        elif ab_inf:
          if is_fma & s.c_is_inf & ( prod_sign != eff_cs ):
            s.direct_res    @= qnan
            s.direct_fflags @= b5( FFLAG_NV )
          else:
            s.direct_res @= p_inf_w
        elif is_fma & s.c_is_inf:
          s.direct_res @= c_inf_w
        elif ab_zero:
          if is_fma & ( ~s.c_is_zero ):
            s.use_pack  @= b1( 1 )
            s.pack_sign @= eff_cs
            s.pack_exp  @= s.c_exp
            s.pack_sig  @= s.c_sig << b64( 3 )
          else:
            if is_fma:
              zs = (
                ( prod_sign | eff_cs )
                if rm == b3( 2 ) else ( prod_sign & eff_cs )
              )
            else:
              zs = prod_sign
            s.direct_res @= (
              ( zext( zs, 64 ) << b64( 63 ) ) if dbl == b1( 1 )
              else ( b64( NAN_BOX_PREFIX ) | ( zext( zs, 64 ) << b64( 31 ) ) )
            )
        else:
          # Exact 53x53 -> 106-bit product via 32x32 partial products
          alo = s.a_sig & b64( 0xFFFFFFFF )
          ahi = s.a_sig >> b64( 32 )
          blo = s.b_sig & b64( 0xFFFFFFFF )
          bhi = s.b_sig >> b64( 32 )

          pp0 = alo * blo
          pp1 = alo * bhi
          pp2 = ahi * blo
          pp3 = ahi * bhi

          mid = (
            ( pp0 >> b64( 32 ) ) +
            ( pp1 & b64( 0xFFFFFFFF ) ) +
            ( pp2 & b64( 0xFFFFFFFF ) )
          )
          plo = (
            ( pp0 & b64( 0xFFFFFFFF ) ) |
            ( ( mid & b64( 0xFFFFFFFF ) ) << b64( 32 ) )
          )
          phi = (
            pp3 + ( pp1 >> b64( 32 ) ) +
            ( pp2 >> b64( 32 ) ) + ( mid >> b64( 32 ) )
          )

          if ( ~is_fma ) | s.c_is_zero:
            if ( phi & b64( 1 << 41 ) ) != b64( 0 ):
              st_p = (
                b64( 1 ) if ( plo & b64( ( 1 << 50 ) - 1 ) ) != b64( 0 )
                else b64( 0 )
              )
              pm = ( phi << b64( 14 ) ) | ( plo >> b64( 50 ) ) | st_p
              pe = s.a_exp + s.b_exp + b16( 1 )
            else:
              st_p = (
                b64( 1 ) if ( plo & b64( ( 1 << 49 ) - 1 ) ) != b64( 0 )
                else b64( 0 )
              )
              pm = ( phi << b64( 15 ) ) | ( plo >> b64( 49 ) ) | st_p
              pe = s.a_exp + s.b_exp
            s.use_pack  @= b1( 1 )
            s.pack_sign @= prod_sign
            s.pack_exp  @= pe
            s.pack_sig  @= pm
          else:
            # Single-rounded IEEE-754 FMA (MSB at bit 106 = hi[42])
            if ( phi & b64( 1 << 41 ) ) != b64( 0 ):
              p_hi = ( phi << b64( 1 ) ) | ( plo >> b64( 63 ) )
              p_lo = plo << b64( 1 )
              pe   = s.a_exp + s.b_exp + b16( 1 )
            else:
              p_hi = ( phi << b64( 2 ) ) | ( plo >> b64( 62 ) )
              p_lo = plo << b64( 2 )
              pe   = s.a_exp + s.b_exp

            c_hi    = s.c_sig >> b64( 10 )
            c_lo    = s.c_sig << b64( 54 )
            diff_pc = pe - s.c_exp
            p_ge_c  = ( diff_pc[ 15:16 ] == b1( 0 ) ) & (
              ( diff_pc != b16( 0 ) ) |
              ( p_hi > c_hi ) |
              ( ( p_hi == c_hi ) & ( p_lo >= c_lo ) )
            )
            if p_ge_c:
              lg_s = prod_sign; lg_e = pe;      lg_hi = p_hi; lg_lo = p_lo
              sm_s = eff_cs;    sm_hi = c_hi;   sm_lo = c_lo
              sh   = zext( pe - s.c_exp, 64 )
            else:
              lg_s = eff_cs;    lg_e = s.c_exp; lg_hi = c_hi; lg_lo = c_lo
              sm_s = prod_sign; sm_hi = p_hi;   sm_lo = p_lo
              sh   = zext( s.c_exp - pe, 64 )

            if sh >= b64( 108 ):
              sm_al_hi = b64( 0 )
              sm_al_lo = b64( 0 )
              sm_st    = (
                b64( 1 ) if ( sm_hi != b64( 0 ) ) | ( sm_lo != b64( 0 ) )
                else b64( 0 )
              )
            elif sh == b64( 0 ):
              sm_al_hi = sm_hi
              sm_al_lo = sm_lo
              sm_st    = b64( 0 )
            elif sh < b64( 64 ):
              lost     = sm_lo & ( ( b64( 1 ) << sh ) - b64( 1 ) )
              sm_st    = b64( 1 ) if lost != b64( 0 ) else b64( 0 )
              sm_al_lo = ( sm_lo >> sh ) | ( sm_hi << ( b64( 64 ) - sh ) )
              sm_al_hi = sm_hi >> sh
            else:
              sh2     = sh - b64( 64 )
              lost_hi = (
                b64( 0 ) if sh2 == b64( 0 )
                else ( sm_hi & ( ( b64( 1 ) << sh2 ) - b64( 1 ) ) )
              )
              sm_st = (
                b64( 1 ) if ( sm_lo != b64( 0 ) ) | ( lost_hi != b64( 0 ) )
                else b64( 0 )
              )
              sm_al_lo = sm_hi >> sh2
              sm_al_hi = b64( 0 )

            if lg_s == sm_s:
              res_lo = lg_lo + sm_al_lo
              cry    = b64( 1 ) if res_lo < lg_lo else b64( 0 )
              res_hi = lg_hi + sm_al_hi + cry
              res_st = sm_st
              ne     = lg_e
              if ( res_hi & b64( 1 << 43 ) ) != b64( 0 ):
                res_st = res_st | ( res_lo & b64( 1 ) )
                res_lo = ( res_lo >> b64( 1 ) ) | ( res_hi << b64( 63 ) )
                res_hi = res_hi >> b64( 1 )
                ne     = ne + b16( 1 )
              st_f = (
                b64( 1 )
                if ( ( res_lo & b64( ( 1 << 51 ) - 1 ) ) != b64( 0 ) ) |
                   ( res_st != b64( 0 ) )
                else b64( 0 )
              )
              s.pack_sig  @= (
                ( res_hi << b64( 13 ) ) | ( res_lo >> b64( 51 ) ) | st_f
              )
              s.pack_exp  @= ne
              s.pack_sign @= lg_s
              s.use_pack  @= b1( 1 )
            else:
              sub_lo = sm_al_lo + sm_st
              brw1   = (
                b64( 1 ) if ( sm_st != b64( 0 ) ) & ( sub_lo == b64( 0 ) )
                else b64( 0 )
              )
              brw2   = b64( 1 ) if lg_lo < sub_lo else b64( 0 )
              res_lo = lg_lo - sub_lo
              res_hi = lg_hi - sm_al_hi - brw1 - brw2
              res_st = sm_st
              is_z   = ( res_hi == b64( 0 ) ) & ( res_lo == b64( 0 ) ) & \
                       ( res_st == b64( 0 ) )
              if is_z:
                zs_c = b1( 1 ) if rm == b3( 2 ) else b1( 0 )
                s.direct_res @= (
                  ( zext( zs_c, 64 ) << b64( 63 ) ) if dbl == b1( 1 )
                  else ( b64( NAN_BOX_PREFIX ) |
                         ( zext( zs_c, 64 ) << b64( 31 ) ) )
                )
              else:
                ne = lg_e
                if res_hi == b64( 0 ):
                  res_hi = res_lo
                  res_lo = b64( 0 )
                  ne     = ne - b16( 64 )
                for _ in range( 64 ):
                  if ( res_hi & b64( 0xFFFFF80000000000 ) ) != b64( 0 ):
                    res_st = res_st | ( res_lo & b64( 1 ) )
                    res_lo = ( res_lo >> b64( 1 ) ) | ( res_hi << b64( 63 ) )
                    res_hi = res_hi >> b64( 1 )
                    ne     = ne + b16( 1 )
                  elif ( res_hi & b64( 1 << 42 ) ) == b64( 0 ):
                    res_hi = ( res_hi << b64( 1 ) ) | ( res_lo >> b64( 63 ) )
                    res_lo = res_lo << b64( 1 )
                    ne     = ne - b16( 1 )
                st_f = (
                  b64( 1 )
                  if ( ( res_lo & b64( ( 1 << 51 ) - 1 ) ) != b64( 0 ) ) |
                     ( res_st != b64( 0 ) )
                  else b64( 0 )
                )
                s.pack_sig  @= (
                  ( res_hi << b64( 13 ) ) | ( res_lo >> b64( 51 ) ) | st_f
                )
                s.pack_exp  @= ne
                s.pack_sign @= lg_s
                s.use_pack  @= b1( 1 )

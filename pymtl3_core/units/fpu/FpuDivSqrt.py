"""
==========================================================================
FpuDivSqrt.py
==========================================================================
Iterative restoring 56-cycle IEEE-754 `FDIV.{S,D}` and `FSQRT.{S,D}`
engine. Special cases (NaN, Inf, zero, negative sqrt) complete
combinationally in 1 cycle; normal inputs run the bit-by-bit restoring
loop and emit a normalized 56-bit significand to `FpuPack`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ...isa.defs import (
  CANONICAL_QNAN_F32,
  CANONICAL_QNAN_F64,
  FFLAG_DZ,
  FFLAG_NV,
  FPU_DIV,
  FPU_SQRT,
  NAN_BOX_PREFIX,
)

#-------------------------------------------------------------------------
# FpuDivSqrt
#-------------------------------------------------------------------------

class FpuDivSqrt( Component ):

  def construct( s ):
    s.req_val   = InPort ( Bits1  )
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

    s.match         = OutPort( Bits1  )
    s.direct_res    = OutPort( Bits64 )
    s.direct_fflags = OutPort( Bits5  )
    s.busy          = OutPort( Bits1  )
    s.starting      = OutPort( Bits1  )
    s.iter_done     = OutPort( Bits1  )
    s.out_dbl       = OutPort( Bits1  )
    s.out_rm        = OutPort( Bits3  )
    s.out_sign      = OutPort( Bits1  )
    s.out_exp       = OutPort( Bits16 )
    s.out_sig       = OutPort( Bits64 )

    # Sequential state

    s.busy_r      = Wire( Bits1  )
    s.is_sqrt_r   = Wire( Bits1  )
    s.is_dbl_r    = Wire( Bits1  )
    s.res_rm_r    = Wire( Bits3  )
    s.iter_cnt    = Wire( Bits7  )
    s.res_sign_r  = Wire( Bits1  )
    s.res_exp_r   = Wire( Bits16 )
    s.div_rem     = Wire( Bits64 )
    s.div_den     = Wire( Bits64 )
    s.div_quo     = Wire( Bits64 )
    s.sqrt_rem    = Wire( Bits64 )
    s.sqrt_root   = Wire( Bits64 )
    s.sqrt_rad    = Wire( Bits64 )
    s.iter_done_r = Wire( Bits1  )

    # Launch control wires

    s.start_div  = Wire( Bits1  )
    s.start_sqrt = Wire( Bits1  )
    s.init_sign  = Wire( Bits1  )
    s.init_exp   = Wire( Bits16 )
    s.init_num   = Wire( Bits64 )
    s.init_den   = Wire( Bits64 )

    s.busy      //= s.busy_r
    s.iter_done //= s.iter_done_r
    s.out_dbl   //= s.is_dbl_r
    s.out_rm    //= s.res_rm_r
    s.out_sign  //= s.res_sign_r
    s.out_exp   //= s.res_exp_r

    @update
    def up_divsqrt_comb():
      op  = s.op
      dbl = s.is_double

      qnan = (
        b64( CANONICAL_QNAN_F64 )
        if dbl == b1( 1 ) else b64( CANONICAL_QNAN_F32 )
      )

      s.match         @= b1( 0 )
      s.direct_res    @= b64( 0 )
      s.direct_fflags @= b5( 0 )
      s.start_div     @= b1( 0 )
      s.start_sqrt    @= b1( 0 )
      s.init_sign     @= b1( 0 )
      s.init_exp      @= b16( 0 )
      s.init_num      @= b64( 0 )
      s.init_den      @= b64( 0 )

      if op == b5( FPU_DIV ):
        s.match @= b1( 1 )
        ds = s.a_sign ^ s.b_sign
        inf_w = (
          ( ( zext( ds, 64 ) << b64( 63 ) ) | b64( 0x7FF0000000000000 ) )
          if dbl == b1( 1 ) else
          ( b64( NAN_BOX_PREFIX ) | ( zext( ds, 64 ) << b64( 31 ) ) |
            b64( 0x7F800000 ) )
        )
        zero_w = (
          ( zext( ds, 64 ) << b64( 63 ) ) if dbl == b1( 1 )
          else ( b64( NAN_BOX_PREFIX ) | ( zext( ds, 64 ) << b64( 31 ) ) )
        )
        if (
          s.a_is_nan | s.b_is_nan |
          ( s.a_is_inf & s.b_is_inf ) | ( s.a_is_zero & s.b_is_zero )
        ):
          s.direct_res @= qnan
          if (
            s.a_is_snan | s.b_is_snan |
            ( s.a_is_inf & s.b_is_inf ) | ( s.a_is_zero & s.b_is_zero )
          ):
            s.direct_fflags @= b5( FFLAG_NV )
        elif s.a_is_inf | s.b_is_zero:
          s.direct_res @= inf_w
          if ( ~s.a_is_inf ) & s.b_is_zero:
            s.direct_fflags @= b5( FFLAG_DZ )
        elif s.a_is_zero | s.b_is_inf:
          s.direct_res @= zero_w
        else:
          s.start_div @= s.req_val & ( ~s.busy_r )
          s.init_sign @= ds
          if s.a_sig < s.b_sig:
            s.init_exp @= s.a_exp - s.b_exp - b16( 1 )
            s.init_num @= s.a_sig << b64( 1 )
          else:
            s.init_exp @= s.a_exp - s.b_exp
            s.init_num @= s.a_sig
          s.init_den @= s.b_sig

      elif op == b5( FPU_SQRT ):
        s.match @= b1( 1 )
        if s.a_is_nan:
          s.direct_res @= qnan
          if s.a_is_snan:
            s.direct_fflags @= b5( FFLAG_NV )
        elif s.a_is_zero:
          s.direct_res @= (
            ( zext( s.a_sign, 64 ) << b64( 63 ) ) if dbl == b1( 1 )
            else ( b64( NAN_BOX_PREFIX ) |
                   ( zext( s.a_sign, 64 ) << b64( 31 ) ) )
          )
        elif s.a_sign == b1( 1 ):
          s.direct_res    @= qnan
          s.direct_fflags @= b5( FFLAG_NV )
        elif s.a_is_inf:
          s.direct_res @= (
            b64( 0x7FF0000000000000 ) if dbl == b1( 1 )
            else ( b64( NAN_BOX_PREFIX ) | b64( 0x7F800000 ) )
          )
        else:
          s.start_sqrt @= s.req_val & ( ~s.busy_r )
          s.init_sign  @= b1( 0 )
          if s.a_exp[ 0:1 ] == b1( 1 ):
            even_exp = s.a_exp - b16( 1 )
            rad      = s.a_sig << b64( 3 )
          else:
            even_exp = s.a_exp
            rad      = s.a_sig << b64( 2 )
          s.init_exp @= sext( even_exp[ 1:16 ], 16 )
          s.init_num @= rad

      s.starting @= s.start_div | s.start_sqrt

      raw_sig = s.sqrt_root if s.is_sqrt_r == b1( 1 ) else s.div_quo
      rem_nz  = (
        ( s.sqrt_rem != b64( 0 ) )
        if s.is_sqrt_r == b1( 1 ) else ( s.div_rem != b64( 0 ) )
      )
      s.out_sig @= raw_sig | ( b64( 1 ) if rem_nz else b64( 0 ) )

    @update_ff
    def up_divsqrt_ff():
      if s.reset:
        s.busy_r      <<= b1( 0 )
        s.iter_done_r <<= b1( 0 )
        s.iter_cnt    <<= b7( 0 )
        s.is_sqrt_r   <<= b1( 0 )
        s.is_dbl_r    <<= b1( 1 )
        s.res_rm_r    <<= b3( 0 )
        s.res_sign_r  <<= b1( 0 )
        s.res_exp_r   <<= b16( 0 )
        s.div_rem     <<= b64( 0 )
        s.div_den     <<= b64( 0 )
        s.div_quo     <<= b64( 0 )
        s.sqrt_rem    <<= b64( 0 )
        s.sqrt_root   <<= b64( 0 )
        s.sqrt_rad    <<= b64( 0 )
      else:
        s.iter_done_r <<= b1( 0 )
        if ( ~s.busy_r ) & s.start_div:
          s.busy_r     <<= b1( 1 )
          s.is_sqrt_r  <<= b1( 0 )
          s.is_dbl_r   <<= s.is_double
          s.res_rm_r   <<= s.rm
          s.res_sign_r <<= s.init_sign
          s.res_exp_r  <<= s.init_exp
          s.div_rem    <<= s.init_num
          s.div_den    <<= s.init_den
          s.div_quo    <<= b64( 0 )
          s.iter_cnt   <<= b7( 56 )
        elif ( ~s.busy_r ) & s.start_sqrt:
          s.busy_r     <<= b1( 1 )
          s.is_sqrt_r  <<= b1( 1 )
          s.is_dbl_r   <<= s.is_double
          s.res_rm_r   <<= s.rm
          s.res_sign_r <<= b1( 0 )
          s.res_exp_r  <<= s.init_exp
          s.sqrt_rem   <<= b64( 0 )
          s.sqrt_root  <<= b64( 0 )
          s.sqrt_rad   <<= s.init_num
          s.iter_cnt   <<= b7( 56 )
        elif s.busy_r:
          if s.is_sqrt_r == b1( 0 ):
            if s.div_rem >= s.div_den:
              s.div_quo <<= ( s.div_quo << b64( 1 ) ) | b64( 1 )
              s.div_rem <<= ( s.div_rem - s.div_den ) << b64( 1 )
            else:
              s.div_quo <<= s.div_quo << b64( 1 )
              s.div_rem <<= s.div_rem << b64( 1 )
          else:
            next_rem = (
              ( s.sqrt_rem << b64( 2 ) ) |
              ( ( s.sqrt_rad >> b64( 54 ) ) & b64( 3 ) )
            )
            trial       = ( s.sqrt_root << b64( 2 ) ) | b64( 1 )
            s.sqrt_rad <<= s.sqrt_rad << b64( 2 )
            if next_rem >= trial:
              s.sqrt_rem  <<= next_rem - trial
              s.sqrt_root <<= ( s.sqrt_root << b64( 1 ) ) | b64( 1 )
            else:
              s.sqrt_rem  <<= next_rem
              s.sqrt_root <<= s.sqrt_root << b64( 1 )

          if s.iter_cnt == b7( 1 ):
            s.busy_r      <<= b1( 0 )
            s.iter_done_r <<= b1( 1 )
            s.iter_cnt    <<= b7( 0 )
          else:
            s.iter_cnt    <<= s.iter_cnt - b7( 1 )

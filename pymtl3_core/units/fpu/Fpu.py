"""
==========================================================================
Fpu.py
==========================================================================
Modular PyMTL3 IEEE-754 single-precision (RV64F, NaN-boxed) and
double-precision (RV64D) Floating-Point Unit.

Structural composition (strictly acyclic DAG, all signals <= 64 bits):
  - `unpack_a/b/c` (`FpuUnpack`): NaN-box validation & subnormal norm
  - `cmp_cvt` (`FpuCmpCvt`): moves, sign-inject, compare, min/max, cvt
  - `add_mul` (`FpuAddMul`): `FADD`/`FSUB`, `FMUL`, single-rounded FMA
  - `div_sqrt` (`FpuDivSqrt`): 56-cycle iterative restoring `FDIV`/`FSQRT`
  - `pack` (`FpuPack`): shared 5-mode IEEE-754 rounder & NaN-box packer

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from .FpuAddMul import FpuAddMul
from .FpuCmpCvt import FpuCmpCvt
from .FpuDivSqrt import FpuDivSqrt
from .FpuPack import FpuPack
from .FpuUnpack import FpuUnpack

#-------------------------------------------------------------------------
# Fpu
#-------------------------------------------------------------------------

class Fpu( Component ):

  def construct( s ):
    s.req_val   = InPort ( Bits1  )
    s.op        = InPort ( Bits5  )
    s.is_double = InPort ( Bits1  )
    s.rm        = InPort ( Bits3  )
    s.a         = InPort ( Bits64 )
    s.b         = InPort ( Bits64 )
    s.c         = InPort ( Bits64 )

    s.resp_val  = OutPort( Bits1  )
    s.out       = OutPort( Bits64 )
    s.fflags    = OutPort( Bits5  )

    # Subunits

    s.unpack_a = FpuUnpack()
    s.unpack_b = FpuUnpack()
    s.unpack_c = FpuUnpack()
    s.cmp_cvt  = FpuCmpCvt()
    s.add_mul  = FpuAddMul()
    s.div_sqrt = FpuDivSqrt()
    s.pack     = FpuPack()

    # Unpackers

    s.unpack_a.in_       //= s.a
    s.unpack_a.is_double //= s.is_double
    s.unpack_b.in_       //= s.b
    s.unpack_b.is_double //= s.is_double
    s.unpack_c.in_       //= s.c
    s.unpack_c.is_double //= s.is_double

    # Compare / Move / Convert

    s.cmp_cvt.op         //= s.op
    s.cmp_cvt.is_double  //= s.is_double
    s.cmp_cvt.rm         //= s.rm
    s.cmp_cvt.a          //= s.a
    s.cmp_cvt.b          //= s.b
    s.cmp_cvt.a_box_ok   //= s.unpack_a.box_ok
    s.cmp_cvt.a_sign     //= s.unpack_a.sign
    s.cmp_cvt.a_raw_frac //= s.unpack_a.raw_frac
    s.cmp_cvt.a_is_nan   //= s.unpack_a.is_nan
    s.cmp_cvt.a_is_snan  //= s.unpack_a.is_snan
    s.cmp_cvt.a_is_inf   //= s.unpack_a.is_inf
    s.cmp_cvt.a_is_zero  //= s.unpack_a.is_zero
    s.cmp_cvt.a_is_sub   //= s.unpack_a.is_sub
    s.cmp_cvt.a_sig      //= s.unpack_a.sig
    s.cmp_cvt.a_exp      //= s.unpack_a.exp
    s.cmp_cvt.b_sign     //= s.unpack_b.sign
    s.cmp_cvt.b_is_nan   //= s.unpack_b.is_nan
    s.cmp_cvt.b_is_snan  //= s.unpack_b.is_snan
    s.cmp_cvt.b_is_zero  //= s.unpack_b.is_zero

    # Add / Sub / Mul / FMA

    s.add_mul.op        //= s.op
    s.add_mul.is_double //= s.is_double
    s.add_mul.rm        //= s.rm
    s.add_mul.a_sign    //= s.unpack_a.sign
    s.add_mul.a_is_nan  //= s.unpack_a.is_nan
    s.add_mul.a_is_snan //= s.unpack_a.is_snan
    s.add_mul.a_is_inf  //= s.unpack_a.is_inf
    s.add_mul.a_is_zero //= s.unpack_a.is_zero
    s.add_mul.a_sig     //= s.unpack_a.sig
    s.add_mul.a_exp     //= s.unpack_a.exp
    s.add_mul.b_sign    //= s.unpack_b.sign
    s.add_mul.b_is_nan  //= s.unpack_b.is_nan
    s.add_mul.b_is_snan //= s.unpack_b.is_snan
    s.add_mul.b_is_inf  //= s.unpack_b.is_inf
    s.add_mul.b_is_zero //= s.unpack_b.is_zero
    s.add_mul.b_sig     //= s.unpack_b.sig
    s.add_mul.b_exp     //= s.unpack_b.exp
    s.add_mul.c_sign    //= s.unpack_c.sign
    s.add_mul.c_is_nan  //= s.unpack_c.is_nan
    s.add_mul.c_is_snan //= s.unpack_c.is_snan
    s.add_mul.c_is_inf  //= s.unpack_c.is_inf
    s.add_mul.c_is_zero //= s.unpack_c.is_zero
    s.add_mul.c_sig     //= s.unpack_c.sig
    s.add_mul.c_exp     //= s.unpack_c.exp

    # Iterative FDIV / FSQRT

    s.div_sqrt.req_val   //= s.req_val
    s.div_sqrt.op        //= s.op
    s.div_sqrt.is_double //= s.is_double
    s.div_sqrt.rm        //= s.rm
    s.div_sqrt.a_sign    //= s.unpack_a.sign
    s.div_sqrt.a_is_nan  //= s.unpack_a.is_nan
    s.div_sqrt.a_is_snan //= s.unpack_a.is_snan
    s.div_sqrt.a_is_inf  //= s.unpack_a.is_inf
    s.div_sqrt.a_is_zero //= s.unpack_a.is_zero
    s.div_sqrt.a_sig     //= s.unpack_a.sig
    s.div_sqrt.a_exp     //= s.unpack_a.exp
    s.div_sqrt.b_sign    //= s.unpack_b.sign
    s.div_sqrt.b_is_nan  //= s.unpack_b.is_nan
    s.div_sqrt.b_is_snan //= s.unpack_b.is_snan
    s.div_sqrt.b_is_inf  //= s.unpack_b.is_inf
    s.div_sqrt.b_is_zero //= s.unpack_b.is_zero
    s.div_sqrt.b_sig     //= s.unpack_b.sig
    s.div_sqrt.b_exp     //= s.unpack_b.exp

    # Shared packer input mux

    @update
    def up_pack_mux():
      if s.div_sqrt.iter_done == b1( 1 ):
        s.pack.is_double @= s.div_sqrt.out_dbl
        s.pack.rm        @= s.div_sqrt.out_rm
        s.pack.sign      @= s.div_sqrt.out_sign
        s.pack.exp       @= s.div_sqrt.out_exp
        s.pack.sig       @= s.div_sqrt.out_sig
      elif s.cmp_cvt.match == b1( 1 ):
        s.pack.is_double @= s.cmp_cvt.pack_dbl
        s.pack.rm        @= s.rm
        s.pack.sign      @= s.cmp_cvt.pack_sign
        s.pack.exp       @= s.cmp_cvt.pack_exp
        s.pack.sig       @= s.cmp_cvt.pack_sig
      else:
        s.pack.is_double @= s.is_double
        s.pack.rm        @= s.rm
        s.pack.sign      @= s.add_mul.pack_sign
        s.pack.exp       @= s.add_mul.pack_exp
        s.pack.sig       @= s.add_mul.pack_sig

    # Output response mux

    @update
    def up_out_mux():
      if s.div_sqrt.iter_done == b1( 1 ):
        s.resp_val @= b1( 1 )
        s.out      @= s.pack.out
        s.fflags   @= s.pack.fflags
      elif s.req_val & ( ~s.div_sqrt.busy ) & ( ~s.div_sqrt.starting ):
        s.resp_val @= b1( 1 )
        if s.cmp_cvt.match == b1( 1 ):
          s.out @= (
            s.pack.out if s.cmp_cvt.use_pack == b1( 1 )
            else s.cmp_cvt.direct_res
          )
          s.fflags @= (
            s.pack.fflags if s.cmp_cvt.use_pack == b1( 1 )
            else s.cmp_cvt.direct_fflags
          )
        elif s.add_mul.match == b1( 1 ):
          s.out @= (
            s.pack.out if s.add_mul.use_pack == b1( 1 )
            else s.add_mul.direct_res
          )
          s.fflags @= (
            s.pack.fflags if s.add_mul.use_pack == b1( 1 )
            else s.add_mul.direct_fflags
          )
        else:
          s.out    @= s.div_sqrt.direct_res
          s.fflags @= s.div_sqrt.direct_fflags
      else:
        s.resp_val @= b1( 0 )
        s.out      @= b64( 0 )
        s.fflags   @= b5( 0 )

  #-----------------------------------------------------------------------
  # line_trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.div_sqrt.iter_done ):
      return "fp* "
    if int( s.div_sqrt.busy ):
      return "#   "
    if int( s.resp_val ):
      return f"op{int( s.op ):02d}"
    return "    "

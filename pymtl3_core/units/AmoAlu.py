"""
==========================================================================
AmoAlu.py
==========================================================================
Pure combinational RV64A Atomic Memory Operation (AMO) ALU supporting all
nine AMO operations (`SWAP`, `ADD`, `XOR`, `AND`, `OR`, `MIN`, `MAX`,
`MINU`, `MAXU`) in both 32-bit (`is_w32 = 1`) and 64-bit (`is_w32 = 0`)
widths.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..isa.defs import (
  AMO_ADD,
  AMO_AND,
  AMO_MAX,
  AMO_MAXU,
  AMO_MIN,
  AMO_MINU,
  AMO_OR,
  AMO_SWAP,
  AMO_XOR,
)

#-------------------------------------------------------------------------
# AmoAlu
#-------------------------------------------------------------------------

class AmoAlu( Component ):

  def construct( s ):
    s.amo_op  = InPort ( Bits5  )
    s.is_w32  = InPort ( Bits1  )
    s.old_val = InPort ( Bits64 )
    s.src_val = InPort ( Bits64 )

    s.new_val = OutPort( Bits64 )

    @update
    def up_amo():
      op = s.amo_op
      if s.is_w32 == b1( 1 ):
        oa    = sext( s.old_val[ 0:32 ], 64 )
        ob    = sext( s.src_val[ 0:32 ], 64 )
        oa_u  = zext( trunc( s.old_val, 32 ), 64 )
        ob_u  = zext( trunc( s.src_val, 32 ), 64 )
      else:
        oa    = s.old_val
        ob    = s.src_val
        oa_u  = s.old_val
        ob_u  = s.src_val

      oa_neg = oa[ 63:64 ]
      ob_neg = ob[ 63:64 ]
      if oa_neg != ob_neg:
        s_lt = oa_neg == b1( 1 )
      else:
        s_lt = oa < ob
      u_lt = oa_u < ob_u

      res = ob
      if   op == b5( AMO_SWAP ): res = ob
      elif op == b5( AMO_ADD  ): res = oa + ob
      elif op == b5( AMO_XOR  ): res = oa ^ ob
      elif op == b5( AMO_AND  ): res = oa & ob
      elif op == b5( AMO_OR   ): res = oa | ob
      elif op == b5( AMO_MIN  ): res = oa if s_lt else ob
      elif op == b5( AMO_MAX  ): res = ob if s_lt else oa
      elif op == b5( AMO_MINU ): res = oa if u_lt else ob
      elif op == b5( AMO_MAXU ): res = ob if u_lt else oa

      if s.is_w32 == b1( 1 ):
        s.new_val @= zext( trunc( res, 32 ), 64 )
      else:
        s.new_val @= res

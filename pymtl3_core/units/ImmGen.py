"""
==========================================================================
ImmGen.py
==========================================================================
Pure combinational RV64 immediate extractor (`I`, `S`, `B`, `U`, and `J`
formats), sign-extended to 64 bits.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# ImmGen
#-------------------------------------------------------------------------

class ImmGen( Component ):

  def construct( s ):
    s.inst  = InPort ( Bits32 )

    s.imm_i = OutPort( Bits64 )
    s.imm_s = OutPort( Bits64 )
    s.imm_b = OutPort( Bits64 )
    s.imm_u = OutPort( Bits64 )
    s.imm_j = OutPort( Bits64 )

    @update
    def up_imm():
      inst   = s.inst
      raw_s  = concat( inst[ 25:32 ], inst[ 7:12 ] )
      raw_b  = concat(
        inst[ 31:32 ], inst[ 7:8 ], inst[ 25:31 ],
        inst[ 8:12 ], b1( 0 )
      )
      raw_u  = concat( inst[ 12:32 ], b12( 0 ) )
      raw_j  = concat(
        inst[ 31:32 ], inst[ 12:20 ], inst[ 20:21 ],
        inst[ 21:31 ], b1( 0 )
      )
      s.imm_i @= sext( inst[ 20:32 ], 64 )
      s.imm_s @= sext( raw_s, 64 )
      s.imm_b @= sext( raw_b, 64 )
      s.imm_u @= sext( raw_u, 64 )
      s.imm_j @= sext( raw_j, 64 )

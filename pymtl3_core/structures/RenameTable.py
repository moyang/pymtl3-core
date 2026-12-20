"""
==========================================================================
RenameTable.py
==========================================================================
Speculative Integer (RAT) and Floating-Point (FRAT) Register Alias Table
for superscalar out-of-order RISC-V processors.

Maps each architectural register (`x1..x31`, `f0..f31`) to the ROB tag of
its youngest in-flight writer (`x0` is never renamed). Supports:
  - Layer-0 registered table outputs (`rat_valid`/`rat_tag` and
    `frat_valid`/`frat_tag`) for zero-cycle combinational rename reads.
  - W-wide in-order commit clear (clears entry iff the stored ROB tag
    matches the committing instruction and no younger dispatch overwrites
    the same register in the same cycle).
  - W-wide in-order dispatch allocation (younger lane overrides older lane
    and beats same-cycle commit clear on the same register).
  - Single-cycle exact reconstruction from surviving ROB entries on eager
    out-of-order branch misprediction (`recover_en`).
  - Single-cycle full flush on traps / serializing instructions (`flush`).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# RenameTable
#-------------------------------------------------------------------------

class RenameTable( Component ):

  def construct( s, width: int = 5, rob_size: int = 32 ):
    assert 1 <= width <= 8
    assert rob_size in ( 16, 32, 64 )

    tag_bits = rob_size.bit_length() - 1
    cnt_bits = rob_size.bit_length()
    RobTagT  = mk_bits( tag_bits )
    RobCntT  = mk_bits( cnt_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Flush & 1-cycle ROB recovery
    s.flush        = InPort( Bits1   )
    s.recover_en   = InPort( Bits1   )
    s.recover_head = InPort( RobTagT )
    s.recover_cnt  = InPort( RobCntT )
    s.rob_rd       = [ InPort( Bits5 ) for _ in range( rob_size ) ]
    s.rob_we_x     = [ InPort( Bits1 ) for _ in range( rob_size ) ]
    s.rob_we_f     = [ InPort( Bits1 ) for _ in range( rob_size ) ]

    # W-wide commit clear ports
    s.commit_en    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.commit_we_x  = [ InPort( Bits1   ) for _ in range( width ) ]
    s.commit_we_f  = [ InPort( Bits1   ) for _ in range( width ) ]
    s.commit_rd    = [ InPort( Bits5   ) for _ in range( width ) ]
    s.commit_rob   = [ InPort( RobTagT ) for _ in range( width ) ]

    # W-wide in-order dispatch allocation ports
    s.disp_en      = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_we_x    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_we_f    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_rd      = [ InPort( Bits5   ) for _ in range( width ) ]
    s.disp_rob     = [ InPort( RobTagT ) for _ in range( width ) ]

    # Registered table state outputs (Layer 0 — zero combinational inputs)
    s.rat_valid    = [ OutPort( Bits1   ) for _ in range( 32 ) ]
    s.rat_tag      = [ OutPort( RobTagT ) for _ in range( 32 ) ]
    s.frat_valid   = [ OutPort( Bits1   ) for _ in range( 32 ) ]
    s.frat_tag     = [ OutPort( RobTagT ) for _ in range( 32 ) ]

    #---------------------------------------------------------------------
    # Internal Storage
    #---------------------------------------------------------------------

    s.i_valid = [ Wire( Bits1   ) for _ in range( 32 ) ]
    s.i_tag   = [ Wire( RobTagT ) for _ in range( 32 ) ]
    s.f_valid = [ Wire( Bits1   ) for _ in range( 32 ) ]
    s.f_tag   = [ Wire( RobTagT ) for _ in range( 32 ) ]

    #---------------------------------------------------------------------
    # 0. Registered Outputs
    #---------------------------------------------------------------------

    @update
    def up_out():
      for r in range( 32 ):
        s.rat_valid[ r ]  @= s.i_valid[ r ]
        s.rat_tag[ r ]    @= s.i_tag[ r ]
        s.frat_valid[ r ] @= s.f_valid[ r ]
        s.frat_tag[ r ]   @= s.f_tag[ r ]

    #---------------------------------------------------------------------
    # 1. Sequential Flush, ROB Recovery, Commit Clear & Dispatch Rename
    #---------------------------------------------------------------------

    @update_ff
    def up_rat_ff():
      if s.reset | s.flush:
        for r in range( 32 ):
          s.i_valid[ r ] <<= b1( 0 )
          s.f_valid[ r ] <<= b1( 0 )
          if s.reset:
            s.i_tag[ r ] <<= RobTagT( 0 )
            s.f_tag[ r ] <<= RobTagT( 0 )
      elif s.recover_en == b1( 1 ):
        # Exact 1-cycle reconstruction by replaying surviving ROB entries
        for r in range( 32 ):
          s.i_valid[ r ] <<= b1( 0 )
          s.f_valid[ r ] <<= b1( 0 )
        for k in range( rob_size ):
          if RobCntT( k ) < s.recover_cnt:
            ri   = s.recover_head + RobTagT( k )
            rd_r = s.rob_rd[ ri ]
            if s.rob_we_x[ ri ] & ( rd_r != b5( 0 ) ):
              s.i_valid[ rd_r ] <<= b1( 1 )
              s.i_tag[ rd_r ]   <<= ri
            if s.rob_we_f[ ri ] == b1( 1 ):
              s.f_valid[ rd_r ] <<= b1( 1 )
              s.f_tag[ rd_r ]   <<= ri
      else:
        # 1. Clear mappings owned by committing ROB entries
        for c in range( width ):
          if s.commit_en[ c ] == b1( 1 ):
            rd_c = s.commit_rd[ c ]
            rt_c = s.commit_rob[ c ]
            if s.commit_we_x[ c ] & ( rd_c != b5( 0 ) ):
              if s.i_valid[ rd_c ] & ( s.i_tag[ rd_c ] == rt_c ):
                s.i_valid[ rd_c ] <<= b1( 0 )
            if s.commit_we_f[ c ] == b1( 1 ):
              if s.f_valid[ rd_c ] & ( s.f_tag[ rd_c ] == rt_c ):
                s.f_valid[ rd_c ] <<= b1( 0 )

        # 2. Allocate mappings for newly dispatched lanes (beats commit)
        for k in range( width ):
          if s.disp_en[ k ] == b1( 1 ):
            rd_k = s.disp_rd[ k ]
            rt_k = s.disp_rob[ k ]
            if s.disp_we_x[ k ] & ( rd_k != b5( 0 ) ):
              s.i_valid[ rd_k ] <<= b1( 1 )
              s.i_tag[ rd_k ]   <<= rt_k
            if s.disp_we_f[ k ] == b1( 1 ):
              s.f_valid[ rd_k ] <<= b1( 1 )
              s.f_tag[ rd_k ]   <<= rt_k

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.flush ):
      return "~RAT"
    if int( s.recover_en ):
      return "RRAT"
    return " RAT"

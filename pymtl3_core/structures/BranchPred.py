"""
==========================================================================
BranchPred.py
==========================================================================
Parameterized RV64GC branch predictor combining a 64-entry direct-mapped
Branch Target Buffer (BTB), a 64-entry 2-bit GShare Branch History Table
(BHT) with 6-bit Global History Register (GHR), and an 8-entry Return
Address Stack (RAS).

Supports both scalar (`npred=1, nupd=1`, for `InOrderProc`) and W-wide
superscalar (`npred=W, nupd=W`, for `OooProc`) prediction and training,
chaining speculative GHR/RAS state across lanes and stopping at the first
predicted-taken control-flow instruction.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..isa.defs import BTB_CALL, BTB_COND, BTB_RET

#-------------------------------------------------------------------------
# BranchPred
#-------------------------------------------------------------------------

class BranchPred( Component ):

  def construct(
    s,
    btb_entries : int = 64,
    ras_entries : int = 8,
    npred       : int = 1,
    nupd        : int = 1,
  ):
    assert btb_entries == 64
    assert ras_entries == 8
    assert npred >= 1
    assert nupd  >= 1

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Combinational prediction lanes (0..npred-1)
    s.pred_valid    = [ InPort ( Bits1  ) for _ in range( npred ) ]
    s.pred_pc       = [ InPort ( Bits64 ) for _ in range( npred ) ]
    s.pred_ilen     = [ InPort ( Bits64 ) for _ in range( npred ) ]

    s.pred_hit      = [ OutPort( Bits1  ) for _ in range( npred ) ]
    s.pred_type     = [ OutPort( Bits2  ) for _ in range( npred ) ]
    s.pred_taken    = [ OutPort( Bits1  ) for _ in range( npred ) ]
    s.pred_target   = [ OutPort( Bits64 ) for _ in range( npred ) ]
    s.pred_ghr_snap = [ OutPort( Bits6  ) for _ in range( npred ) ]
    s.pred_rsp_snap = [ OutPort( Bits3  ) for _ in range( npred ) ]

    s.pred_cnt      = OutPort( Bits4  )
    s.pred_next_pc  = OutPort( Bits64 )
    s.ghr_out       = OutPort( Bits6  )
    s.ras_sp_out    = OutPort( Bits3  )

    # Commit speculative GHR/RAS updates from current prediction bundle
    s.spec_en       = InPort ( Bits1  )

    # BTB & BHT training ports (0..nupd-1)
    s.upd_en        = [ InPort ( Bits1  ) for _ in range( nupd ) ]
    s.upd_pc        = [ InPort ( Bits64 ) for _ in range( nupd ) ]
    s.upd_is_br     = [ InPort ( Bits1  ) for _ in range( nupd ) ]
    s.upd_taken     = [ InPort ( Bits1  ) for _ in range( nupd ) ]
    s.upd_target    = [ InPort ( Bits64 ) for _ in range( nupd ) ]
    s.upd_br_type   = [ InPort ( Bits2  ) for _ in range( nupd ) ]
    s.upd_ghr       = [ InPort ( Bits6  ) for _ in range( nupd ) ]

    # Exact GHR / RAS recovery on branch misprediction (beats spec_en)
    s.restore_en      = InPort( Bits1  )
    s.restore_is_br   = InPort( Bits1  )
    s.restore_taken   = InPort( Bits1  )
    s.restore_br_type = InPort( Bits2  )
    s.restore_ghr     = InPort( Bits6  )
    s.restore_ras_sp  = InPort( Bits3  )
    s.restore_link    = InPort( Bits64 )

    #---------------------------------------------------------------------
    # Predictor Tables & Speculative History Registers
    #---------------------------------------------------------------------

    s.btb_valid  = Wire( Bits64 )
    s.btb_tag    = [ Wire( Bits57 ) for _ in range( 64 ) ]
    s.btb_target = [ Wire( Bits64 ) for _ in range( 64 ) ]
    s.btb_type   = [ Wire( Bits2  ) for _ in range( 64 ) ]
    s.bht        = [ Wire( Bits2  ) for _ in range( 64 ) ]
    s.ghr        = Wire( Bits6  )
    s.ras        = [ Wire( Bits64 ) for _ in range( 8  ) ]
    s.ras_sp     = Wire( Bits3  )

    # Internal speculative-update wires
    s.next_ghr_w      = Wire( Bits6  )
    s.next_rsp_w      = Wire( Bits3  )
    s.ras_push_en_w   = Wire( Bits1  )
    s.ras_push_idx_w  = Wire( Bits3  )
    s.ras_push_addr_w = Wire( Bits64 )

    #---------------------------------------------------------------------
    # 0. Registered History Outputs (Layer 0 — zero combinational inputs)
    #---------------------------------------------------------------------

    @update
    def up_hist_out():
      s.ghr_out    @= s.ghr
      s.ras_sp_out @= s.ras_sp

    #---------------------------------------------------------------------
    # 1. Combinational Chained Prediction (1..npred lanes)
    #---------------------------------------------------------------------

    @update
    def up_predict():
      cur_ghr  = s.ghr
      cur_rsp  = s.ras_sp
      cur_pc   = s.pred_pc[ 0 ]
      cnt      = b4( 0 )
      stopped  = b1( 0 )
      push_en  = b1( 0 )
      push_idx = b3( 0 )
      push_val = b64( 0 )

      for k in range( npred ):
        pc_k   = s.pred_pc[ k ]
        ilen_k = s.pred_ilen[ k ]
        bidx   = pc_k[ 1:7 ]
        bhit   = (
          ( trunc( s.btb_valid >> zext( bidx, 64 ), 1 ) == b1( 1 ) ) &
          ( s.btb_tag[ bidx ] == pc_k[ 7:64 ] )
        )
        btp    = s.btb_type[ bidx ]
        hidx   = bidx ^ cur_ghr
        ptkn   = b1( 0 )
        ptgt   = pc_k + ilen_k

        if bhit == b1( 1 ):
          if btp == b2( BTB_COND ):
            ptkn = s.bht[ hidx ][ 1:2 ]
            if ptkn == b1( 1 ):
              ptgt = s.btb_target[ bidx ]
          elif btp == b2( BTB_RET ):
            ptkn = b1( 1 )
            ptgt = s.ras[ cur_rsp - b3( 1 ) ]
          else:
            ptkn = b1( 1 )
            ptgt = s.btb_target[ bidx ]

        s.pred_hit[ k ]      @= bhit
        s.pred_type[ k ]     @= btp
        s.pred_taken[ k ]    @= ptkn
        s.pred_target[ k ]   @= ptgt
        s.pred_ghr_snap[ k ] @= cur_ghr
        s.pred_rsp_snap[ k ] @= cur_rsp

        if ( stopped == b1( 0 ) ) & ( s.pred_valid[ k ] == b1( 1 ) ):
          cnt    = cnt + b4( 1 )
          cur_pc = ptgt
          if bhit & ( btp == b2( BTB_COND ) ):
            cur_ghr = concat( cur_ghr[ 0:5 ], ptkn )
          elif bhit & ( btp == b2( BTB_CALL ) ):
            push_en  = b1( 1 )
            push_idx = cur_rsp
            push_val = pc_k + ilen_k
            cur_rsp  = cur_rsp + b3( 1 )
          elif bhit & ( btp == b2( BTB_RET ) ):
            cur_rsp = cur_rsp - b3( 1 )

          if ptkn == b1( 1 ):
            stopped = b1( 1 )
        else:
          stopped = b1( 1 )

      s.pred_cnt        @= cnt
      s.pred_next_pc    @= cur_pc
      s.next_ghr_w      @= cur_ghr
      s.next_rsp_w      @= cur_rsp
      s.ras_push_en_w   @= push_en
      s.ras_push_idx_w  @= push_idx
      s.ras_push_addr_w @= push_val

    #---------------------------------------------------------------------
    # 2. Sequential BTB/BHT Training & GHR/RAS Updates
    #---------------------------------------------------------------------

    @update_ff
    def up_bp_ff():
      if s.reset:
        s.btb_valid <<= b64( 0 )
        for i in range( 64 ):
          s.btb_tag[ i ]    <<= b57( 0 )
          s.btb_target[ i ] <<= b64( 0 )
          s.btb_type[ i ]   <<= b2( 0 )
          s.bht[ i ]        <<= b2( 1 )
        s.ghr    <<= b6( 0 )
        s.ras_sp <<= b3( 0 )
        for i in range( 8 ):
          s.ras[ i ] <<= b64( 0 )
      else:
        # BTB & GShare BHT training
        btb_val_next = s.btb_valid
        btb_dirty    = b1( 0 )
        for p in range( nupd ):
          if s.upd_en[ p ] == b1( 1 ):
            bidx = s.upd_pc[ p ][ 1:7 ]
            if s.upd_taken[ p ] == b1( 1 ):
              btb_val_next         = btb_val_next | (
                b64( 1 ) << zext( bidx, 64 )
              )
              btb_dirty           = b1( 1 )
              s.btb_tag[ bidx ]    <<= s.upd_pc[ p ][ 7:64 ]
              s.btb_target[ bidx ] <<= s.upd_target[ p ]
              s.btb_type[ bidx ]   <<= s.upd_br_type[ p ]
            if s.upd_is_br[ p ] == b1( 1 ):
              hidx = bidx ^ s.upd_ghr[ p ]
              c    = s.bht[ hidx ]
              if s.upd_taken[ p ] == b1( 1 ):
                s.bht[ hidx ] <<= b2( 3 ) if c == b2( 3 ) else ( c + b2( 1 ) )
              else:
                s.bht[ hidx ] <<= b2( 0 ) if c == b2( 0 ) else ( c - b2( 1 ) )

        if btb_dirty == b1( 1 ):
          s.btb_valid <<= btb_val_next

        # GHR & RAS recovery (priority) vs. speculative fetch update
        if s.restore_en == b1( 1 ):
          if s.restore_is_br == b1( 1 ):
            s.ghr <<= concat( s.restore_ghr[ 0:5 ], s.restore_taken )
          else:
            s.ghr <<= s.restore_ghr

          if s.restore_br_type == b2( BTB_CALL ):
            s.ras[ s.restore_ras_sp ] <<= s.restore_link
            s.ras_sp                  <<= s.restore_ras_sp + b3( 1 )
          elif s.restore_br_type == b2( BTB_RET ):
            s.ras_sp <<= s.restore_ras_sp - b3( 1 )
          else:
            s.ras_sp <<= s.restore_ras_sp
        elif s.spec_en == b1( 1 ):
          s.ghr    <<= s.next_ghr_w
          s.ras_sp <<= s.next_rsp_w
          if s.ras_push_en_w == b1( 1 ):
            s.ras[ s.ras_push_idx_w ] <<= s.ras_push_addr_w

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.restore_en ):
      return f"~g{int( s.ghr ):02x}"
    if int( s.spec_en ):
      return f"Pg{int( s.ghr ):02x}"
    return f" g{int( s.ghr ):02x}"

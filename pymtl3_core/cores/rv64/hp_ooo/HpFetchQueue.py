"""
==========================================================================
HpFetchQueue.py
==========================================================================
16-entry decoupled circular Fetch-to-Decode (F2D) instruction queue for
`HpOooProc` (default `width=10`, configurable `4..12`).

Decouples the 64-byte/cycle multi-line I-cache and geometric TAGE front-end
from the 10-wide Decode/Rename engine:
  - Circular 16-entry FIFO (`q_head`, `q_tail`, `q_cnt`) with zero O(N)
    shifting on partial dispatch.
  - Exposes up to `width` oldest instructions directly at Layer 0
    (registered state -> zero combinational input dependencies).
  - Supports simultaneous partial dispatch (`consume_cnt`) and front-end
    bundle enqueue (`refill_en`, `refill_cnt`) in the same cycle whenever
    free capacity permits.
  - Carries full TAGE + Loop + iBTB prediction metadata (`24`-bit GHR
    snapshot, `4`-bit RAS stack pointer, `12`-bit TAGE/Loop meta).
  - O(1) single-cycle flush on traps, redirects, and branch mispredictions.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# HpFetchQueue
#-------------------------------------------------------------------------

class HpFetchQueue( Component ):

  def construct( s, width: int = 10, depth: int = 16 ):
    assert 4 <= width <= 12
    assert depth in ( 16, 32 )
    assert depth >= width

    idx_bits = depth.bit_length() - 1
    cnt_bits = depth.bit_length()
    IdxT     = mk_bits( idx_bits )
    CntT     = mk_bits( cnt_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.flush              = InPort ( Bits1  )
    s.consume_cnt        = InPort ( Bits4  )
    s.refill_en          = InPort ( Bits1  )
    s.refill_cnt         = InPort ( Bits4  )

    # Enqueue payload (up to `width` instructions per cycle)
    s.refill_pc          = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.refill_raw         = [ InPort ( Bits32 ) for _ in range( width ) ]
    s.refill_pred_taken  = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.refill_pred_target = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.refill_ghr         = [ InPort ( Bits24 ) for _ in range( width ) ]
    s.refill_ras_sp      = [ InPort ( Bits4  ) for _ in range( width ) ]
    s.refill_meta        = [ InPort ( Bits12 ) for _ in range( width ) ]
    s.refill_exc         = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.refill_exc_cause   = [ InPort ( Bits6  ) for _ in range( width ) ]
    s.refill_exc_tval    = [ InPort ( Bits64 ) for _ in range( width ) ]

    # Registered outputs (Layer 0 — zero combinational input dependencies)
    s.cnt                = OutPort( CntT   )
    s.pc                 = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.raw                = [ OutPort( Bits32 ) for _ in range( width ) ]
    s.pred_taken         = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.pred_target        = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.ghr                = [ OutPort( Bits24 ) for _ in range( width ) ]
    s.ras_sp             = [ OutPort( Bits4  ) for _ in range( width ) ]
    s.meta               = [ OutPort( Bits12 ) for _ in range( width ) ]
    s.exc                = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.exc_cause          = [ OutPort( Bits6  ) for _ in range( width ) ]
    s.exc_tval           = [ OutPort( Bits64 ) for _ in range( width ) ]

    #---------------------------------------------------------------------
    # Circular FIFO Storage
    #---------------------------------------------------------------------

    s.q_head        = Wire( IdxT   )
    s.q_tail        = Wire( IdxT   )
    s.q_cnt         = Wire( CntT   )

    s.q_pc          = [ Wire( Bits64 ) for _ in range( depth ) ]
    s.q_raw         = [ Wire( Bits32 ) for _ in range( depth ) ]
    s.q_pred_taken  = [ Wire( Bits1  ) for _ in range( depth ) ]
    s.q_pred_target = [ Wire( Bits64 ) for _ in range( depth ) ]
    s.q_ghr         = [ Wire( Bits24 ) for _ in range( depth ) ]
    s.q_ras_sp      = [ Wire( Bits4  ) for _ in range( depth ) ]
    s.q_meta        = [ Wire( Bits12 ) for _ in range( depth ) ]
    s.q_exc         = [ Wire( Bits1  ) for _ in range( depth ) ]
    s.q_exc_cause   = [ Wire( Bits6  ) for _ in range( depth ) ]
    s.q_exc_tval    = [ Wire( Bits64 ) for _ in range( depth ) ]

    #---------------------------------------------------------------------
    # 0. Layer-0 Window Outputs (Oldest `width` Entries)
    #---------------------------------------------------------------------

    @update
    def up_out():
      s.cnt @= s.q_cnt
      for k in range( width ):
        idx = s.q_head + IdxT( k )
        s.pc[ k ]          @= s.q_pc[ idx ]
        s.raw[ k ]         @= s.q_raw[ idx ]
        s.pred_taken[ k ]  @= s.q_pred_taken[ idx ]
        s.pred_target[ k ] @= s.q_pred_target[ idx ]
        s.ghr[ k ]         @= s.q_ghr[ idx ]
        s.ras_sp[ k ]      @= s.q_ras_sp[ idx ]
        s.meta[ k ]        @= s.q_meta[ idx ]
        s.exc[ k ]         @= s.q_exc[ idx ]
        s.exc_cause[ k ]   @= s.q_exc_cause[ idx ]
        s.exc_tval[ k ]    @= s.q_exc_tval[ idx ]

    #---------------------------------------------------------------------
    # 1. Sequential O(1) Flush, Consume, and Circular Bundle Refill
    #---------------------------------------------------------------------

    @update_ff
    def up_fq_ff():
      if s.reset | s.flush:
        s.q_head <<= IdxT( 0 )
        s.q_tail <<= IdxT( 0 )
        s.q_cnt  <<= CntT( 0 )
      else:
        c_cnt = zext( s.consume_cnt, cnt_bits )
        if c_cnt > s.q_cnt:
          c_cnt = s.q_cnt

        new_head = s.q_head + trunc( c_cnt, idx_bits )
        rem_cnt  = s.q_cnt - c_cnt

        if s.refill_en == b1( 1 ):
          r_cnt = zext( s.refill_cnt, cnt_bits )
          for k in range( width ):
            if b4( k ) < s.refill_cnt:
              dst = s.q_tail + IdxT( k )
              s.q_pc[ dst ]          <<= s.refill_pc[ k ]
              s.q_raw[ dst ]         <<= s.refill_raw[ k ]
              s.q_pred_taken[ dst ]  <<= s.refill_pred_taken[ k ]
              s.q_pred_target[ dst ] <<= s.refill_pred_target[ k ]
              s.q_ghr[ dst ]         <<= s.refill_ghr[ k ]
              s.q_ras_sp[ dst ]      <<= s.refill_ras_sp[ k ]
              s.q_meta[ dst ]        <<= s.refill_meta[ k ]
              s.q_exc[ dst ]         <<= s.refill_exc[ k ]
              s.q_exc_cause[ dst ]   <<= s.refill_exc_cause[ k ]
              s.q_exc_tval[ dst ]    <<= s.refill_exc_tval[ k ]
          s.q_head <<= new_head
          s.q_tail <<= s.q_tail + trunc( r_cnt, idx_bits )
          s.q_cnt  <<= rem_cnt + r_cnt
        else:
          s.q_head <<= new_head
          s.q_cnt  <<= rem_cnt

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.flush ):
      return "~FQ"
    return f"FQ{int( s.q_cnt ):02d}"

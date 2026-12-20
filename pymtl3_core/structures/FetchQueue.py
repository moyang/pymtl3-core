"""
==========================================================================
FetchQueue.py
==========================================================================
Parameterized W-entry Fetch-to-Decode (F2D) instruction bundle queue for
superscalar out-of-order processors.

Holds up to `width` fetched instructions along with their PCs, raw 32-bit
encodings, branch-prediction metadata, speculative GHR/RAS snapshots, and
fetch exception info. Supports:
  - Partial dispatch compaction (`consume_cnt` removes oldest entries and
    shifts remaining entries down to lane 0).
  - Full-bundle refill (`refill_en`) when empty or fully drained on the
    same cycle (`refill_en` beats `consume_cnt`).
  - Single-cycle flush (`flush`, highest priority).

All outputs are pure registered state (Layer 0) to keep the front-end to
rename datapath strictly acyclic.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# FetchQueue
#-------------------------------------------------------------------------

class FetchQueue( Component ):

  def construct( s, width: int = 5 ):
    assert 1 <= width <= 8
    idx_bits = max( 1, ( width - 1 ).bit_length() )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Control
    s.flush              = InPort ( Bits1  )
    s.consume_cnt        = InPort ( Bits4  )
    s.refill_en          = InPort ( Bits1  )
    s.refill_cnt         = InPort ( Bits4  )

    # Refill payload (W lanes)
    s.refill_pc          = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.refill_raw         = [ InPort ( Bits32 ) for _ in range( width ) ]
    s.refill_pred_taken  = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.refill_pred_target = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.refill_ghr         = [ InPort ( Bits6  ) for _ in range( width ) ]
    s.refill_ras_sp      = [ InPort ( Bits3  ) for _ in range( width ) ]
    s.refill_exc         = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.refill_exc_cause   = [ InPort ( Bits6  ) for _ in range( width ) ]
    s.refill_exc_tval    = [ InPort ( Bits64 ) for _ in range( width ) ]

    # Registered outputs (Layer 0 — zero combinational input dependencies)
    s.cnt                = OutPort( Bits4  )
    s.pc                 = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.raw                = [ OutPort( Bits32 ) for _ in range( width ) ]
    s.pred_taken         = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.pred_target        = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.ghr                = [ OutPort( Bits6  ) for _ in range( width ) ]
    s.ras_sp             = [ OutPort( Bits3  ) for _ in range( width ) ]
    s.exc                = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.exc_cause          = [ OutPort( Bits6  ) for _ in range( width ) ]
    s.exc_tval           = [ OutPort( Bits64 ) for _ in range( width ) ]

    #---------------------------------------------------------------------
    # Queue Storage
    #---------------------------------------------------------------------

    s.q_cnt         = Wire( Bits4  )
    s.q_pc          = [ Wire( Bits64 ) for _ in range( width ) ]
    s.q_raw         = [ Wire( Bits32 ) for _ in range( width ) ]
    s.q_pred_taken  = [ Wire( Bits1  ) for _ in range( width ) ]
    s.q_pred_target = [ Wire( Bits64 ) for _ in range( width ) ]
    s.q_ghr         = [ Wire( Bits6  ) for _ in range( width ) ]
    s.q_ras_sp      = [ Wire( Bits3  ) for _ in range( width ) ]
    s.q_exc         = [ Wire( Bits1  ) for _ in range( width ) ]
    s.q_exc_cause   = [ Wire( Bits6  ) for _ in range( width ) ]
    s.q_exc_tval    = [ Wire( Bits64 ) for _ in range( width ) ]

    #---------------------------------------------------------------------
    # 0. Registered Outputs
    #---------------------------------------------------------------------

    @update
    def up_out():
      s.cnt @= s.q_cnt
      for k in range( width ):
        s.pc[ k ]          @= s.q_pc[ k ]
        s.raw[ k ]         @= s.q_raw[ k ]
        s.pred_taken[ k ]  @= s.q_pred_taken[ k ]
        s.pred_target[ k ] @= s.q_pred_target[ k ]
        s.ghr[ k ]         @= s.q_ghr[ k ]
        s.ras_sp[ k ]      @= s.q_ras_sp[ k ]
        s.exc[ k ]         @= s.q_exc[ k ]
        s.exc_cause[ k ]   @= s.q_exc_cause[ k ]
        s.exc_tval[ k ]    @= s.q_exc_tval[ k ]

    #---------------------------------------------------------------------
    # 1. Sequential Flush, Refill, and Partial-Dispatch Compaction
    #---------------------------------------------------------------------

    @update_ff
    def up_fq_ff():
      if s.reset:
        s.q_cnt <<= b4( 0 )
        for k in range( width ):
          s.q_pc[ k ]          <<= b64( 0 )
          s.q_raw[ k ]         <<= b32( 0 )
          s.q_pred_taken[ k ]  <<= b1( 0 )
          s.q_pred_target[ k ] <<= b64( 0 )
          s.q_ghr[ k ]         <<= b6( 0 )
          s.q_ras_sp[ k ]      <<= b3( 0 )
          s.q_exc[ k ]         <<= b1( 0 )
          s.q_exc_cause[ k ]   <<= b6( 0 )
          s.q_exc_tval[ k ]    <<= b64( 0 )
      elif s.flush == b1( 1 ):
        s.q_cnt <<= b4( 0 )
      elif s.refill_en == b1( 1 ):
        s.q_cnt <<= s.refill_cnt
        for k in range( width ):
          s.q_pc[ k ]          <<= s.refill_pc[ k ]
          s.q_raw[ k ]         <<= s.refill_raw[ k ]
          s.q_pred_taken[ k ]  <<= s.refill_pred_taken[ k ]
          s.q_pred_target[ k ] <<= s.refill_pred_target[ k ]
          s.q_ghr[ k ]         <<= s.refill_ghr[ k ]
          s.q_ras_sp[ k ]      <<= s.refill_ras_sp[ k ]
          s.q_exc[ k ]         <<= s.refill_exc[ k ]
          s.q_exc_cause[ k ]   <<= s.refill_exc_cause[ k ]
          s.q_exc_tval[ k ]    <<= s.refill_exc_tval[ k ]
      elif s.consume_cnt != b4( 0 ):
        rem = s.q_cnt - s.consume_cnt
        if ( s.consume_cnt >= s.q_cnt ) | ( rem == b4( 0 ) ):
          s.q_cnt <<= b4( 0 )
        else:
          for dst in range( width ):
            if b4( dst ) < rem:
              src = trunc( b4( dst ) + s.consume_cnt, idx_bits )
              s.q_pc[ dst ]          <<= s.q_pc[ src ]
              s.q_raw[ dst ]         <<= s.q_raw[ src ]
              s.q_pred_taken[ dst ]  <<= s.q_pred_taken[ src ]
              s.q_pred_target[ dst ] <<= s.q_pred_target[ src ]
              s.q_ghr[ dst ]         <<= s.q_ghr[ src ]
              s.q_ras_sp[ dst ]      <<= s.q_ras_sp[ src ]
              s.q_exc[ dst ]         <<= s.q_exc[ src ]
              s.q_exc_cause[ dst ]   <<= s.q_exc_cause[ src ]
              s.q_exc_tval[ dst ]    <<= s.q_exc_tval[ src ]
          s.q_cnt <<= rem

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.flush ):
      return "~FQ"
    return f"FQ{int( s.q_cnt )}"

"""
==========================================================================
HpStoreQueue.py
==========================================================================
32-entry circular Store Queue (SQ) with **2 parallel Store-AGU fill ports**
and **2 parallel speculative load disambiguation + 1-cycle Store-to-Load
Forwarding (STLF) ports** for `HpOooProc` (`width=10`, `rob_size=512`).

Combinational logic is split into strictly acyclic layers:
  - Layer 0 (`up_head_out`): Registered pointers & head entry fields.
  - Layer 1A (`up_unr_st`): Oldest unresolved store age (`HpMemIq` uses
    this to hold younger loads behind unresolved stores).
  - Layer 1B (`up_next_ptrs`): Post-pop occupancy for dispatch checks.
  - Layer 2 (`up_stlf`): Dual-port speculative load disambiguation and
    same-doubleword STLF (younger matching store overrides older overlap;
    MMIO never forwards).

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# HpStoreQueue
#-------------------------------------------------------------------------

class HpStoreQueue( Component ):

  def construct(
    s,
    width    : int = 10,
    sq_size  : int = 32,
    rob_size : int = 512,
    nmem     : int = 2,
  ):
    assert 4 <= width <= 12
    assert sq_size == 32
    assert rob_size in ( 256, 512 )
    assert nmem == 2

    sq_idx_bits = sq_size.bit_length() - 1
    sq_cnt_bits = sq_size.bit_length()
    rob_bits    = rob_size.bit_length() - 1
    SqIdxT      = mk_bits( sq_idx_bits )
    SqCntT      = mk_bits( sq_cnt_bits )
    RobTagT     = mk_bits( rob_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.rob_head         = InPort( RobTagT )

    # Control
    s.flush            = InPort( Bits1   )
    s.pop_head         = InPort( Bits1   )
    s.squash_en        = InPort( Bits1   )
    s.squash_rob       = InPort( RobTagT )

    # 2 parallel Store-AGU / misaligned / DTLB-fault fills + 1 PTW fault
    s.agu_fill_en      = [ InPort( Bits1  ) for _ in range( nmem ) ]
    s.agu_fill_idx     = [ InPort( SqIdxT ) for _ in range( nmem ) ]
    s.agu_fill_vaddr   = [ InPort( Bits64 ) for _ in range( nmem ) ]
    s.agu_fill_paddr   = [ InPort( Bits64 ) for _ in range( nmem ) ]
    s.agu_fill_data    = [ InPort( Bits64 ) for _ in range( nmem ) ]

    s.mis_fill_en      = [ InPort( Bits1  ) for _ in range( nmem ) ]
    s.mis_fill_idx     = [ InPort( SqIdxT ) for _ in range( nmem ) ]

    s.flt_fill_en      = [ InPort( Bits1  ) for _ in range( nmem ) ]
    s.flt_fill_idx     = [ InPort( SqIdxT ) for _ in range( nmem ) ]

    s.ptw_flt_en       = InPort( Bits1  )
    s.ptw_flt_idx      = InPort( SqIdxT )

    # W-wide dispatch store allocation
    s.disp_en          = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_store    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_rob         = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_size        = [ InPort( Bits4   ) for _ in range( width ) ]

    # 2 parallel speculative load disambiguation & STLF query ports
    s.ld_query_en      = [ InPort( Bits1   ) for _ in range( nmem ) ]
    s.ld_rob           = [ InPort( RobTagT ) for _ in range( nmem ) ]
    s.ld_paddr         = [ InPort( Bits64  ) for _ in range( nmem ) ]
    s.ld_size          = [ InPort( Bits4   ) for _ in range( nmem ) ]
    s.ld_is_mmio       = [ InPort( Bits1   ) for _ in range( nmem ) ]

    # Layer-0 registered outputs
    s.head             = OutPort( SqIdxT )
    s.tail             = OutPort( SqIdxT )
    s.cnt              = OutPort( SqCntT )
    s.head_vaddr       = OutPort( Bits64 )
    s.head_paddr       = OutPort( Bits64 )
    s.head_data        = OutPort( Bits64 )
    s.head_size        = OutPort( Bits4  )

    # Layer-1A / 1B outputs
    s.has_unr_st        = OutPort( Bits1   )
    s.oldest_unr_st_age = OutPort( RobTagT )
    s.next_cnt          = OutPort( SqCntT  )

    # Layer-2 dual-port STLF outputs
    s.ld_sq_block      = [ OutPort( Bits1  ) for _ in range( nmem ) ]
    s.ld_sq_fwd_hit    = [ OutPort( Bits1  ) for _ in range( nmem ) ]
    s.ld_sq_fwd_raw    = [ OutPort( Bits64 ) for _ in range( nmem ) ]

    #---------------------------------------------------------------------
    # Storage (32 Entries)
    #---------------------------------------------------------------------

    s.q_head     = Wire( SqIdxT )
    s.q_tail     = Wire( SqIdxT )
    s.q_cnt      = Wire( SqCntT )
    s.q_valid    = Wire( Bits32 )
    s.q_rob      = [ Wire( RobTagT ) for _ in range( sq_size ) ]
    s.q_addr_rdy = [ Wire( Bits1   ) for _ in range( sq_size ) ]
    s.q_vaddr    = [ Wire( Bits64  ) for _ in range( sq_size ) ]
    s.q_paddr    = [ Wire( Bits64  ) for _ in range( sq_size ) ]
    s.q_data     = [ Wire( Bits64  ) for _ in range( sq_size ) ]
    s.q_size     = [ Wire( Bits4   ) for _ in range( sq_size ) ]
    s.q_mis      = [ Wire( Bits1   ) for _ in range( sq_size ) ]
    s.q_exc      = [ Wire( Bits1   ) for _ in range( sq_size ) ]

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered Outputs
    #---------------------------------------------------------------------

    @update
    def up_head_out():
      hi           = s.q_head
      s.head       @= hi
      s.tail       @= s.q_tail
      s.cnt        @= s.q_cnt
      s.head_vaddr @= s.q_vaddr[ hi ]
      s.head_paddr @= s.q_paddr[ hi ]
      s.head_data  @= s.q_data[ hi ]
      s.head_size  @= s.q_size[ hi ]

    #---------------------------------------------------------------------
    # 1A. Oldest Unresolved Store Age (Feeds HpMemIq — Acyclic!)
    #---------------------------------------------------------------------

    @update
    def up_unr_st():
      has_unr = b1( 0 )
      old_age = RobTagT( rob_size - 1 )
      sage    = RobTagT( 0 )
      for j in range( sq_size ):
        vj = trunc( s.q_valid >> zext( b5( j ), 32 ), 1 )
        if ( vj == b1( 1 ) ) & ( s.q_addr_rdy[ j ] == b1( 0 ) ):
          sage = s.q_rob[ j ] - s.rob_head
          if ( has_unr == b1( 0 ) ) | ( sage < old_age ):
            has_unr = b1( 1 )
            old_age = sage
      s.has_unr_st        @= has_unr
      s.oldest_unr_st_age @= old_age

    #---------------------------------------------------------------------
    # 1B. Post-Pop Occupancy for Same-Cycle Dispatch
    #---------------------------------------------------------------------

    @update
    def up_next_ptrs():
      if s.pop_head == b1( 1 ):
        s.next_cnt @= s.q_cnt - SqCntT( 1 )
      else:
        s.next_cnt @= s.q_cnt

    #---------------------------------------------------------------------
    # 2. Dual-Port Speculative Load Disambiguation & STLF
    #---------------------------------------------------------------------

    @update
    def up_stlf():
      si   = SqIdxT( 0 )
      sage = RobTagT( 0 )
      vsi  = b1( 0 )

      for p in range( nmem ):
        sq_blk     = b1( 0 )
        sq_fwd     = b1( 0 )
        sq_fwd_raw = b64( 0 )
        m_age      = s.ld_rob[ p ] - s.rob_head
        m_pa       = s.ld_paddr[ p ]
        m_sz       = s.ld_size[ p ]

        if s.ld_query_en[ p ] == b1( 1 ):
          for k in range( sq_size ):
            if SqCntT( k ) < s.q_cnt:
              si  = s.q_head + SqIdxT( k )
              vsi = trunc( s.q_valid >> zext( si, 32 ), 1 )
              if vsi == b1( 1 ):
                sage = s.q_rob[ si ] - s.rob_head
                if sage < m_age:
                  if s.q_addr_rdy[ si ] == b1( 0 ):
                    sq_blk = b1( 1 )
                  elif s.q_mis[ si ] | s.q_exc[ si ]:
                    sq_blk = b1( 1 )
                  elif (
                    ( s.q_paddr[ si ] & b64( 0xFFFFFFFFFFFFFFF8 ) ) ==
                    ( m_pa & b64( 0xFFFFFFFFFFFFFFF8 ) )
                  ):
                    if (
                      ( s.q_paddr[ si ] == m_pa ) &
                      ( s.q_size[ si ] >= m_sz ) &
                      ( ~s.ld_is_mmio[ p ] )
                    ):
                      sq_fwd     = b1( 1 )
                      sq_fwd_raw = s.q_data[ si ]
                      sq_blk     = b1( 0 )
                    else:
                      sq_blk = b1( 1 )
                      sq_fwd = b1( 0 )

        s.ld_sq_block[ p ]   @= sq_blk
        s.ld_sq_fwd_hit[ p ] @= s.ld_query_en[ p ] & ( ~sq_blk ) & sq_fwd
        s.ld_sq_fwd_raw[ p ] @= sq_fwd_raw

    #---------------------------------------------------------------------
    # 3. Sequential Pop, Dual Store-AGU Fill, Partial Squash & Dispatch
    #---------------------------------------------------------------------

    @update_ff
    def up_sq_ff():
      if s.reset | s.flush:
        s.q_head  <<= SqIdxT( 0 )
        s.q_tail  <<= SqIdxT( 0 )
        s.q_cnt   <<= SqCntT( 0 )
        s.q_valid <<= b32( 0 )
      else:
        br_age  = s.squash_rob - s.rob_head
        next_h  = s.q_head
        next_c  = s.q_cnt
        new_val = s.q_valid

        # 1. Pop committed store at head
        if s.pop_head == b1( 1 ):
          new_val = new_val & ( ~( b32( 1 ) << zext( s.q_head, 32 ) ) )
          next_h  = s.q_head + SqIdxT( 1 )
          next_c  = s.q_cnt - SqCntT( 1 )

        # 2. Dual-port Store-AGU / misaligned / DTLB-fault / PTW-fault fills
        for p in range( nmem ):
          if s.agu_fill_en[ p ] == b1( 1 ):
            si   = s.agu_fill_idx[ p ]
            sage = s.q_rob[ si ] - s.rob_head
            if ( ~s.squash_en ) | ( sage <= br_age ):
              s.q_vaddr[ si ]    <<= s.agu_fill_vaddr[ p ]
              s.q_paddr[ si ]    <<= s.agu_fill_paddr[ p ]
              s.q_data[ si ]     <<= s.agu_fill_data[ p ]
              s.q_addr_rdy[ si ] <<= b1( 1 )
              s.q_mis[ si ]      <<= b1( 0 )
              s.q_exc[ si ]      <<= b1( 0 )

          if s.mis_fill_en[ p ] == b1( 1 ):
            si   = s.mis_fill_idx[ p ]
            sage = s.q_rob[ si ] - s.rob_head
            if ( ~s.squash_en ) | ( sage <= br_age ):
              s.q_addr_rdy[ si ] <<= b1( 1 )
              s.q_mis[ si ]      <<= b1( 1 )

          if s.flt_fill_en[ p ] == b1( 1 ):
            si   = s.flt_fill_idx[ p ]
            sage = s.q_rob[ si ] - s.rob_head
            if ( ~s.squash_en ) | ( sage <= br_age ):
              s.q_addr_rdy[ si ] <<= b1( 1 )
              s.q_exc[ si ]      <<= b1( 1 )

        if s.ptw_flt_en == b1( 1 ):
          si   = s.ptw_flt_idx
          sage = s.q_rob[ si ] - s.rob_head
          if ( ~s.squash_en ) | ( sage <= br_age ):
            s.q_addr_rdy[ si ] <<= b1( 1 )
            s.q_exc[ si ]      <<= b1( 1 )

        # 3. Eager partial branch squash vs. W-wide store dispatch
        if s.squash_en == b1( 1 ):
          surv_sq = SqCntT( 0 )
          for k in range( sq_size ):
            if SqCntT( k ) < next_c:
              si  = next_h + SqIdxT( k )
              vsi = trunc( new_val >> zext( si, 32 ), 1 )
              if ( vsi == b1( 1 ) ) & ( ( s.q_rob[ si ] - s.rob_head ) > br_age ):
                new_val = new_val & ( ~( b32( 1 ) << zext( si, 32 ) ) )
              elif vsi == b1( 1 ):
                surv_sq = surv_sq + SqCntT( 1 )
          s.q_head  <<= next_h
          s.q_tail  <<= next_h + trunc( surv_sq, sq_idx_bits )
          s.q_cnt   <<= surv_sq
          s.q_valid <<= new_val
        else:
          sq_t_cur = s.q_tail
          sq_c_cur = next_c
          for k in range( width ):
            if s.disp_en[ k ] & s.disp_is_store[ k ]:
              new_val = new_val | ( b32( 1 ) << zext( sq_t_cur, 32 ) )
              s.q_rob[ sq_t_cur ]      <<= s.disp_rob[ k ]
              s.q_addr_rdy[ sq_t_cur ] <<= b1( 0 )
              s.q_vaddr[ sq_t_cur ]    <<= b64( 0 )
              s.q_paddr[ sq_t_cur ]    <<= b64( 0 )
              s.q_data[ sq_t_cur ]     <<= b64( 0 )
              s.q_size[ sq_t_cur ]     <<= s.disp_size[ k ]
              s.q_mis[ sq_t_cur ]      <<= b1( 0 )
              s.q_exc[ sq_t_cur ]      <<= b1( 0 )
              sq_t_cur = sq_t_cur + SqIdxT( 1 )
              sq_c_cur = sq_c_cur + SqCntT( 1 )
          s.q_head  <<= next_h
          s.q_tail  <<= sq_t_cur
          s.q_cnt   <<= sq_c_cur
          s.q_valid <<= new_val

  def line_trace( s ):
    if int( s.flush ):
      return "~SQ"
    return f"SQ{int( s.q_cnt ):02d}"

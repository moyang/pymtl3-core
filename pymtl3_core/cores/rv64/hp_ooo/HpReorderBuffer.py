"""
==========================================================================
HpReorderBuffer.py
==========================================================================
512-entry high-capacity circular Reorder Buffer (ROB) for `HpOooProc`
(`width=10`, configurable `4..12`, `rob_size=512`, `RobTagT=Bits9`).

Scalability & Hardware Efficiency Design:
  - **O(1) Reset & Flush**: Only resets `r_head`, `r_tail`, `r_cnt` to 0
    (validity is strictly pointer-based: `(idx - r_head) < r_cnt`). Zero
    512-iteration loops anywhere in combinational or sequential logic!
  - **O(1) Circular Branch Misprediction Squash**: Rewinds `r_tail` to
    `squash_rob + 1` and `r_cnt` to `(squash_rob - next_head) + 1` in 1
    cycle with zero entry clearing loops.
  - **Tag-Indexed Source Read Ports (`3 * width` = 30 ports)**: Replaces
    512-entry global wire fan-out with 30 direct RAM read ports for
    `HpDecodeRename` operand readiness & value lookup.
  - **`width`-Entry Head Window Export**: Exports only the oldest `width`
    (`10`) entries for `HpCommitUnit` retirement, BPU training, and
    same-cycle commit-to-dispatch bypass.
  - **14 Concurrent Writeback / Completion Ports**:
      - 8 parallel ALU / Branch CDBs (`alu_wb_*[0..7]`)
      - 2 parallel Fast Load CDBs (`ld_fast_*[0..1]` for L1D hit / STLF)
      - 1 Slow Load CDB (`ld_resp_*` for L1D miss / MMIO from `dmem`)
      - 2 parallel FPU CDBs (`fpu_wb_*[0..1]`)
      - 2 parallel Store-AGU / Misaligned / DTLB-Fault ports (`[0..1]`)
      - 1 shared PTW fault port

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

from ....isa.defs import CAUSE_STORE_ACCESS_FAULT

#-------------------------------------------------------------------------
# HpReorderBuffer
#-------------------------------------------------------------------------

class HpReorderBuffer( Component ):

  def construct(
    s,
    width     : int = 10,
    rob_size  : int = 512,
    nalu      : int = 8,
    nfpu      : int = 2,
    nmem      : int = 2,
  ):
    assert 4 <= width <= 12
    assert rob_size in ( 256, 512 )
    assert nalu == 8
    assert nfpu == 2
    assert nmem == 2

    tag_bits = rob_size.bit_length() - 1
    cnt_bits = rob_size.bit_length()
    RobTagT  = mk_bits( tag_bits )
    RobCntT  = mk_bits( cnt_bits )
    nsrc     = 3 * width

    s.width    = width
    s.rob_size = rob_size

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Commit-evaluation & head-pop inputs
    s.head_idle         = InPort( Bits1  )
    s.dmem_is_commit_st = InPort( Bits1  )
    s.dmem_resp_val     = InPort( Bits1  )
    s.dmem_resp_err     = InPort( Bits1  )
    s.sq_head_vaddr     = InPort( Bits64 )
    s.arch_pc           = InPort( Bits64 )
    s.head_pop_one      = InPort( Bits1  )

    # Flush & O(1) partial branch squash
    s.flush             = InPort( Bits1   )
    s.squash_en         = InPort( Bits1   )
    s.squash_rob        = InPort( RobTagT )

    # 3*W tag-indexed read ports for Decode/Rename operand lookup (Layer 1B)
    s.src_tag           = [ InPort ( RobTagT ) for _ in range( nsrc ) ]
    s.src_done          = [ OutPort( Bits1   ) for _ in range( nsrc ) ]
    s.src_val           = [ OutPort( Bits64  ) for _ in range( nsrc ) ]

    # 8 parallel ALU / Branch CDB writebacks
    s.alu_wb_v          = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.alu_wb_rob        = [ InPort( RobTagT ) for _ in range( nalu ) ]
    s.alu_wb_val        = [ InPort( Bits64  ) for _ in range( nalu ) ]
    s.alu_wb_br_tkn     = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.alu_wb_next_pc    = [ InPort( Bits64  ) for _ in range( nalu ) ]
    s.alu_wb_mispred    = [ InPort( Bits1   ) for _ in range( nalu ) ]

    # 2 parallel Fast Load CDBs (1-cycle L1D cache hit or STLF)
    s.ld_fast_v         = [ InPort( Bits1   ) for _ in range( nmem ) ]
    s.ld_fast_rob       = [ InPort( RobTagT ) for _ in range( nmem ) ]
    s.ld_fast_val       = [ InPort( Bits64  ) for _ in range( nmem ) ]

    # 1 Slow Load CDB (dmem miss response / access fault)
    s.ld_resp_v         = InPort( Bits1   )
    s.ld_resp_rob       = InPort( RobTagT )
    s.ld_resp_val       = InPort( Bits64  )
    s.ld_resp_exc       = InPort( Bits1   )
    s.ld_resp_exc_cause = InPort( Bits6   )
    s.ld_resp_exc_tval  = InPort( Bits64  )

    # 2 parallel FPU CDBs
    s.fpu_wb_v          = [ InPort( Bits1   ) for _ in range( nfpu ) ]
    s.fpu_wb_rob        = [ InPort( RobTagT ) for _ in range( nfpu ) ]
    s.fpu_wb_val        = [ InPort( Bits64  ) for _ in range( nfpu ) ]
    s.fpu_wb_fflags     = [ InPort( Bits5   ) for _ in range( nfpu ) ]

    # 2 parallel LSU Store-AGU, Misaligned deferral, DTLB fault + 1 PTW fault
    s.st_agu_v          = [ InPort( Bits1   ) for _ in range( nmem ) ]
    s.st_agu_rob        = [ InPort( RobTagT ) for _ in range( nmem ) ]

    s.mem_mis_v         = [ InPort( Bits1   ) for _ in range( nmem ) ]
    s.mem_mis_rob       = [ InPort( RobTagT ) for _ in range( nmem ) ]
    s.mem_mis_vaddr     = [ InPort( Bits64  ) for _ in range( nmem ) ]
    s.mem_mis_wdata     = [ InPort( Bits64  ) for _ in range( nmem ) ]

    s.mem_flt_v         = [ InPort( Bits1   ) for _ in range( nmem ) ]
    s.mem_flt_rob       = [ InPort( RobTagT ) for _ in range( nmem ) ]
    s.mem_flt_cause     = [ InPort( Bits6   ) for _ in range( nmem ) ]
    s.mem_flt_tval      = [ InPort( Bits64  ) for _ in range( nmem ) ]

    s.ptw_flt_v         = InPort( Bits1   )
    s.ptw_flt_rob       = InPort( RobTagT )
    s.ptw_flt_cause     = InPort( Bits6   )
    s.ptw_flt_tval      = InPort( Bits64  )

    # W-wide dispatch allocation inputs
    s.disp_cnt          = InPort( Bits4  )
    s.disp_pc           = [ InPort( Bits64 ) for _ in range( width ) ]
    s.disp_next_pc      = [ InPort( Bits64 ) for _ in range( width ) ]
    s.disp_raw          = [ InPort( Bits32 ) for _ in range( width ) ]
    s.disp_is_rvc       = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_rd           = [ InPort( Bits5  ) for _ in range( width ) ]
    s.disp_we_x         = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_we_f         = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_is_store     = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_is_ctrl      = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_is_br        = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_is_jalr      = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_br_type      = [ InPort( Bits2  ) for _ in range( width ) ]
    s.disp_ghr          = [ InPort( Bits24 ) for _ in range( width ) ]
    s.disp_bpu_meta     = [ InPort( Bits12 ) for _ in range( width ) ]
    s.disp_mem_is_fp    = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_mem_size     = [ InPort( Bits4  ) for _ in range( width ) ]
    s.disp_mem_uns      = [ InPort( Bits1  ) for _ in range( width ) ]

    # Layer-0 registered pointer & head-window outputs
    s.head              = OutPort( RobTagT )
    s.tail              = OutPort( RobTagT )
    s.cnt               = OutPort( RobCntT )

    # Oldest `width` ROB entries for CommitUnit & same-cycle bypass
    s.head_pc           = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.head_next_pc      = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.head_raw          = [ OutPort( Bits32 ) for _ in range( width ) ]
    s.head_is_rvc       = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_rd           = [ OutPort( Bits5  ) for _ in range( width ) ]
    s.head_we_x         = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_we_f         = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_val          = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.head_fflags       = [ OutPort( Bits5  ) for _ in range( width ) ]
    s.head_is_ctrl      = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_is_br        = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_is_jalr      = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_br_type      = [ OutPort( Bits2  ) for _ in range( width ) ]
    s.head_br_taken     = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_mispred      = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.head_ghr          = [ OutPort( Bits24 ) for _ in range( width ) ]
    s.head_bpu_meta     = [ OutPort( Bits12 ) for _ in range( width ) ]

    # Entry 0 (ROB head) extra misaligned-memory payload for LSU head engine
    s.head0_is_store    = OutPort( Bits1  )
    s.head0_mem_is_fp   = OutPort( Bits1  )
    s.head0_mem_size    = OutPort( Bits4  )
    s.head0_mem_uns     = OutPort( Bits1  )
    s.head0_mem_vaddr   = OutPort( Bits64 )
    s.head0_mem_wdata   = OutPort( Bits64 )

    # Layer-1A / 1B / 2 commit & pointer outputs
    s.st_head_issue     = OutPort( Bits1   )
    s.head_split_start  = OutPort( Bits1   )
    s.st_head_done      = OutPort( Bits1   )
    s.commit_cnt        = OutPort( Bits4   )
    s.commit_trap       = OutPort( Bits1   )
    s.commit_trap_cause = OutPort( Bits6   )
    s.commit_trap_tval  = OutPort( Bits64  )
    s.commit_trap_epc   = OutPort( Bits64  )
    s.next_head         = OutPort( RobTagT )
    s.next_cnt          = OutPort( RobCntT )

    #---------------------------------------------------------------------
    # 512-Entry Circular ROB Storage (O(1) Reset/Flush/Squash)
    #---------------------------------------------------------------------

    s.r_head      = Wire( RobTagT )
    s.r_tail      = Wire( RobTagT )
    s.r_cnt       = Wire( RobCntT )

    s.r_done      = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_pc        = [ Wire( Bits64 ) for _ in range( rob_size ) ]
    s.r_next_pc   = [ Wire( Bits64 ) for _ in range( rob_size ) ]
    s.r_raw       = [ Wire( Bits32 ) for _ in range( rob_size ) ]
    s.r_is_rvc    = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_rd        = [ Wire( Bits5  ) for _ in range( rob_size ) ]
    s.r_we_x      = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_we_f      = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_val       = [ Wire( Bits64 ) for _ in range( rob_size ) ]
    s.r_fflags    = [ Wire( Bits5  ) for _ in range( rob_size ) ]
    s.r_is_store  = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_is_ctrl   = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_is_br     = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_is_jalr   = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_br_type   = [ Wire( Bits2  ) for _ in range( rob_size ) ]
    s.r_br_taken  = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_mispred   = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_ghr       = [ Wire( Bits24 ) for _ in range( rob_size ) ]
    s.r_bpu_meta  = [ Wire( Bits12 ) for _ in range( rob_size ) ]
    s.r_mis_mem   = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_mem_is_fp = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_mem_size  = [ Wire( Bits4  ) for _ in range( rob_size ) ]
    s.r_mem_uns   = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_mem_vaddr = [ Wire( Bits64 ) for _ in range( rob_size ) ]
    s.r_mem_wdata = [ Wire( Bits64 ) for _ in range( rob_size ) ]
    s.r_exc       = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_exc_cause = [ Wire( Bits6  ) for _ in range( rob_size ) ]
    s.r_exc_tval  = [ Wire( Bits64 ) for _ in range( rob_size ) ]

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered Pointer & W-Entry Head Window Exports
    #---------------------------------------------------------------------

    @update
    def up_head_window():
      hi = s.r_head
      s.head            @= hi
      s.tail            @= s.r_tail
      s.cnt             @= s.r_cnt
      s.head0_is_store  @= s.r_is_store[ hi ]
      s.head0_mem_is_fp @= s.r_mem_is_fp[ hi ]
      s.head0_mem_size  @= s.r_mem_size[ hi ]
      s.head0_mem_uns   @= s.r_mem_uns[ hi ]
      s.head0_mem_vaddr @= s.r_mem_vaddr[ hi ]
      s.head0_mem_wdata @= s.r_mem_wdata[ hi ]

      for k in range( width ):
        ci = hi + RobTagT( k )
        s.head_pc[ k ]       @= s.r_pc[ ci ]
        s.head_next_pc[ k ]  @= s.r_next_pc[ ci ]
        s.head_raw[ k ]      @= s.r_raw[ ci ]
        s.head_is_rvc[ k ]   @= s.r_is_rvc[ ci ]
        s.head_rd[ k ]       @= s.r_rd[ ci ]
        s.head_we_x[ k ]     @= s.r_we_x[ ci ]
        s.head_we_f[ k ]     @= s.r_we_f[ ci ]
        s.head_val[ k ]      @= s.r_val[ ci ]
        s.head_fflags[ k ]   @= s.r_fflags[ ci ]
        s.head_is_ctrl[ k ]  @= s.r_is_ctrl[ ci ]
        s.head_is_br[ k ]    @= s.r_is_br[ ci ]
        s.head_is_jalr[ k ]  @= s.r_is_jalr[ ci ]
        s.head_br_type[ k ]  @= s.r_br_type[ ci ]
        s.head_br_taken[ k ] @= s.r_br_taken[ ci ]
        s.head_mispred[ k ]  @= s.r_mispred[ ci ]
        s.head_ghr[ k ]      @= s.r_ghr[ ci ]
        s.head_bpu_meta[ k ] @= s.r_bpu_meta[ ci ]

    #---------------------------------------------------------------------
    # 1A. Tag-Indexed Source Operand Read Ports (3*W ports, Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_src_read():
      for i in range( nsrc ):
        ti = s.src_tag[ i ]
        s.src_done[ i ] @= s.r_done[ ti ]
        s.src_val[ i ]  @= s.r_val[ ti ]

    #---------------------------------------------------------------------
    # 1B. Head Action Requests (Independent of dmem_resp_* — Acyclic!)
    #---------------------------------------------------------------------

    @update
    def up_head_req():
      st_iss = b1( 0 )
      spl_st = b1( 0 )
      if s.head_idle & ( ~s.dmem_is_commit_st ) & ( s.r_cnt != RobCntT( 0 ) ):
        hi = s.r_head
        if s.r_mis_mem[ hi ] == b1( 1 ):
          spl_st = b1( 1 )
        elif s.r_done[ hi ] & ( ~s.r_exc[ hi ] ) & s.r_is_store[ hi ]:
          st_iss = b1( 1 )
      s.st_head_issue    @= st_iss
      s.head_split_start @= spl_st

    #---------------------------------------------------------------------
    # 1C. W-Wide In-Order Commit & Precise Trap Evaluation
    #---------------------------------------------------------------------

    @update
    def up_commit_eval():
      c_cnt   = b4( 0 )
      c_trap  = b1( 0 )
      c_tc    = b6( 0 )
      c_tv    = b64( 0 )
      c_epc   = s.arch_pc
      st_done = b1( 0 )

      if s.head_idle == b1( 1 ):
        if s.dmem_is_commit_st == b1( 1 ):
          if s.dmem_resp_val == b1( 1 ):
            if s.dmem_resp_err == b1( 1 ):
              c_trap = b1( 1 )
              c_tc   = b6( CAUSE_STORE_ACCESS_FAULT )
              c_tv   = s.sq_head_vaddr
              c_epc  = s.r_pc[ s.r_head ]
            else:
              st_done = b1( 1 )
              c_cnt   = b4( 1 )
              stop_c  = b1( 0 )
              for c in range( 1, width ):
                if stop_c == b1( 0 ):
                  if RobCntT( c ) < s.r_cnt:
                    ci = s.r_head + RobTagT( c )
                    if (
                      s.r_done[ ci ] & ( ~s.r_exc[ ci ] ) &
                      ( ~s.r_is_store[ ci ] ) & ( ~s.r_mis_mem[ ci ] )
                    ):
                      c_cnt = c_cnt + b4( 1 )
                    else:
                      stop_c = b1( 1 )
                  else:
                    stop_c = b1( 1 )
        elif s.r_cnt != RobCntT( 0 ):
          hi = s.r_head
          if ( s.r_mis_mem[ hi ] == b1( 0 ) ) & ( s.r_done[ hi ] == b1( 1 ) ):
            if s.r_exc[ hi ] == b1( 1 ):
              c_trap = b1( 1 )
              c_tc   = s.r_exc_cause[ hi ]
              c_tv   = s.r_exc_tval[ hi ]
              c_epc  = s.r_pc[ hi ]
            elif s.r_is_store[ hi ] == b1( 0 ):
              stop_c = b1( 0 )
              for c in range( width ):
                if stop_c == b1( 0 ):
                  if RobCntT( c ) < s.r_cnt:
                    ci = s.r_head + RobTagT( c )
                    if (
                      s.r_done[ ci ] & ( ~s.r_exc[ ci ] ) &
                      ( ~s.r_is_store[ ci ] ) & ( ~s.r_mis_mem[ ci ] )
                    ):
                      c_cnt = c_cnt + b4( 1 )
                    else:
                      stop_c = b1( 1 )
                  else:
                    stop_c = b1( 1 )

      s.commit_cnt        @= c_cnt
      s.commit_trap       @= c_trap
      s.commit_trap_cause @= c_tc
      s.commit_trap_tval  @= c_tv
      s.commit_trap_epc   @= c_epc
      s.st_head_done      @= st_done

    #---------------------------------------------------------------------
    # 2. Post-Commit Head & Occupancy Pointers
    #---------------------------------------------------------------------

    @update
    def up_next_ptrs():
      if s.head_pop_one == b1( 1 ):
        s.next_head @= s.r_head + RobTagT( 1 )
        s.next_cnt  @= s.r_cnt - RobCntT( 1 )
      elif s.commit_cnt != b4( 0 ):
        s.next_head @= s.r_head + zext( s.commit_cnt, tag_bits )
        s.next_cnt  @= s.r_cnt - zext( s.commit_cnt, cnt_bits )
      else:
        s.next_head @= s.r_head
        s.next_cnt  @= s.r_cnt

    #---------------------------------------------------------------------
    # 3. Sequential O(1) Reset/Flush/Squash, Multi-CDB WB & W-Wide Dispatch
    #---------------------------------------------------------------------

    @update_ff
    def up_rob_ff():
      if s.reset | s.flush:
        s.r_head <<= RobTagT( 0 )
        s.r_tail <<= RobTagT( 0 )
        s.r_cnt  <<= RobCntT( 0 )
      else:
        # 1. Multi-CDB out-of-order completion writebacks
        for p in range( nalu ):
          if s.alu_wb_v[ p ] == b1( 1 ):
            ri = s.alu_wb_rob[ p ]
            s.r_done[ ri ]     <<= b1( 1 )
            s.r_val[ ri ]      <<= s.alu_wb_val[ p ]
            s.r_br_taken[ ri ] <<= s.alu_wb_br_tkn[ p ]
            s.r_next_pc[ ri ]  <<= s.alu_wb_next_pc[ p ]
            s.r_mispred[ ri ]  <<= s.alu_wb_mispred[ p ]

        for p in range( nmem ):
          if s.ld_fast_v[ p ] == b1( 1 ):
            ri = s.ld_fast_rob[ p ]
            s.r_done[ ri ] <<= b1( 1 )
            s.r_val[ ri ]  <<= s.ld_fast_val[ p ]

        if s.ld_resp_v == b1( 1 ):
          ri = s.ld_resp_rob
          s.r_done[ ri ] <<= b1( 1 )
          s.r_val[ ri ]  <<= s.ld_resp_val
        elif s.ld_resp_exc == b1( 1 ):
          ri = s.ld_resp_rob
          s.r_done[ ri ]      <<= b1( 1 )
          s.r_exc[ ri ]       <<= b1( 1 )
          s.r_exc_cause[ ri ] <<= s.ld_resp_exc_cause
          s.r_exc_tval[ ri ]  <<= s.ld_resp_exc_tval

        for p in range( nfpu ):
          if s.fpu_wb_v[ p ] == b1( 1 ):
            ri = s.fpu_wb_rob[ p ]
            s.r_done[ ri ]   <<= b1( 1 )
            s.r_val[ ri ]    <<= s.fpu_wb_val[ p ]
            s.r_fflags[ ri ] <<= s.fpu_wb_fflags[ p ]

        for p in range( nmem ):
          if s.st_agu_v[ p ] == b1( 1 ):
            s.r_done[ s.st_agu_rob[ p ] ] <<= b1( 1 )

          if s.mem_mis_v[ p ] == b1( 1 ):
            ri = s.mem_mis_rob[ p ]
            s.r_mis_mem[ ri ]   <<= b1( 1 )
            s.r_mem_vaddr[ ri ] <<= s.mem_mis_vaddr[ p ]
            s.r_mem_wdata[ ri ] <<= s.mem_mis_wdata[ p ]

          if s.mem_flt_v[ p ] == b1( 1 ):
            ri = s.mem_flt_rob[ p ]
            s.r_done[ ri ]      <<= b1( 1 )
            s.r_exc[ ri ]       <<= b1( 1 )
            s.r_exc_cause[ ri ] <<= s.mem_flt_cause[ p ]
            s.r_exc_tval[ ri ]  <<= s.mem_flt_tval[ p ]

        if s.ptw_flt_v == b1( 1 ):
          ri = s.ptw_flt_rob
          s.r_done[ ri ]      <<= b1( 1 )
          s.r_exc[ ri ]       <<= b1( 1 )
          s.r_exc_cause[ ri ] <<= s.ptw_flt_cause
          s.r_exc_tval[ ri ]  <<= s.ptw_flt_tval

        # 2. O(1) Circular Branch Squash vs. W-Wide Dispatch Allocation
        if s.squash_en == b1( 1 ):
          surv = zext( s.squash_rob - s.next_head, cnt_bits ) + RobCntT( 1 )
          s.r_head <<= s.next_head
          s.r_tail <<= s.squash_rob + RobTagT( 1 )
          s.r_cnt  <<= surv
        else:
          for k in range( width ):
            if b4( k ) < s.disp_cnt:
              ri = s.r_tail + RobTagT( k )
              s.r_done[ ri ]      <<= b1( 0 )
              s.r_pc[ ri ]        <<= s.disp_pc[ k ]
              s.r_next_pc[ ri ]   <<= s.disp_next_pc[ k ]
              s.r_raw[ ri ]       <<= s.disp_raw[ k ]
              s.r_is_rvc[ ri ]    <<= s.disp_is_rvc[ k ]
              s.r_rd[ ri ]        <<= s.disp_rd[ k ]
              s.r_we_x[ ri ]      <<= s.disp_we_x[ k ]
              s.r_we_f[ ri ]      <<= s.disp_we_f[ k ]
              s.r_val[ ri ]       <<= b64( 0 )
              s.r_fflags[ ri ]    <<= b5( 0 )
              s.r_is_store[ ri ]  <<= s.disp_is_store[ k ]
              s.r_is_ctrl[ ri ]   <<= s.disp_is_ctrl[ k ]
              s.r_is_br[ ri ]     <<= s.disp_is_br[ k ]
              s.r_is_jalr[ ri ]   <<= s.disp_is_jalr[ k ]
              s.r_br_type[ ri ]   <<= s.disp_br_type[ k ]
              s.r_br_taken[ ri ]  <<= b1( 0 )
              s.r_mispred[ ri ]   <<= b1( 0 )
              s.r_ghr[ ri ]       <<= s.disp_ghr[ k ]
              s.r_bpu_meta[ ri ]  <<= s.disp_bpu_meta[ k ]
              s.r_mis_mem[ ri ]   <<= b1( 0 )
              s.r_mem_is_fp[ ri ] <<= s.disp_mem_is_fp[ k ]
              s.r_mem_size[ ri ]  <<= s.disp_mem_size[ k ]
              s.r_mem_uns[ ri ]   <<= s.disp_mem_uns[ k ]
              s.r_mem_vaddr[ ri ] <<= b64( 0 )
              s.r_mem_wdata[ ri ] <<= b64( 0 )
              s.r_exc[ ri ]       <<= b1( 0 )
              s.r_exc_cause[ ri ] <<= b6( 0 )
              s.r_exc_tval[ ri ]  <<= b64( 0 )

          s.r_head <<= s.next_head
          s.r_tail <<= s.r_tail + zext( s.disp_cnt, tag_bits )
          s.r_cnt  <<= s.next_cnt + zext( s.disp_cnt, cnt_bits )

  #-----------------------------------------------------------------------
  # Compact Occupancy Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.flush ):
      return "~ROB   "
    if int( s.squash_en ):
      return "!ROB   "
    return f"ROB{int( s.r_cnt ):03d}"

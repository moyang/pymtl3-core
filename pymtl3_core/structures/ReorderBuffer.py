"""
==========================================================================
ReorderBuffer.py
==========================================================================
Parameterized circular Reorder Buffer (ROB) supporting W-wide superscalar
dispatch, multi-CDB out-of-order completion, W-wide in-order commit,
head-serialized store/misaligned-memory retirement, full flush, and eager
partial branch misprediction squash.

Combinational logic is split into strictly acyclic layers:
  - Layer 0 (`up_state_out`): Pure registered ROB state & pointers.
  - Layer 1A (`up_head_req`): Head store-issue and misaligned-split start
    signals (independent of `dmem_resp_*` to avoid bus-response loops).
  - Layer 1B (`up_commit_eval`): W-wide in-order commit count, head store
    completion, and precise commit-trap detection.
  - Layer 2 (`up_next_ptrs`): Post-commit `next_head` and `next_cnt` for
    same-cycle dispatch free-space calculation and RAT recovery.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..isa.defs import CAUSE_STORE_ACCESS_FAULT

#-------------------------------------------------------------------------
# ReorderBuffer
#-------------------------------------------------------------------------

class ReorderBuffer( Component ):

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

    # Commit-evaluation & head-pop inputs
    s.head_idle         = InPort( Bits1  )
    s.dmem_is_commit_st = InPort( Bits1  )
    s.dmem_resp_val     = InPort( Bits1  )
    s.dmem_resp_err     = InPort( Bits1  )
    s.sq_head_vaddr     = InPort( Bits64 )
    s.arch_pc           = InPort( Bits64 )
    s.head_pop_one      = InPort( Bits1  )

    # Flush & partial branch squash
    s.flush             = InPort( Bits1   )
    s.squash_en         = InPort( Bits1   )
    s.squash_rob        = InPort( RobTagT )

    # W parallel ALU CDB writebacks (including branch resolution)
    s.alu_wb_v          = [ InPort( Bits1   ) for _ in range( width ) ]
    s.alu_wb_rob        = [ InPort( RobTagT ) for _ in range( width ) ]
    s.alu_wb_val        = [ InPort( Bits64  ) for _ in range( width ) ]
    s.alu_wb_br_tkn     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.alu_wb_next_pc    = [ InPort( Bits64  ) for _ in range( width ) ]

    # Returning speculative load CDB (value or access-fault exception)
    s.ld_resp_v         = InPort( Bits1   )
    s.ld_resp_rob       = InPort( RobTagT )
    s.ld_resp_val       = InPort( Bits64  )
    s.ld_resp_exc       = InPort( Bits1   )
    s.ld_resp_exc_cause = InPort( Bits6   )
    s.ld_resp_exc_tval  = InPort( Bits64  )

    # Store-to-load forwarding CDB
    s.ld_fwd_v          = InPort( Bits1   )
    s.ld_fwd_rob        = InPort( RobTagT )
    s.ld_fwd_val        = InPort( Bits64  )

    # FPU CDB
    s.fpu_wb_v          = InPort( Bits1   )
    s.fpu_wb_rob        = InPort( RobTagT )
    s.fpu_wb_val        = InPort( Bits64  )
    s.fpu_wb_fflags     = InPort( Bits5   )

    # LSU Store-AGU completion, misaligned deferral, DTLB fault, PTW fault
    s.st_agu_v          = InPort( Bits1   )
    s.st_agu_rob        = InPort( RobTagT )

    s.mem_mis_v         = InPort( Bits1   )
    s.mem_mis_rob       = InPort( RobTagT )
    s.mem_mis_vaddr     = InPort( Bits64  )
    s.mem_mis_wdata     = InPort( Bits64  )

    s.mem_flt_v         = InPort( Bits1   )
    s.mem_flt_rob       = InPort( RobTagT )
    s.mem_flt_cause     = InPort( Bits6   )
    s.mem_flt_tval      = InPort( Bits64  )

    s.ptw_flt_v         = InPort( Bits1   )
    s.ptw_flt_rob       = InPort( RobTagT )
    s.ptw_flt_cause     = InPort( Bits6   )
    s.ptw_flt_tval      = InPort( Bits64  )

    # W-wide dispatch allocation inputs
    s.disp_cnt          = InPort( Bits4 )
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
    s.disp_br_type      = [ InPort( Bits2  ) for _ in range( width ) ]
    s.disp_ghr          = [ InPort( Bits6  ) for _ in range( width ) ]
    s.disp_ras_sp       = [ InPort( Bits3  ) for _ in range( width ) ]
    s.disp_mem_is_fp    = [ InPort( Bits1  ) for _ in range( width ) ]
    s.disp_mem_size     = [ InPort( Bits4  ) for _ in range( width ) ]
    s.disp_mem_uns      = [ InPort( Bits1  ) for _ in range( width ) ]

    # Layer-0 registered state outputs
    s.head              = OutPort( RobTagT )
    s.tail              = OutPort( RobTagT )
    s.cnt               = OutPort( RobCntT )

    s.valid             = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.done              = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.pc                = [ OutPort( Bits64 ) for _ in range( rob_size ) ]
    s.next_pc           = [ OutPort( Bits64 ) for _ in range( rob_size ) ]
    s.raw               = [ OutPort( Bits32 ) for _ in range( rob_size ) ]
    s.is_rvc            = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.rd                = [ OutPort( Bits5  ) for _ in range( rob_size ) ]
    s.we_x              = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.we_f              = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.val               = [ OutPort( Bits64 ) for _ in range( rob_size ) ]
    s.fflags            = [ OutPort( Bits5  ) for _ in range( rob_size ) ]
    s.is_store          = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.is_ctrl           = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.is_br             = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.br_type           = [ OutPort( Bits2  ) for _ in range( rob_size ) ]
    s.br_taken          = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.ghr               = [ OutPort( Bits6  ) for _ in range( rob_size ) ]
    s.ras_sp            = [ OutPort( Bits3  ) for _ in range( rob_size ) ]
    s.mis_mem           = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.mem_is_fp         = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.mem_size          = [ OutPort( Bits4  ) for _ in range( rob_size ) ]
    s.mem_uns           = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.mem_vaddr         = [ OutPort( Bits64 ) for _ in range( rob_size ) ]
    s.mem_wdata         = [ OutPort( Bits64 ) for _ in range( rob_size ) ]
    s.exc               = [ OutPort( Bits1  ) for _ in range( rob_size ) ]
    s.exc_cause         = [ OutPort( Bits6  ) for _ in range( rob_size ) ]
    s.exc_tval          = [ OutPort( Bits64 ) for _ in range( rob_size ) ]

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
    # Internal Storage
    #---------------------------------------------------------------------

    s.r_head      = Wire( RobTagT )
    s.r_tail      = Wire( RobTagT )
    s.r_cnt       = Wire( RobCntT )

    s.r_valid     = [ Wire( Bits1  ) for _ in range( rob_size ) ]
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
    s.r_br_type   = [ Wire( Bits2  ) for _ in range( rob_size ) ]
    s.r_br_taken  = [ Wire( Bits1  ) for _ in range( rob_size ) ]
    s.r_ghr       = [ Wire( Bits6  ) for _ in range( rob_size ) ]
    s.r_ras_sp    = [ Wire( Bits3  ) for _ in range( rob_size ) ]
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
    # 0. Layer-0 Registered Outputs
    #---------------------------------------------------------------------

    @update
    def up_state_out():
      s.head @= s.r_head
      s.tail @= s.r_tail
      s.cnt  @= s.r_cnt
      for i in range( rob_size ):
        s.valid[ i ]     @= s.r_valid[ i ]
        s.done[ i ]      @= s.r_done[ i ]
        s.pc[ i ]        @= s.r_pc[ i ]
        s.next_pc[ i ]   @= s.r_next_pc[ i ]
        s.raw[ i ]       @= s.r_raw[ i ]
        s.is_rvc[ i ]    @= s.r_is_rvc[ i ]
        s.rd[ i ]        @= s.r_rd[ i ]
        s.we_x[ i ]      @= s.r_we_x[ i ]
        s.we_f[ i ]      @= s.r_we_f[ i ]
        s.val[ i ]       @= s.r_val[ i ]
        s.fflags[ i ]    @= s.r_fflags[ i ]
        s.is_store[ i ]  @= s.r_is_store[ i ]
        s.is_ctrl[ i ]   @= s.r_is_ctrl[ i ]
        s.is_br[ i ]     @= s.r_is_br[ i ]
        s.br_type[ i ]   @= s.r_br_type[ i ]
        s.br_taken[ i ]  @= s.r_br_taken[ i ]
        s.ghr[ i ]       @= s.r_ghr[ i ]
        s.ras_sp[ i ]    @= s.r_ras_sp[ i ]
        s.mis_mem[ i ]   @= s.r_mis_mem[ i ]
        s.mem_is_fp[ i ] @= s.r_mem_is_fp[ i ]
        s.mem_size[ i ]  @= s.r_mem_size[ i ]
        s.mem_uns[ i ]   @= s.r_mem_uns[ i ]
        s.mem_vaddr[ i ] @= s.r_mem_vaddr[ i ]
        s.mem_wdata[ i ] @= s.r_mem_wdata[ i ]
        s.exc[ i ]       @= s.r_exc[ i ]
        s.exc_cause[ i ] @= s.r_exc_cause[ i ]
        s.exc_tval[ i ]  @= s.r_exc_tval[ i ]

    #---------------------------------------------------------------------
    # 1A. Head Action Requests (Independent of dmem_resp_* — Acyclic!)
    #---------------------------------------------------------------------

    @update
    def up_head_req():
      st_iss = b1( 0 )
      spl_st = b1( 0 )
      if s.head_idle & ( ~s.dmem_is_commit_st ) & ( s.r_cnt != RobCntT( 0 ) ):
        hi = s.r_head
        if s.r_valid[ hi ] == b1( 1 ):
          if s.r_mis_mem[ hi ] == b1( 1 ):
            spl_st = b1( 1 )
          elif s.r_done[ hi ] & ( ~s.r_exc[ hi ] ) & s.r_is_store[ hi ]:
            st_iss = b1( 1 )
      s.st_head_issue    @= st_iss
      s.head_split_start @= spl_st

    #---------------------------------------------------------------------
    # 1B. W-Wide In-Order Commit & Precise Trap Evaluation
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
                      s.r_valid[ ci ] & s.r_done[ ci ] &
                      ( ~s.r_exc[ ci ] ) & ( ~s.r_is_store[ ci ] ) &
                      ( ~s.r_mis_mem[ ci ] )
                    ):
                      c_cnt = c_cnt + b4( 1 )
                    else:
                      stop_c = b1( 1 )
                  else:
                    stop_c = b1( 1 )
        elif s.r_cnt != RobCntT( 0 ):
          hi = s.r_head
          if s.r_valid[ hi ] == b1( 1 ):
            if (
              ( s.r_mis_mem[ hi ] == b1( 0 ) ) &
              ( s.r_done[ hi ] == b1( 1 ) )
            ):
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
                        s.r_valid[ ci ] & s.r_done[ ci ] &
                        ( ~s.r_exc[ ci ] ) & ( ~s.r_is_store[ ci ] ) &
                        ( ~s.r_mis_mem[ ci ] )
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
    # 3. Sequential Commit, Writebacks, Partial Squash & Dispatch Alloc
    #---------------------------------------------------------------------

    @update_ff
    def up_rob_ff():
      if s.reset | s.flush:
        s.r_head <<= RobTagT( 0 )
        s.r_tail <<= RobTagT( 0 )
        s.r_cnt  <<= RobCntT( 0 )
        for i in range( rob_size ):
          s.r_valid[ i ] <<= b1( 0 )
          s.r_done[ i ]  <<= b1( 0 )
          if s.reset:
            s.r_pc[ i ]        <<= b64( 0 )
            s.r_next_pc[ i ]   <<= b64( 0 )
            s.r_raw[ i ]       <<= b32( 0 )
            s.r_is_rvc[ i ]    <<= b1( 0 )
            s.r_rd[ i ]        <<= b5( 0 )
            s.r_we_x[ i ]      <<= b1( 0 )
            s.r_we_f[ i ]      <<= b1( 0 )
            s.r_val[ i ]       <<= b64( 0 )
            s.r_fflags[ i ]    <<= b5( 0 )
            s.r_is_store[ i ]  <<= b1( 0 )
            s.r_is_ctrl[ i ]   <<= b1( 0 )
            s.r_is_br[ i ]     <<= b1( 0 )
            s.r_br_type[ i ]   <<= b2( 0 )
            s.r_br_taken[ i ]  <<= b1( 0 )
            s.r_ghr[ i ]       <<= b6( 0 )
            s.r_ras_sp[ i ]    <<= b3( 0 )
            s.r_mis_mem[ i ]   <<= b1( 0 )
            s.r_mem_is_fp[ i ] <<= b1( 0 )
            s.r_mem_size[ i ]  <<= b4( 8 )
            s.r_mem_uns[ i ]   <<= b1( 0 )
            s.r_mem_vaddr[ i ] <<= b64( 0 )
            s.r_mem_wdata[ i ] <<= b64( 0 )
            s.r_exc[ i ]       <<= b1( 0 )
            s.r_exc_cause[ i ] <<= b6( 0 )
            s.r_exc_tval[ i ]  <<= b64( 0 )
      else:
        br_age = s.squash_rob - s.r_head

        # 1. Retire committed / head-split entries
        if s.head_pop_one == b1( 1 ):
          s.r_valid[ s.r_head ] <<= b1( 0 )
        elif s.commit_cnt != b4( 0 ):
          for c in range( width ):
            if b4( c ) < s.commit_cnt:
              ci = s.r_head + RobTagT( c )
              s.r_valid[ ci ] <<= b1( 0 )

        # 2. Out-of-order CDB & LSU writebacks (filter younger if squash)
        for p in range( width ):
          if s.alu_wb_v[ p ] == b1( 1 ):
            r_p    = s.alu_wb_rob[ p ]
            keep_p = ( ~s.squash_en ) | ( ( r_p - s.r_head ) <= br_age )
            if keep_p == b1( 1 ):
              s.r_val[ r_p ]      <<= s.alu_wb_val[ p ]
              s.r_done[ r_p ]     <<= b1( 1 )
              s.r_br_taken[ r_p ] <<= s.alu_wb_br_tkn[ p ]
              s.r_next_pc[ r_p ]  <<= s.alu_wb_next_pc[ p ]

        if s.ld_resp_v == b1( 1 ):
          r_l    = s.ld_resp_rob
          keep_l = ( ~s.squash_en ) | ( ( r_l - s.r_head ) <= br_age )
          if keep_l == b1( 1 ):
            s.r_val[ r_l ]  <<= s.ld_resp_val
            s.r_done[ r_l ] <<= b1( 1 )
        elif s.ld_resp_exc == b1( 1 ):
          r_l    = s.ld_resp_rob
          keep_l = ( ~s.squash_en ) | ( ( r_l - s.r_head ) <= br_age )
          if keep_l == b1( 1 ):
            s.r_exc[ r_l ]       <<= b1( 1 )
            s.r_exc_cause[ r_l ] <<= s.ld_resp_exc_cause
            s.r_exc_tval[ r_l ]  <<= s.ld_resp_exc_tval
            s.r_done[ r_l ]      <<= b1( 1 )

        if s.ld_fwd_v == b1( 1 ):
          r_f    = s.ld_fwd_rob
          keep_f = ( ~s.squash_en ) | ( ( r_f - s.r_head ) <= br_age )
          if keep_f == b1( 1 ):
            s.r_val[ r_f ]  <<= s.ld_fwd_val
            s.r_done[ r_f ] <<= b1( 1 )

        if s.fpu_wb_v == b1( 1 ):
          r_fp    = s.fpu_wb_rob
          keep_fp = ( ~s.squash_en ) | ( ( r_fp - s.r_head ) <= br_age )
          if keep_fp == b1( 1 ):
            s.r_val[ r_fp ]    <<= s.fpu_wb_val
            s.r_fflags[ r_fp ] <<= s.fpu_wb_fflags
            s.r_done[ r_fp ]   <<= b1( 1 )

        if s.st_agu_v == b1( 1 ):
          r_s    = s.st_agu_rob
          keep_s = ( ~s.squash_en ) | ( ( r_s - s.r_head ) <= br_age )
          if keep_s == b1( 1 ):
            s.r_done[ r_s ] <<= b1( 1 )

        if s.mem_mis_v == b1( 1 ):
          r_m    = s.mem_mis_rob
          keep_m = ( ~s.squash_en ) | ( ( r_m - s.r_head ) <= br_age )
          if keep_m == b1( 1 ):
            s.r_mis_mem[ r_m ]   <<= b1( 1 )
            s.r_mem_vaddr[ r_m ] <<= s.mem_mis_vaddr
            s.r_mem_wdata[ r_m ] <<= s.mem_mis_wdata

        if s.mem_flt_v == b1( 1 ):
          r_fl    = s.mem_flt_rob
          keep_fl = ( ~s.squash_en ) | ( ( r_fl - s.r_head ) <= br_age )
          if keep_fl == b1( 1 ):
            s.r_exc[ r_fl ]       <<= b1( 1 )
            s.r_exc_cause[ r_fl ] <<= s.mem_flt_cause
            s.r_exc_tval[ r_fl ]  <<= s.mem_flt_tval
            s.r_done[ r_fl ]      <<= b1( 1 )

        if s.ptw_flt_v == b1( 1 ):
          r_pt    = s.ptw_flt_rob
          keep_pt = ( ~s.squash_en ) | ( ( r_pt - s.r_head ) <= br_age )
          if keep_pt == b1( 1 ):
            s.r_exc[ r_pt ]       <<= b1( 1 )
            s.r_exc_cause[ r_pt ] <<= s.ptw_flt_cause
            s.r_exc_tval[ r_pt ]  <<= s.ptw_flt_tval
            s.r_done[ r_pt ]      <<= b1( 1 )

        # 3. Eager partial branch squash vs. W-wide dispatch allocation
        if s.squash_en == b1( 1 ):
          for i in range( rob_size ):
            if s.r_valid[ i ] & ( ( RobTagT( i ) - s.r_head ) > br_age ):
              s.r_valid[ i ] <<= b1( 0 )
              s.r_done[ i ]  <<= b1( 0 )
          s.r_head <<= s.next_head
          s.r_tail <<= s.squash_rob + RobTagT( 1 )
          surv = zext( s.squash_rob - s.next_head, cnt_bits )
          s.r_cnt  <<= surv + RobCntT( 1 )
        else:
          for k in range( width ):
            if b4( k ) < s.disp_cnt:
              r_new = s.r_tail + RobTagT( k )
              s.r_valid[ r_new ]     <<= b1( 1 )
              s.r_done[ r_new ]      <<= b1( 0 )
              s.r_pc[ r_new ]        <<= s.disp_pc[ k ]
              s.r_next_pc[ r_new ]   <<= s.disp_next_pc[ k ]
              s.r_raw[ r_new ]       <<= s.disp_raw[ k ]
              s.r_is_rvc[ r_new ]    <<= s.disp_is_rvc[ k ]
              s.r_rd[ r_new ]        <<= s.disp_rd[ k ]
              s.r_we_x[ r_new ]      <<= s.disp_we_x[ k ]
              s.r_we_f[ r_new ]      <<= s.disp_we_f[ k ]
              s.r_val[ r_new ]       <<= b64( 0 )
              s.r_fflags[ r_new ]    <<= b5( 0 )
              s.r_is_store[ r_new ]  <<= s.disp_is_store[ k ]
              s.r_is_ctrl[ r_new ]   <<= s.disp_is_ctrl[ k ]
              s.r_is_br[ r_new ]     <<= s.disp_is_br[ k ]
              s.r_br_type[ r_new ]   <<= s.disp_br_type[ k ]
              s.r_br_taken[ r_new ]  <<= b1( 0 )
              s.r_ghr[ r_new ]       <<= s.disp_ghr[ k ]
              s.r_ras_sp[ r_new ]    <<= s.disp_ras_sp[ k ]
              s.r_mis_mem[ r_new ]   <<= b1( 0 )
              s.r_mem_is_fp[ r_new ] <<= s.disp_mem_is_fp[ k ]
              s.r_mem_size[ r_new ]  <<= s.disp_mem_size[ k ]
              s.r_mem_uns[ r_new ]   <<= s.disp_mem_uns[ k ]
              s.r_mem_vaddr[ r_new ] <<= b64( 0 )
              s.r_mem_wdata[ r_new ] <<= b64( 0 )
              s.r_exc[ r_new ]       <<= b1( 0 )
              s.r_exc_cause[ r_new ] <<= b6( 0 )
              s.r_exc_tval[ r_new ]  <<= b64( 0 )

          s.r_head <<= s.next_head
          s.r_tail <<= s.r_tail + zext( s.disp_cnt, tag_bits )
          s.r_cnt  <<= s.next_cnt + zext( s.disp_cnt, cnt_bits )

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    head = int( s.r_head )
    cnt  = int( s.r_cnt )
    mask = len( s.r_done ) - 1
    chars = [
      "*" if int( s.r_done[ ( head + k ) & mask ] ) else "."
      for k in range( min( cnt, 16 ) )
    ]
    if cnt > 16:
      chars[ -1 ] = "+"
    return "".join( chars ).ljust( 16 )

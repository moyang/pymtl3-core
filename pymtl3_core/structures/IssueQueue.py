"""
==========================================================================
IssueQueue.py
==========================================================================
Parameterized unified out-of-order Issue Queue (IQ) with age-ordered
selection across W parallel ALU ports, 1 Memory (Load/Store-AGU) port,
and 1 FPU port, plus multi-CDB tag wakeup, same-cycle freed-slot reuse,
full flush, and eager partial branch squash.

Combinational logic is split into strictly acyclic layers:
  - Layer 1 (`up_select`): Pure age-ordered selection from registered IQ
    state (`rob_head`, `has_unr_st`, `oldest_unr_st_age`, `fpu_busy`),
    muxing selected entry payloads directly onto execution port outputs.
  - Layer 2 (`up_free_cnt`): Separate `@update` block computing the
    post-issue free slot count and occupancy mask for same-cycle dispatch
    (breaks any combinational path from `mem_dealloc_en` back to
    `up_select`).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# Functional Unit Class Constants
#-------------------------------------------------------------------------

FU_ALU = 0
FU_MEM = 1
FU_FPU = 2

#-------------------------------------------------------------------------
# IssueQueue
#-------------------------------------------------------------------------

class IssueQueue( Component ):

  def construct(
    s,
    width    : int = 5,
    iq_size  : int = 16,
    rob_size : int = 32,
    sq_size  : int = 8,
    nwake    : int = 0,
  ):
    assert 1 <= width <= 8
    assert iq_size in ( 8, 16, 32 )
    assert rob_size in ( 16, 32, 64 )
    assert sq_size in ( 4, 8, 16 )

    if nwake == 0:
      nwake = width + 4

    iq_idx_bits = iq_size.bit_length() - 1
    iq_cnt_bits = iq_size.bit_length()
    rob_bits    = rob_size.bit_length() - 1
    sq_idx_bits = sq_size.bit_length() - 1

    IqIdxT  = mk_bits( iq_idx_bits )
    IqCntT  = mk_bits( iq_cnt_bits )
    IqMaskT = mk_bits( iq_size )
    RobTagT = mk_bits( rob_bits )
    SqIdxT  = mk_bits( sq_idx_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Age-ordering & execution-gating inputs (Layer 1)
    s.rob_head          = InPort( RobTagT )
    s.has_unr_st        = InPort( Bits1   )
    s.oldest_unr_st_age = InPort( RobTagT )
    s.fpu_busy          = InPort( Bits1   )

    # Flush, branch squash, and memory/PTW deallocation inputs
    s.flush             = InPort( Bits1   )
    s.squash_en         = InPort( Bits1   )
    s.squash_rob        = InPort( RobTagT )
    s.mem_dealloc_en    = InPort( Bits1   )
    s.ptw_flt_dealloc   = InPort( Bits1   )
    s.ptw_flt_iq_idx    = InPort( IqIdxT  )

    # Multi-CDB wakeup buses (0..nwake-1)
    s.wake_v            = [ InPort( Bits1   ) for _ in range( nwake ) ]
    s.wake_rob          = [ InPort( RobTagT ) for _ in range( nwake ) ]
    s.wake_val          = [ InPort( Bits64  ) for _ in range( nwake ) ]

    # W-wide dispatch allocation inputs
    s.disp_cnt          = InPort( Bits4 )
    s.disp_rob          = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_fu           = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_pc           = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_inst_len     = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_imm          = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_alu_op       = [ InPort( Bits5   ) for _ in range( width ) ]
    s.disp_alu_a_pc     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_alu_b_imm    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_br        = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_br_f3        = [ InPort( Bits3   ) for _ in range( width ) ]
    s.disp_is_jal       = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_jalr      = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_br_type      = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_pred_tkn     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_pred_tgt     = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_ghr          = [ InPort( Bits6   ) for _ in range( width ) ]
    s.disp_ras_sp       = [ InPort( Bits3   ) for _ in range( width ) ]
    s.disp_is_store     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_fp_mem    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_mem_size     = [ InPort( Bits4   ) for _ in range( width ) ]
    s.disp_mem_uns      = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_sq_idx       = [ InPort( SqIdxT  ) for _ in range( width ) ]
    s.disp_fpu_op       = [ InPort( Bits5   ) for _ in range( width ) ]
    s.disp_fpu_dbl      = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_fpu_rm       = [ InPort( Bits3   ) for _ in range( width ) ]
    s.disp_s1_rdy       = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s1_tag       = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s1_val       = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_s2_rdy       = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s2_tag       = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s2_val       = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_s3_rdy       = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s3_tag       = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s3_val       = [ InPort( Bits64  ) for _ in range( width ) ]

    # Layer-1 selected ALU port outputs (W parallel lanes)
    s.sel_alu_v         = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.sel_alu_iq        = [ OutPort( IqIdxT  ) for _ in range( width ) ]
    s.sel_alu_rob       = [ OutPort( RobTagT ) for _ in range( width ) ]
    s.sel_alu_pc        = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.sel_alu_inst_len  = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.sel_alu_imm       = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.sel_alu_op        = [ OutPort( Bits5   ) for _ in range( width ) ]
    s.sel_alu_a_pc      = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.sel_alu_b_imm     = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.sel_alu_is_br     = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.sel_alu_br_f3     = [ OutPort( Bits3   ) for _ in range( width ) ]
    s.sel_alu_is_jal    = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.sel_alu_is_jalr   = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.sel_alu_br_type   = [ OutPort( Bits2   ) for _ in range( width ) ]
    s.sel_alu_pred_tkn  = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.sel_alu_pred_tgt  = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.sel_alu_ghr       = [ OutPort( Bits6   ) for _ in range( width ) ]
    s.sel_alu_ras_sp    = [ OutPort( Bits3   ) for _ in range( width ) ]
    s.sel_alu_s1_val    = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.sel_alu_s2_val    = [ OutPort( Bits64  ) for _ in range( width ) ]

    # Layer-1 selected Memory port outputs
    s.sel_mem_v         = OutPort( Bits1   )
    s.sel_mem_iq        = OutPort( IqIdxT  )
    s.sel_mem_rob       = OutPort( RobTagT )
    s.sel_mem_imm       = OutPort( Bits64  )
    s.sel_mem_is_store  = OutPort( Bits1   )
    s.sel_mem_is_fp_mem = OutPort( Bits1   )
    s.sel_mem_size      = OutPort( Bits4   )
    s.sel_mem_uns       = OutPort( Bits1   )
    s.sel_mem_sq_idx    = OutPort( SqIdxT  )
    s.sel_mem_s1_val    = OutPort( Bits64  )
    s.sel_mem_s2_val    = OutPort( Bits64  )

    # Layer-1 selected FPU port outputs
    s.sel_fpu_v         = OutPort( Bits1   )
    s.sel_fpu_iq        = OutPort( IqIdxT  )
    s.sel_fpu_rob       = OutPort( RobTagT )
    s.sel_fpu_op        = OutPort( Bits5   )
    s.sel_fpu_dbl       = OutPort( Bits1   )
    s.sel_fpu_rm        = OutPort( Bits3   )
    s.sel_fpu_s1_val    = OutPort( Bits64  )
    s.sel_fpu_s2_val    = OutPort( Bits64  )
    s.sel_fpu_s3_val    = OutPort( Bits64  )

    # Layer-2 post-issue free-slot count for same-cycle dispatch
    s.free_cnt          = OutPort( IqCntT )

    #---------------------------------------------------------------------
    # Internal Storage
    #---------------------------------------------------------------------

    s.q_valid     = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_rob       = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_fu        = [ Wire( Bits2   ) for _ in range( iq_size ) ]
    s.q_pc        = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_inst_len  = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_imm       = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_alu_op    = [ Wire( Bits5   ) for _ in range( iq_size ) ]
    s.q_alu_a_pc  = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_alu_b_imm = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_is_br     = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_br_f3     = [ Wire( Bits3   ) for _ in range( iq_size ) ]
    s.q_is_jal    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_is_jalr   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_br_type   = [ Wire( Bits2   ) for _ in range( iq_size ) ]
    s.q_pred_tkn  = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_pred_tgt  = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_ghr       = [ Wire( Bits6   ) for _ in range( iq_size ) ]
    s.q_ras_sp    = [ Wire( Bits3   ) for _ in range( iq_size ) ]
    s.q_is_store  = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_is_fp_mem = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_mem_size  = [ Wire( Bits4   ) for _ in range( iq_size ) ]
    s.q_mem_uns   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_sq_idx    = [ Wire( SqIdxT  ) for _ in range( iq_size ) ]
    s.q_fpu_op    = [ Wire( Bits5   ) for _ in range( iq_size ) ]
    s.q_fpu_dbl   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_fpu_rm    = [ Wire( Bits3   ) for _ in range( iq_size ) ]
    s.q_s1_rdy    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s1_tag    = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s1_val    = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_s2_rdy    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s2_tag    = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s2_val    = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_s3_rdy    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s3_tag    = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s3_val    = [ Wire( Bits64  ) for _ in range( iq_size ) ]

    # Internal post-issue occupancy mask (Layer 2 -> sequential alloc)
    s.alloc_mask_w = Wire( IqMaskT )

    #---------------------------------------------------------------------
    # 1. Layer-1 Age-Ordered Selection (W ALU + 1 MEM + 1 FPU)
    #---------------------------------------------------------------------

    @update
    def up_select():
      # W parallel ALU selections
      claimed = IqMaskT( 0 )
      for p in range( width ):
        best_v   = b1( 0 )
        best_idx = IqIdxT( 0 )
        best_age = RobTagT( rob_size - 1 )
        for i in range( iq_size ):
          c_bit = trunc( claimed >> IqMaskT( i ), 1 )
          rdy_i = (
            s.q_valid[ i ] & ( s.q_fu[ i ] == b2( FU_ALU ) ) &
            s.q_s1_rdy[ i ] & s.q_s2_rdy[ i ] & ( ~c_bit )
          )
          if rdy_i == b1( 1 ):
            age_i = s.q_rob[ i ] - s.rob_head
            if ( best_v == b1( 0 ) ) | ( age_i < best_age ):
              best_v   = b1( 1 )
              best_idx = IqIdxT( i )
              best_age = age_i

        s.sel_alu_v[ p ]        @= best_v
        s.sel_alu_iq[ p ]       @= best_idx
        s.sel_alu_rob[ p ]      @= s.q_rob[ best_idx ]
        s.sel_alu_pc[ p ]       @= s.q_pc[ best_idx ]
        s.sel_alu_inst_len[ p ] @= s.q_inst_len[ best_idx ]
        s.sel_alu_imm[ p ]      @= s.q_imm[ best_idx ]
        s.sel_alu_op[ p ]       @= s.q_alu_op[ best_idx ]
        s.sel_alu_a_pc[ p ]     @= s.q_alu_a_pc[ best_idx ]
        s.sel_alu_b_imm[ p ]    @= s.q_alu_b_imm[ best_idx ]
        s.sel_alu_is_br[ p ]    @= s.q_is_br[ best_idx ]
        s.sel_alu_br_f3[ p ]    @= s.q_br_f3[ best_idx ]
        s.sel_alu_is_jal[ p ]   @= s.q_is_jal[ best_idx ]
        s.sel_alu_is_jalr[ p ]  @= s.q_is_jalr[ best_idx ]
        s.sel_alu_br_type[ p ]  @= s.q_br_type[ best_idx ]
        s.sel_alu_pred_tkn[ p ] @= s.q_pred_tkn[ best_idx ]
        s.sel_alu_pred_tgt[ p ] @= s.q_pred_tgt[ best_idx ]
        s.sel_alu_ghr[ p ]      @= s.q_ghr[ best_idx ]
        s.sel_alu_ras_sp[ p ]   @= s.q_ras_sp[ best_idx ]
        s.sel_alu_s1_val[ p ]   @= s.q_s1_val[ best_idx ]
        s.sel_alu_s2_val[ p ]   @= s.q_s2_val[ best_idx ]

        if best_v == b1( 1 ):
          claimed = claimed | ( IqMaskT( 1 ) << zext( best_idx, iq_size ) )

      # Oldest ready Memory entry (loads yield behind unresolved stores)
      mem_v   = b1( 0 )
      mem_idx = IqIdxT( 0 )
      mem_age = RobTagT( rob_size - 1 )
      for i in range( iq_size ):
        rdy_m = (
          s.q_valid[ i ] & ( s.q_fu[ i ] == b2( FU_MEM ) ) &
          s.q_s1_rdy[ i ] & s.q_s2_rdy[ i ]
        )
        if rdy_m == b1( 1 ):
          age_i = s.q_rob[ i ] - s.rob_head
          blk_m = (
            ( ~s.q_is_store[ i ] ) & s.has_unr_st &
            ( age_i > s.oldest_unr_st_age )
          )
          if blk_m == b1( 0 ):
            if ( mem_v == b1( 0 ) ) | ( age_i < mem_age ):
              mem_v   = b1( 1 )
              mem_idx = IqIdxT( i )
              mem_age = age_i

      s.sel_mem_v         @= mem_v
      s.sel_mem_iq        @= mem_idx
      s.sel_mem_rob       @= s.q_rob[ mem_idx ]
      s.sel_mem_imm       @= s.q_imm[ mem_idx ]
      s.sel_mem_is_store  @= s.q_is_store[ mem_idx ]
      s.sel_mem_is_fp_mem @= s.q_is_fp_mem[ mem_idx ]
      s.sel_mem_size      @= s.q_mem_size[ mem_idx ]
      s.sel_mem_uns       @= s.q_mem_uns[ mem_idx ]
      s.sel_mem_sq_idx    @= s.q_sq_idx[ mem_idx ]
      s.sel_mem_s1_val    @= s.q_s1_val[ mem_idx ]
      s.sel_mem_s2_val    @= s.q_s2_val[ mem_idx ]

      # Oldest ready FPU entry (gated by ~fpu_busy)
      fpu_v   = b1( 0 )
      fpu_idx = IqIdxT( 0 )
      fpu_age = RobTagT( rob_size - 1 )
      if s.fpu_busy == b1( 0 ):
        for i in range( iq_size ):
          rdy_f = (
            s.q_valid[ i ] & ( s.q_fu[ i ] == b2( FU_FPU ) ) &
            s.q_s1_rdy[ i ] & s.q_s2_rdy[ i ] & s.q_s3_rdy[ i ]
          )
          if rdy_f == b1( 1 ):
            age_i = s.q_rob[ i ] - s.rob_head
            if ( fpu_v == b1( 0 ) ) | ( age_i < fpu_age ):
              fpu_v   = b1( 1 )
              fpu_idx = IqIdxT( i )
              fpu_age = age_i

      s.sel_fpu_v      @= fpu_v
      s.sel_fpu_iq     @= fpu_idx
      s.sel_fpu_rob    @= s.q_rob[ fpu_idx ]
      s.sel_fpu_op     @= s.q_fpu_op[ fpu_idx ]
      s.sel_fpu_dbl    @= s.q_fpu_dbl[ fpu_idx ]
      s.sel_fpu_rm     @= s.q_fpu_rm[ fpu_idx ]
      s.sel_fpu_s1_val @= s.q_s1_val[ fpu_idx ]
      s.sel_fpu_s2_val @= s.q_s2_val[ fpu_idx ]
      s.sel_fpu_s3_val @= s.q_s3_val[ fpu_idx ]

    #---------------------------------------------------------------------
    # 2. Layer-2 Post-Issue Free Slot Count & Occupancy Mask
    #---------------------------------------------------------------------

    @update
    def up_free_cnt():
      occ_m = IqMaskT( 0 )
      fcnt  = IqCntT( 0 )
      for i in range( iq_size ):
        freed_i = b1( 0 )
        for p in range( width ):
          if s.sel_alu_v[ p ] & ( s.sel_alu_iq[ p ] == IqIdxT( i ) ):
            freed_i = b1( 1 )
        if s.sel_fpu_v & ( s.sel_fpu_iq == IqIdxT( i ) ):
          freed_i = b1( 1 )
        if s.mem_dealloc_en & ( s.sel_mem_iq == IqIdxT( i ) ):
          freed_i = b1( 1 )
        if s.q_valid[ i ] & ( ~freed_i ):
          occ_m = occ_m | ( IqMaskT( 1 ) << IqMaskT( i ) )
        else:
          fcnt = fcnt + IqCntT( 1 )
      s.alloc_mask_w @= occ_m
      s.free_cnt     @= fcnt

    #---------------------------------------------------------------------
    # 3. Sequential Dealloc, Multi-CDB Wakeup, Partial Squash & Dispatch
    #---------------------------------------------------------------------

    @update_ff
    def up_iq_ff():
      if s.reset | s.flush:
        for i in range( iq_size ):
          s.q_valid[ i ] <<= b1( 0 )
          if s.reset:
            s.q_rob[ i ]       <<= RobTagT( 0 )
            s.q_fu[ i ]        <<= b2( 0 )
            s.q_pc[ i ]        <<= b64( 0 )
            s.q_inst_len[ i ]  <<= b64( 4 )
            s.q_imm[ i ]       <<= b64( 0 )
            s.q_alu_op[ i ]    <<= b5( 0 )
            s.q_alu_a_pc[ i ]  <<= b1( 0 )
            s.q_alu_b_imm[ i ] <<= b1( 0 )
            s.q_is_br[ i ]     <<= b1( 0 )
            s.q_br_f3[ i ]     <<= b3( 0 )
            s.q_is_jal[ i ]    <<= b1( 0 )
            s.q_is_jalr[ i ]   <<= b1( 0 )
            s.q_br_type[ i ]   <<= b2( 0 )
            s.q_pred_tkn[ i ]  <<= b1( 0 )
            s.q_pred_tgt[ i ]  <<= b64( 0 )
            s.q_ghr[ i ]       <<= b6( 0 )
            s.q_ras_sp[ i ]    <<= b3( 0 )
            s.q_is_store[ i ]  <<= b1( 0 )
            s.q_is_fp_mem[ i ] <<= b1( 0 )
            s.q_mem_size[ i ]  <<= b4( 8 )
            s.q_mem_uns[ i ]   <<= b1( 0 )
            s.q_sq_idx[ i ]    <<= SqIdxT( 0 )
            s.q_fpu_op[ i ]    <<= b5( 0 )
            s.q_fpu_dbl[ i ]   <<= b1( 0 )
            s.q_fpu_rm[ i ]    <<= b3( 0 )
            s.q_s1_rdy[ i ]    <<= b1( 0 )
            s.q_s1_tag[ i ]    <<= RobTagT( 0 )
            s.q_s1_val[ i ]    <<= b64( 0 )
            s.q_s2_rdy[ i ]    <<= b1( 0 )
            s.q_s2_tag[ i ]    <<= RobTagT( 0 )
            s.q_s2_val[ i ]    <<= b64( 0 )
            s.q_s3_rdy[ i ]    <<= b1( 0 )
            s.q_s3_tag[ i ]    <<= RobTagT( 0 )
            s.q_s3_val[ i ]    <<= b64( 0 )
      else:
        # 1. Deallocate issued & PTW-faulted slots
        for p in range( width ):
          if s.sel_alu_v[ p ] == b1( 1 ):
            s.q_valid[ s.sel_alu_iq[ p ] ] <<= b1( 0 )
        if s.sel_fpu_v == b1( 1 ):
          s.q_valid[ s.sel_fpu_iq ] <<= b1( 0 )
        if s.mem_dealloc_en == b1( 1 ):
          s.q_valid[ s.sel_mem_iq ] <<= b1( 0 )
        if s.ptw_flt_dealloc == b1( 1 ):
          s.q_valid[ s.ptw_flt_iq_idx ] <<= b1( 0 )

        # 2. Multi-CDB wakeup of waiting operands across all valid slots
        for i in range( iq_size ):
          if s.q_valid[ i ] == b1( 1 ):
            if s.q_s1_rdy[ i ] == b1( 0 ):
              t1 = s.q_s1_tag[ i ]
              for w in range( nwake ):
                if s.wake_v[ w ] & ( s.wake_rob[ w ] == t1 ):
                  s.q_s1_rdy[ i ] <<= b1( 1 )
                  s.q_s1_val[ i ] <<= s.wake_val[ w ]
            if s.q_s2_rdy[ i ] == b1( 0 ):
              t2 = s.q_s2_tag[ i ]
              for w in range( nwake ):
                if s.wake_v[ w ] & ( s.wake_rob[ w ] == t2 ):
                  s.q_s2_rdy[ i ] <<= b1( 1 )
                  s.q_s2_val[ i ] <<= s.wake_val[ w ]
            if s.q_s3_rdy[ i ] == b1( 0 ):
              t3 = s.q_s3_tag[ i ]
              for w in range( nwake ):
                if s.wake_v[ w ] & ( s.wake_rob[ w ] == t3 ):
                  s.q_s3_rdy[ i ] <<= b1( 1 )
                  s.q_s3_val[ i ] <<= s.wake_val[ w ]

        # 3. Eager partial branch squash vs. W-wide dispatch allocation
        if s.squash_en == b1( 1 ):
          br_age = s.squash_rob - s.rob_head
          for i in range( iq_size ):
            if s.q_valid[ i ] & ( ( s.q_rob[ i ] - s.rob_head ) > br_age ):
              s.q_valid[ i ] <<= b1( 0 )
        else:
          occ_cur = s.alloc_mask_w
          for k in range( width ):
            if b4( k ) < s.disp_cnt:
              fnd  = b1( 0 )
              slot = IqIdxT( 0 )
              for ii in range( iq_size ):
                if (
                  ( fnd == b1( 0 ) ) &
                  ( trunc( occ_cur >> IqMaskT( ii ), 1 ) == b1( 0 ) )
                ):
                  fnd  = b1( 1 )
                  slot = IqIdxT( ii )
              if fnd == b1( 1 ):
                occ_cur = occ_cur | ( IqMaskT( 1 ) << zext( slot, iq_size ) )
                s.q_valid[ slot ]     <<= b1( 1 )
                s.q_rob[ slot ]       <<= s.disp_rob[ k ]
                s.q_fu[ slot ]        <<= s.disp_fu[ k ]
                s.q_pc[ slot ]        <<= s.disp_pc[ k ]
                s.q_inst_len[ slot ]  <<= s.disp_inst_len[ k ]
                s.q_imm[ slot ]       <<= s.disp_imm[ k ]
                s.q_alu_op[ slot ]    <<= s.disp_alu_op[ k ]
                s.q_alu_a_pc[ slot ]  <<= s.disp_alu_a_pc[ k ]
                s.q_alu_b_imm[ slot ] <<= s.disp_alu_b_imm[ k ]
                s.q_is_br[ slot ]     <<= s.disp_is_br[ k ]
                s.q_br_f3[ slot ]     <<= s.disp_br_f3[ k ]
                s.q_is_jal[ slot ]    <<= s.disp_is_jal[ k ]
                s.q_is_jalr[ slot ]   <<= s.disp_is_jalr[ k ]
                s.q_br_type[ slot ]   <<= s.disp_br_type[ k ]
                s.q_pred_tkn[ slot ]  <<= s.disp_pred_tkn[ k ]
                s.q_pred_tgt[ slot ]  <<= s.disp_pred_tgt[ k ]
                s.q_ghr[ slot ]       <<= s.disp_ghr[ k ]
                s.q_ras_sp[ slot ]    <<= s.disp_ras_sp[ k ]
                s.q_is_store[ slot ]  <<= s.disp_is_store[ k ]
                s.q_is_fp_mem[ slot ] <<= s.disp_is_fp_mem[ k ]
                s.q_mem_size[ slot ]  <<= s.disp_mem_size[ k ]
                s.q_mem_uns[ slot ]   <<= s.disp_mem_uns[ k ]
                s.q_sq_idx[ slot ]    <<= s.disp_sq_idx[ k ]
                s.q_fpu_op[ slot ]    <<= s.disp_fpu_op[ k ]
                s.q_fpu_dbl[ slot ]   <<= s.disp_fpu_dbl[ k ]
                s.q_fpu_rm[ slot ]    <<= s.disp_fpu_rm[ k ]
                s.q_s1_rdy[ slot ]    <<= s.disp_s1_rdy[ k ]
                s.q_s1_tag[ slot ]    <<= s.disp_s1_tag[ k ]
                s.q_s1_val[ slot ]    <<= s.disp_s1_val[ k ]
                s.q_s2_rdy[ slot ]    <<= s.disp_s2_rdy[ k ]
                s.q_s2_tag[ slot ]    <<= s.disp_s2_tag[ k ]
                s.q_s2_val[ slot ]    <<= s.disp_s2_val[ k ]
                s.q_s3_rdy[ slot ]    <<= s.disp_s3_rdy[ k ]
                s.q_s3_tag[ slot ]    <<= s.disp_s3_tag[ k ]
                s.q_s3_val[ slot ]    <<= s.disp_s3_val[ k ]

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    occ = sum( int( v ) for v in s.q_valid )
    if int( s.flush ):
      return "~IQ "
    return f"IQ{occ:02d}"

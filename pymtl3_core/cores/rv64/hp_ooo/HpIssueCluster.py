"""
==========================================================================
HpIssueCluster.py
==========================================================================
Distributed **112-Entry Out-of-Order Scheduler** (12-wide peak scalar
issue) for `HpOooProc`, matching the banked distributed scheduler topology
of Apple M6 and ARM Cortex-X925 / Neoverse V4 supercores:

  1. `4 × HpIntIqBank( 16 entries, 2-issue )` = **64 Integer/Branch IQ
     entries, 8 parallel ALU/Branch issue ports** (16×2 = 32-op age select
     per bank — ultra-fast, zero combinational bloat).
  2. `HpMemIq( 32 entries, 2-issue )` = **32 Load/Store-AGU IQ entries,
     2 parallel Memory issue ports** (gates loads behind older unresolved
     stores while allowing out-of-order store-AGUs and dual-issue loads).
  3. `HpFpIq( 16 entries, 2-issue )` = **16 Floating-Point IQ entries,
     2 parallel FPU issue ports** (feeds 2 independent IEEE-754 FPU pipes).

All 14 Common Data Buses (`8 ALU + 2 Fast Load + 1 Slow Load + 2 FPU +
1 Head Split Load`) broadcast simultaneously to every scheduler queue for
1-cycle back-to-back wakeup.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

from ....structures.IssueQueue import FU_ALU, FU_FPU, FU_MEM

#-------------------------------------------------------------------------
# HpIntIqBank (16-entry, 2-issue Integer/Branch Issue Bank)
#-------------------------------------------------------------------------

class HpIntIqBank( Component ):

  def construct(
    s,
    bank_id  : int = 0,
    width    : int = 10,
    iq_size  : int = 16,
    rob_size : int = 512,
    nwake    : int = 14,
  ):
    assert iq_size == 16
    rob_bits = rob_size.bit_length() - 1
    RobTagT  = mk_bits( rob_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.rob_head        = InPort( RobTagT )
    s.flush           = InPort( Bits1   )
    s.squash_en       = InPort( Bits1   )
    s.squash_rob      = InPort( RobTagT )

    s.wake_v          = [ InPort( Bits1   ) for _ in range( nwake ) ]
    s.wake_rob        = [ InPort( RobTagT ) for _ in range( nwake ) ]
    s.wake_val        = [ InPort( Bits64  ) for _ in range( nwake ) ]

    s.disp_en         = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_fu         = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_bank       = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_rob        = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_pc         = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_inst_len   = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_imm        = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_alu_op     = [ InPort( Bits5   ) for _ in range( width ) ]
    s.disp_alu_a_pc   = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_alu_b_imm  = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_br      = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_br_f3      = [ InPort( Bits3   ) for _ in range( width ) ]
    s.disp_is_jal     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_jalr    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_br_type    = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_pred_tkn   = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_pred_tgt   = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_ghr        = [ InPort( Bits24  ) for _ in range( width ) ]
    s.disp_ras_sp     = [ InPort( Bits4   ) for _ in range( width ) ]
    s.disp_chk_cid    = [ InPort( Bits4   ) for _ in range( width ) ]
    s.disp_s1_rdy     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s1_tag     = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s1_val     = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_s2_rdy     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s2_tag     = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s2_val     = [ InPort( Bits64  ) for _ in range( width ) ]

    # 2 parallel issue ports
    s.sel_v           = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_rob         = [ OutPort( RobTagT ) for _ in range( 2 ) ]
    s.sel_pc          = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_inst_len    = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_imm         = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_alu_op      = [ OutPort( Bits5   ) for _ in range( 2 ) ]
    s.sel_a_pc        = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_b_imm       = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_is_br       = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_br_f3       = [ OutPort( Bits3   ) for _ in range( 2 ) ]
    s.sel_is_jal      = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_is_jalr     = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_br_type     = [ OutPort( Bits2   ) for _ in range( 2 ) ]
    s.sel_pred_tkn    = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_pred_tgt    = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_ghr         = [ OutPort( Bits24  ) for _ in range( 2 ) ]
    s.sel_ras_sp      = [ OutPort( Bits4   ) for _ in range( 2 ) ]
    s.sel_chk_cid     = [ OutPort( Bits4   ) for _ in range( 2 ) ]
    s.sel_s1_val      = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_s2_val      = [ OutPort( Bits64  ) for _ in range( 2 ) ]

    s.free_cnt        = OutPort( Bits5 )

    #---------------------------------------------------------------------
    # Storage (16 Entries)
    #---------------------------------------------------------------------

    s.q_valid    = Wire( Bits16 )
    s.q_rob      = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_pc       = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_inst_len = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_imm      = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_alu_op   = [ Wire( Bits5   ) for _ in range( iq_size ) ]
    s.q_a_pc     = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_b_imm    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_is_br    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_br_f3    = [ Wire( Bits3   ) for _ in range( iq_size ) ]
    s.q_is_jal   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_is_jalr  = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_br_type  = [ Wire( Bits2   ) for _ in range( iq_size ) ]
    s.q_pred_tkn = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_pred_tgt = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_ghr      = [ Wire( Bits24  ) for _ in range( iq_size ) ]
    s.q_ras_sp   = [ Wire( Bits4   ) for _ in range( iq_size ) ]
    s.q_chk_cid  = [ Wire( Bits4   ) for _ in range( iq_size ) ]
    s.q_s1_rdy   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s1_tag   = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s1_val   = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_s2_rdy   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s2_tag   = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s2_val   = [ Wire( Bits64  ) for _ in range( iq_size ) ]

    s.sel_mask_w = Wire( Bits16 )
    s.occ_mask_w = Wire( Bits16 )
    s.w_s1_hit   = [ Wire( Bits1  ) for _ in range( iq_size ) ]
    s.w_s1_val   = [ Wire( Bits64 ) for _ in range( iq_size ) ]
    s.w_s2_hit   = [ Wire( Bits1  ) for _ in range( iq_size ) ]
    s.w_s2_val   = [ Wire( Bits64 ) for _ in range( iq_size ) ]

    #---------------------------------------------------------------------
    # 1. Layer-1 Age-Ordered 2-Issue Selection (16×2 = 32 iterations)
    #---------------------------------------------------------------------

    @update
    def up_select():
      picked = b16( 0 )
      for p in range( 2 ):
        found = b1( 0 )
        best  = b4( 0 )
        b_age = RobTagT( rob_size - 1 )
        for i in range( iq_size ):
          vi  = trunc( s.q_valid >> zext( b4( i ), 16 ), 1 )
          pi  = trunc( picked    >> zext( b4( i ), 16 ), 1 )
          if ( vi == b1( 1 ) ) & ( pi == b1( 0 ) ) & s.q_s1_rdy[ i ] & s.q_s2_rdy[ i ]:
            age_i = s.q_rob[ i ] - s.rob_head
            if ( found == b1( 0 ) ) | ( age_i < b_age ):
              found = b1( 1 )
              best  = b4( i )
              b_age = age_i
        if found == b1( 1 ):
          picked = picked | ( b16( 1 ) << zext( best, 16 ) )
        s.sel_v[ p ]        @= found
        s.sel_rob[ p ]      @= s.q_rob[ best ]
        s.sel_pc[ p ]       @= s.q_pc[ best ]
        s.sel_inst_len[ p ] @= s.q_inst_len[ best ]
        s.sel_imm[ p ]      @= s.q_imm[ best ]
        s.sel_alu_op[ p ]   @= s.q_alu_op[ best ]
        s.sel_a_pc[ p ]     @= s.q_a_pc[ best ]
        s.sel_b_imm[ p ]    @= s.q_b_imm[ best ]
        s.sel_is_br[ p ]    @= s.q_is_br[ best ]
        s.sel_br_f3[ p ]    @= s.q_br_f3[ best ]
        s.sel_is_jal[ p ]   @= s.q_is_jal[ best ]
        s.sel_is_jalr[ p ]  @= s.q_is_jalr[ best ]
        s.sel_br_type[ p ]  @= s.q_br_type[ best ]
        s.sel_pred_tkn[ p ] @= s.q_pred_tkn[ best ]
        s.sel_pred_tgt[ p ] @= s.q_pred_tgt[ best ]
        s.sel_ghr[ p ]      @= s.q_ghr[ best ]
        s.sel_ras_sp[ p ]   @= s.q_ras_sp[ best ]
        s.sel_chk_cid[ p ]  @= s.q_chk_cid[ best ]
        s.sel_s1_val[ p ]   @= s.q_s1_val[ best ]
        s.sel_s2_val[ p ]   @= s.q_s2_val[ best ]

      s.sel_mask_w @= picked

    #---------------------------------------------------------------------
    # 2. Layer-2 Post-Issue Free Count & Occupancy Mask
    #---------------------------------------------------------------------

    @update
    def up_free():
      occ = s.q_valid & ( ~s.sel_mask_w )
      fc  = b5( 0 )
      for i in range( iq_size ):
        if trunc( occ >> zext( b4( i ), 16 ), 1 ) == b1( 0 ):
          fc = fc + b5( 1 )
      s.occ_mask_w @= occ
      s.free_cnt   @= fc

    @update
    def up_wake():
      for i in range( iq_size ):
        h1 = b1( 0 )
        v1 = b64( 0 )
        h2 = b1( 0 )
        v2 = b64( 0 )
        for w in range( nwake ):
          if s.wake_v[ w ] == b1( 1 ):
            if ( s.q_s1_rdy[ i ] == b1( 0 ) ) & ( s.q_s1_tag[ i ] == s.wake_rob[ w ] ):
              h1 = b1( 1 )
              v1 = s.wake_val[ w ]
            if ( s.q_s2_rdy[ i ] == b1( 0 ) ) & ( s.q_s2_tag[ i ] == s.wake_rob[ w ] ):
              h2 = b1( 1 )
              v2 = s.wake_val[ w ]
        s.w_s1_hit[ i ] @= h1
        s.w_s1_val[ i ] @= v1
        s.w_s2_hit[ i ] @= h2
        s.w_s2_val[ i ] @= v2

    #---------------------------------------------------------------------
    # 3. Sequential Wakeup, Dealloc, Branch Squash & Dispatch Alloc
    #---------------------------------------------------------------------

    @update_ff
    def up_iq_ff():
      if s.reset | s.flush:
        s.q_valid <<= b16( 0 )
      else:
        br_age   = s.squash_rob - s.rob_head
        new_val  = s.occ_mask_w

        # Multi-CDB wakeup + branch squash (body <= 10 stmts for Verilator 5.020 unroll)
        for i in range( iq_size ):
          if trunc( new_val >> zext( b4( i ), 16 ), 1 ) == b1( 1 ):
            if s.squash_en & ( ( s.q_rob[ i ] - s.rob_head ) > br_age ):
              new_val = new_val & ( ~( b16( 1 ) << zext( b4( i ), 16 ) ) )
            else:
              if s.w_s1_hit[ i ] == b1( 1 ):
                s.q_s1_rdy[ i ] <<= b1( 1 )
                s.q_s1_val[ i ] <<= s.w_s1_val[ i ]
              if s.w_s2_hit[ i ] == b1( 1 ):
                s.q_s2_rdy[ i ] <<= b1( 1 )
                s.q_s2_val[ i ] <<= s.w_s2_val[ i ]

        # Dispatch allocation (only lanes targeting FU_ALU & bank_id)
        if s.squash_en == b1( 0 ):
          occ = new_val
          for k in range( width ):
            if (
              s.disp_en[ k ] &
              ( s.disp_fu[ k ] == b2( FU_ALU ) ) &
              ( s.disp_bank[ k ] == b2( bank_id ) )
            ):
              found = b1( 0 )
              slot  = b4( 0 )
              for i in range( iq_size ):
                if ( found == b1( 0 ) ) & ( trunc( occ >> zext( b4( i ), 16 ), 1 ) == b1( 0 ) ):
                  found = b1( 1 )
                  slot  = b4( i )
              if found == b1( 1 ):
                occ = occ | ( b16( 1 ) << zext( slot, 16 ) )
                s.q_rob[ slot ]      <<= s.disp_rob[ k ]
                s.q_pc[ slot ]       <<= s.disp_pc[ k ]
                s.q_inst_len[ slot ] <<= s.disp_inst_len[ k ]
                s.q_imm[ slot ]      <<= s.disp_imm[ k ]
                s.q_alu_op[ slot ]   <<= s.disp_alu_op[ k ]
                s.q_a_pc[ slot ]     <<= s.disp_alu_a_pc[ k ]
                s.q_b_imm[ slot ]    <<= s.disp_alu_b_imm[ k ]
                s.q_is_br[ slot ]    <<= s.disp_is_br[ k ]
                s.q_br_f3[ slot ]    <<= s.disp_br_f3[ k ]
                s.q_is_jal[ slot ]   <<= s.disp_is_jal[ k ]
                s.q_is_jalr[ slot ]  <<= s.disp_is_jalr[ k ]
                s.q_br_type[ slot ]  <<= s.disp_br_type[ k ]
                s.q_pred_tkn[ slot ] <<= s.disp_pred_tkn[ k ]
                s.q_pred_tgt[ slot ] <<= s.disp_pred_tgt[ k ]
                s.q_ghr[ slot ]      <<= s.disp_ghr[ k ]
                s.q_ras_sp[ slot ]   <<= s.disp_ras_sp[ k ]
                s.q_chk_cid[ slot ]  <<= s.disp_chk_cid[ k ]
                s.q_s1_rdy[ slot ]   <<= s.disp_s1_rdy[ k ]
                s.q_s1_tag[ slot ]   <<= s.disp_s1_tag[ k ]
                s.q_s1_val[ slot ]   <<= s.disp_s1_val[ k ]
                s.q_s2_rdy[ slot ]   <<= s.disp_s2_rdy[ k ]
                s.q_s2_tag[ slot ]   <<= s.disp_s2_tag[ k ]
                s.q_s2_val[ slot ]   <<= s.disp_s2_val[ k ]
          new_val = occ

        s.q_valid <<= new_val

#-------------------------------------------------------------------------
# HpMemIq (32-entry, 2-issue Load/Store-AGU Issue Queue)
#-------------------------------------------------------------------------

class HpMemIq( Component ):

  def construct(
    s,
    width    : int = 10,
    iq_size  : int = 32,
    rob_size : int = 512,
    sq_size  : int = 32,
    nwake    : int = 14,
  ):
    assert iq_size == 32
    rob_bits = rob_size.bit_length() - 1
    sq_bits  = sq_size.bit_length() - 1
    RobTagT  = mk_bits( rob_bits )
    SqIdxT   = mk_bits( sq_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.rob_head          = InPort( RobTagT )
    s.has_unr_st        = InPort( Bits1   )
    s.oldest_unr_st_age = InPort( RobTagT )

    s.flush             = InPort( Bits1   )
    s.squash_en         = InPort( Bits1   )
    s.squash_rob        = InPort( RobTagT )
    s.mem_dealloc_en    = [ InPort( Bits1 ) for _ in range( 2 ) ]
    s.ptw_flt_dealloc   = InPort( Bits1   )
    s.ptw_flt_iq_idx    = InPort( Bits5   )

    s.wake_v            = [ InPort( Bits1   ) for _ in range( nwake ) ]
    s.wake_rob          = [ InPort( RobTagT ) for _ in range( nwake ) ]
    s.wake_val          = [ InPort( Bits64  ) for _ in range( nwake ) ]

    s.disp_en           = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_fu           = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_rob          = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_imm          = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_is_store     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_fp_mem    = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_mem_size     = [ InPort( Bits4   ) for _ in range( width ) ]
    s.disp_mem_uns      = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_sq_idx       = [ InPort( SqIdxT  ) for _ in range( width ) ]
    s.disp_s1_rdy       = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s1_tag       = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s1_val       = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_s2_rdy       = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s2_tag       = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s2_val       = [ InPort( Bits64  ) for _ in range( width ) ]

    # 2 parallel Memory issue ports
    s.sel_v             = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_iq            = [ OutPort( Bits5   ) for _ in range( 2 ) ]
    s.sel_rob           = [ OutPort( RobTagT ) for _ in range( 2 ) ]
    s.sel_imm           = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_is_store      = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_is_fp         = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_size          = [ OutPort( Bits4   ) for _ in range( 2 ) ]
    s.sel_uns           = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_sq_idx        = [ OutPort( SqIdxT  ) for _ in range( 2 ) ]
    s.sel_s1_val        = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_s2_val        = [ OutPort( Bits64  ) for _ in range( 2 ) ]

    s.free_cnt          = OutPort( Bits6 )

    #---------------------------------------------------------------------
    # Storage (32 Entries)
    #---------------------------------------------------------------------

    s.q_valid    = Wire( Bits32 )
    s.q_rob      = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_imm      = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_is_store = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_is_fp    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_size     = [ Wire( Bits4   ) for _ in range( iq_size ) ]
    s.q_uns      = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_sq_idx   = [ Wire( SqIdxT  ) for _ in range( iq_size ) ]
    s.q_s1_rdy   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s1_tag   = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s1_val   = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_s2_rdy   = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s2_tag   = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s2_val   = [ Wire( Bits64  ) for _ in range( iq_size ) ]

    s.sel_idx_w  = [ Wire( Bits5 ) for _ in range( 2 ) ]
    s.occ_mask_w = Wire( Bits32 )
    s.w_s1_hit   = [ Wire( Bits1  ) for _ in range( iq_size ) ]
    s.w_s1_val   = [ Wire( Bits64 ) for _ in range( iq_size ) ]
    s.w_s2_hit   = [ Wire( Bits1  ) for _ in range( iq_size ) ]
    s.w_s2_val   = [ Wire( Bits64 ) for _ in range( iq_size ) ]

    #---------------------------------------------------------------------
    # 1. Layer-1 Age-Ordered 2-Issue Memory Selection (32×2 = 64 iters)
    #---------------------------------------------------------------------

    @update
    def up_select():
      picked = b32( 0 )
      for p in range( 2 ):
        found = b1( 0 )
        best  = b5( 0 )
        b_age = RobTagT( rob_size - 1 )
        for i in range( iq_size ):
          vi = trunc( s.q_valid >> zext( b5( i ), 32 ), 1 )
          pi = trunc( picked    >> zext( b5( i ), 32 ), 1 )
          if ( vi == b1( 1 ) ) & ( pi == b1( 0 ) ) & s.q_s1_rdy[ i ] & s.q_s2_rdy[ i ]:
            age_i = s.q_rob[ i ] - s.rob_head
            can_m = (
              s.q_is_store[ i ] |
              ( ~s.has_unr_st ) |
              ( age_i < s.oldest_unr_st_age )
            )
            if ( can_m == b1( 1 ) ) & ( ( found == b1( 0 ) ) | ( age_i < b_age ) ):
              found = b1( 1 )
              best  = b5( i )
              b_age = age_i
        if found == b1( 1 ):
          picked = picked | ( b32( 1 ) << zext( best, 32 ) )
        s.sel_idx_w[ p ]    @= best
        s.sel_v[ p ]        @= found
        s.sel_iq[ p ]       @= best
        s.sel_rob[ p ]      @= s.q_rob[ best ]
        s.sel_imm[ p ]      @= s.q_imm[ best ]
        s.sel_is_store[ p ] @= s.q_is_store[ best ]
        s.sel_is_fp[ p ]    @= s.q_is_fp[ best ]
        s.sel_size[ p ]     @= s.q_size[ best ]
        s.sel_uns[ p ]      @= s.q_uns[ best ]
        s.sel_sq_idx[ p ]   @= s.q_sq_idx[ best ]
        s.sel_s1_val[ p ]   @= s.q_s1_val[ best ]
        s.sel_s2_val[ p ]   @= s.q_s2_val[ best ]

    #---------------------------------------------------------------------
    # 2. Layer-2 Post-Dealloc Occupancy & Free Count (Acyclic!)
    #---------------------------------------------------------------------

    @update
    def up_free():
      occ = s.q_valid
      for p in range( 2 ):
        if s.mem_dealloc_en[ p ] == b1( 1 ):
          occ = occ & ( ~( b32( 1 ) << zext( s.sel_idx_w[ p ], 32 ) ) )
      if s.ptw_flt_dealloc == b1( 1 ):
        occ = occ & ( ~( b32( 1 ) << zext( s.ptw_flt_iq_idx, 32 ) ) )

      fc = b6( 0 )
      for i in range( iq_size ):
        if trunc( occ >> zext( b5( i ), 32 ), 1 ) == b1( 0 ):
          fc = fc + b6( 1 )
      s.occ_mask_w @= occ
      s.free_cnt   @= fc

    @update
    def up_wake():
      for i in range( iq_size ):
        h1 = b1( 0 )
        v1 = b64( 0 )
        h2 = b1( 0 )
        v2 = b64( 0 )
        for w in range( nwake ):
          if s.wake_v[ w ] == b1( 1 ):
            if ( s.q_s1_rdy[ i ] == b1( 0 ) ) & ( s.q_s1_tag[ i ] == s.wake_rob[ w ] ):
              h1 = b1( 1 )
              v1 = s.wake_val[ w ]
            if ( s.q_s2_rdy[ i ] == b1( 0 ) ) & ( s.q_s2_tag[ i ] == s.wake_rob[ w ] ):
              h2 = b1( 1 )
              v2 = s.wake_val[ w ]
        s.w_s1_hit[ i ] @= h1
        s.w_s1_val[ i ] @= v1
        s.w_s2_hit[ i ] @= h2
        s.w_s2_val[ i ] @= v2

    #---------------------------------------------------------------------
    # 3. Sequential Wakeup, Dealloc, Branch Squash & Dispatch Alloc
    #---------------------------------------------------------------------

    @update_ff
    def up_iq_ff():
      if s.reset | s.flush:
        s.q_valid <<= b32( 0 )
      else:
        br_age  = s.squash_rob - s.rob_head
        new_val = s.occ_mask_w

        for i in range( iq_size ):
          if trunc( new_val >> zext( b5( i ), 32 ), 1 ) == b1( 1 ):
            if s.squash_en & ( ( s.q_rob[ i ] - s.rob_head ) > br_age ):
              new_val = new_val & ( ~( b32( 1 ) << zext( b5( i ), 32 ) ) )
            else:
              if s.w_s1_hit[ i ] == b1( 1 ):
                s.q_s1_rdy[ i ] <<= b1( 1 )
                s.q_s1_val[ i ] <<= s.w_s1_val[ i ]
              if s.w_s2_hit[ i ] == b1( 1 ):
                s.q_s2_rdy[ i ] <<= b1( 1 )
                s.q_s2_val[ i ] <<= s.w_s2_val[ i ]

        if s.squash_en == b1( 0 ):
          occ = new_val
          for k in range( width ):
            if s.disp_en[ k ] & ( s.disp_fu[ k ] == b2( FU_MEM ) ):
              found = b1( 0 )
              slot  = b5( 0 )
              for i in range( iq_size ):
                if ( found == b1( 0 ) ) & ( trunc( occ >> zext( b5( i ), 32 ), 1 ) == b1( 0 ) ):
                  found = b1( 1 )
                  slot  = b5( i )
              if found == b1( 1 ):
                occ = occ | ( b32( 1 ) << zext( slot, 32 ) )
                s.q_rob[ slot ]      <<= s.disp_rob[ k ]
                s.q_imm[ slot ]      <<= s.disp_imm[ k ]
                s.q_is_store[ slot ] <<= s.disp_is_store[ k ]
                s.q_is_fp[ slot ]    <<= s.disp_is_fp_mem[ k ]
                s.q_size[ slot ]     <<= s.disp_mem_size[ k ]
                s.q_uns[ slot ]      <<= s.disp_mem_uns[ k ]
                s.q_sq_idx[ slot ]   <<= s.disp_sq_idx[ k ]
                s.q_s1_rdy[ slot ]   <<= s.disp_s1_rdy[ k ]
                s.q_s1_tag[ slot ]   <<= s.disp_s1_tag[ k ]
                s.q_s1_val[ slot ]   <<= s.disp_s1_val[ k ]
                s.q_s2_rdy[ slot ]   <<= s.disp_s2_rdy[ k ]
                s.q_s2_tag[ slot ]   <<= s.disp_s2_tag[ k ]
                s.q_s2_val[ slot ]   <<= s.disp_s2_val[ k ]
          new_val = occ

        s.q_valid <<= new_val

#-------------------------------------------------------------------------
# HpFpIq (16-entry, 2-issue Floating-Point Issue Queue)
#-------------------------------------------------------------------------

class HpFpIq( Component ):

  def construct(
    s,
    width    : int = 10,
    iq_size  : int = 16,
    rob_size : int = 512,
    nwake    : int = 14,
  ):
    assert iq_size == 16
    rob_bits = rob_size.bit_length() - 1
    RobTagT  = mk_bits( rob_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.rob_head    = InPort( RobTagT )
    s.fpu_busy    = [ InPort( Bits1 ) for _ in range( 2 ) ]
    s.flush       = InPort( Bits1   )
    s.squash_en   = InPort( Bits1   )
    s.squash_rob  = InPort( RobTagT )

    s.wake_v      = [ InPort( Bits1   ) for _ in range( nwake ) ]
    s.wake_rob    = [ InPort( RobTagT ) for _ in range( nwake ) ]
    s.wake_val    = [ InPort( Bits64  ) for _ in range( nwake ) ]

    s.disp_en     = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_fu     = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_rob    = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_fpu_op = [ InPort( Bits5   ) for _ in range( width ) ]
    s.disp_fpu_dbl= [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_fpu_rm = [ InPort( Bits3   ) for _ in range( width ) ]
    s.disp_s1_rdy = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s1_tag = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s1_val = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_s2_rdy = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s2_tag = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s2_val = [ InPort( Bits64  ) for _ in range( width ) ]
    s.disp_s3_rdy = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_s3_tag = [ InPort( RobTagT ) for _ in range( width ) ]
    s.disp_s3_val = [ InPort( Bits64  ) for _ in range( width ) ]

    # 2 parallel FPU issue ports
    s.sel_v       = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_rob     = [ OutPort( RobTagT ) for _ in range( 2 ) ]
    s.sel_op      = [ OutPort( Bits5   ) for _ in range( 2 ) ]
    s.sel_dbl     = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_rm      = [ OutPort( Bits3   ) for _ in range( 2 ) ]
    s.sel_s1_val  = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_s2_val  = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_s3_val  = [ OutPort( Bits64  ) for _ in range( 2 ) ]

    s.free_cnt    = OutPort( Bits5 )

    #---------------------------------------------------------------------
    # Storage (16 Entries)
    #---------------------------------------------------------------------

    s.q_valid  = Wire( Bits16 )
    s.q_rob    = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_op     = [ Wire( Bits5   ) for _ in range( iq_size ) ]
    s.q_dbl    = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_rm     = [ Wire( Bits3   ) for _ in range( iq_size ) ]
    s.q_s1_rdy = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s1_tag = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s1_val = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_s2_rdy = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s2_tag = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s2_val = [ Wire( Bits64  ) for _ in range( iq_size ) ]
    s.q_s3_rdy = [ Wire( Bits1   ) for _ in range( iq_size ) ]
    s.q_s3_tag = [ Wire( RobTagT ) for _ in range( iq_size ) ]
    s.q_s3_val = [ Wire( Bits64  ) for _ in range( iq_size ) ]

    s.sel_mask_w = Wire( Bits16 )
    s.occ_mask_w = Wire( Bits16 )
    s.w_s1_hit   = [ Wire( Bits1  ) for _ in range( iq_size ) ]
    s.w_s1_val   = [ Wire( Bits64 ) for _ in range( iq_size ) ]
    s.w_s2_hit   = [ Wire( Bits1  ) for _ in range( iq_size ) ]
    s.w_s2_val   = [ Wire( Bits64 ) for _ in range( iq_size ) ]
    s.w_s3_hit   = [ Wire( Bits1  ) for _ in range( iq_size ) ]
    s.w_s3_val   = [ Wire( Bits64 ) for _ in range( iq_size ) ]

    @update
    def up_select():
      picked = b16( 0 )
      for p in range( 2 ):
        found = b1( 0 )
        best  = b4( 0 )
        b_age = RobTagT( rob_size - 1 )
        if s.fpu_busy[ p ] == b1( 0 ):
          for i in range( iq_size ):
            vi = trunc( s.q_valid >> zext( b4( i ), 16 ), 1 )
            pi = trunc( picked    >> zext( b4( i ), 16 ), 1 )
            if (
              ( vi == b1( 1 ) ) & ( pi == b1( 0 ) ) &
              s.q_s1_rdy[ i ] & s.q_s2_rdy[ i ] & s.q_s3_rdy[ i ]
            ):
              age_i = s.q_rob[ i ] - s.rob_head
              if ( found == b1( 0 ) ) | ( age_i < b_age ):
                found = b1( 1 )
                best  = b4( i )
                b_age = age_i
        if found == b1( 1 ):
          picked = picked | ( b16( 1 ) << zext( best, 16 ) )
        s.sel_v[ p ]      @= found
        s.sel_rob[ p ]    @= s.q_rob[ best ]
        s.sel_op[ p ]     @= s.q_op[ best ]
        s.sel_dbl[ p ]    @= s.q_dbl[ best ]
        s.sel_rm[ p ]     @= s.q_rm[ best ]
        s.sel_s1_val[ p ] @= s.q_s1_val[ best ]
        s.sel_s2_val[ p ] @= s.q_s2_val[ best ]
        s.sel_s3_val[ p ] @= s.q_s3_val[ best ]

      s.sel_mask_w @= picked

    @update
    def up_free():
      occ = s.q_valid & ( ~s.sel_mask_w )
      fc  = b5( 0 )
      for i in range( iq_size ):
        if trunc( occ >> zext( b4( i ), 16 ), 1 ) == b1( 0 ):
          fc = fc + b5( 1 )
      s.occ_mask_w @= occ
      s.free_cnt   @= fc

    @update
    def up_wake():
      for i in range( iq_size ):
        h1 = b1( 0 )
        v1 = b64( 0 )
        h2 = b1( 0 )
        v2 = b64( 0 )
        h3 = b1( 0 )
        v3 = b64( 0 )
        for w in range( nwake ):
          if s.wake_v[ w ] == b1( 1 ):
            if ( s.q_s1_rdy[ i ] == b1( 0 ) ) & ( s.q_s1_tag[ i ] == s.wake_rob[ w ] ):
              h1 = b1( 1 )
              v1 = s.wake_val[ w ]
            if ( s.q_s2_rdy[ i ] == b1( 0 ) ) & ( s.q_s2_tag[ i ] == s.wake_rob[ w ] ):
              h2 = b1( 1 )
              v2 = s.wake_val[ w ]
            if ( s.q_s3_rdy[ i ] == b1( 0 ) ) & ( s.q_s3_tag[ i ] == s.wake_rob[ w ] ):
              h3 = b1( 1 )
              v3 = s.wake_val[ w ]
        s.w_s1_hit[ i ] @= h1
        s.w_s1_val[ i ] @= v1
        s.w_s2_hit[ i ] @= h2
        s.w_s2_val[ i ] @= v2
        s.w_s3_hit[ i ] @= h3
        s.w_s3_val[ i ] @= v3

    @update_ff
    def up_iq_ff():
      if s.reset | s.flush:
        s.q_valid <<= b16( 0 )
      else:
        br_age  = s.squash_rob - s.rob_head
        new_val = s.occ_mask_w

        for i in range( iq_size ):
          if trunc( new_val >> zext( b4( i ), 16 ), 1 ) == b1( 1 ):
            if s.squash_en & ( ( s.q_rob[ i ] - s.rob_head ) > br_age ):
              new_val = new_val & ( ~( b16( 1 ) << zext( b4( i ), 16 ) ) )
            else:
              if s.w_s1_hit[ i ] == b1( 1 ):
                s.q_s1_rdy[ i ] <<= b1( 1 )
                s.q_s1_val[ i ] <<= s.w_s1_val[ i ]
              if s.w_s2_hit[ i ] == b1( 1 ):
                s.q_s2_rdy[ i ] <<= b1( 1 )
                s.q_s2_val[ i ] <<= s.w_s2_val[ i ]
              if s.w_s3_hit[ i ] == b1( 1 ):
                s.q_s3_rdy[ i ] <<= b1( 1 )
                s.q_s3_val[ i ] <<= s.w_s3_val[ i ]

        if s.squash_en == b1( 0 ):
          occ = new_val
          for k in range( width ):
            if s.disp_en[ k ] & ( s.disp_fu[ k ] == b2( FU_FPU ) ):
              found = b1( 0 )
              slot  = b4( 0 )
              for i in range( iq_size ):
                if ( found == b1( 0 ) ) & ( trunc( occ >> zext( b4( i ), 16 ), 1 ) == b1( 0 ) ):
                  found = b1( 1 )
                  slot  = b4( i )
              if found == b1( 1 ):
                occ = occ | ( b16( 1 ) << zext( slot, 16 ) )
                s.q_rob[ slot ]    <<= s.disp_rob[ k ]
                s.q_op[ slot ]     <<= s.disp_fpu_op[ k ]
                s.q_dbl[ slot ]    <<= s.disp_fpu_dbl[ k ]
                s.q_rm[ slot ]     <<= s.disp_fpu_rm[ k ]
                s.q_s1_rdy[ slot ] <<= s.disp_s1_rdy[ k ]
                s.q_s1_tag[ slot ] <<= s.disp_s1_tag[ k ]
                s.q_s1_val[ slot ] <<= s.disp_s1_val[ k ]
                s.q_s2_rdy[ slot ] <<= s.disp_s2_rdy[ k ]
                s.q_s2_tag[ slot ] <<= s.disp_s2_tag[ k ]
                s.q_s2_val[ slot ] <<= s.disp_s2_val[ k ]
                s.q_s3_rdy[ slot ] <<= s.disp_s3_rdy[ k ]
                s.q_s3_tag[ slot ] <<= s.disp_s3_tag[ k ]
                s.q_s3_val[ slot ] <<= s.disp_s3_val[ k ]
          new_val = occ

        s.q_valid <<= new_val

#-------------------------------------------------------------------------
# HpIssueCluster (Top-Level 112-Entry Distributed Scheduler)
#-------------------------------------------------------------------------

class HpIssueCluster( Component ):

  def construct(
    s,
    width    : int = 10,
    rob_size : int = 512,
    sq_size  : int = 32,
    nwake    : int = 14,
  ):
    rob_bits = rob_size.bit_length() - 1
    sq_bits  = sq_size.bit_length() - 1
    RobTagT  = mk_bits( rob_bits )
    SqIdxT   = mk_bits( sq_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.rob_head          = InPort( RobTagT )
    s.has_unr_st        = InPort( Bits1   )
    s.oldest_unr_st_age = InPort( RobTagT )
    s.fpu_busy          = [ InPort( Bits1 ) for _ in range( 2 ) ]

    s.flush             = InPort( Bits1   )
    s.squash_en         = InPort( Bits1   )
    s.squash_rob        = InPort( RobTagT )
    s.mem_dealloc_en    = [ InPort( Bits1 ) for _ in range( 2 ) ]
    s.ptw_flt_dealloc   = InPort( Bits1   )
    s.ptw_flt_iq_idx    = InPort( Bits5   )

    s.wake_v            = [ InPort( Bits1   ) for _ in range( nwake ) ]
    s.wake_rob          = [ InPort( RobTagT ) for _ in range( nwake ) ]
    s.wake_val          = [ InPort( Bits64  ) for _ in range( nwake ) ]

    s.disp_en           = [ InPort( Bits1   ) for _ in range( width ) ]
    s.disp_fu           = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_int_bank     = [ InPort( Bits2   ) for _ in range( width ) ]
    s.disp_rob          = [ InPort( RobTagT ) for _ in range( width ) ]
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
    s.disp_ghr          = [ InPort( Bits24  ) for _ in range( width ) ]
    s.disp_ras_sp       = [ InPort( Bits4   ) for _ in range( width ) ]
    s.disp_chk_cid      = [ InPort( Bits4   ) for _ in range( width ) ]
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

    # 8 ALU/Branch issue outputs
    s.sel_alu_v         = [ OutPort( Bits1   ) for _ in range( 8 ) ]
    s.sel_alu_rob       = [ OutPort( RobTagT ) for _ in range( 8 ) ]
    s.sel_alu_pc        = [ OutPort( Bits64  ) for _ in range( 8 ) ]
    s.sel_alu_inst_len  = [ OutPort( Bits64  ) for _ in range( 8 ) ]
    s.sel_alu_imm       = [ OutPort( Bits64  ) for _ in range( 8 ) ]
    s.sel_alu_op        = [ OutPort( Bits5   ) for _ in range( 8 ) ]
    s.sel_alu_a_pc      = [ OutPort( Bits1   ) for _ in range( 8 ) ]
    s.sel_alu_b_imm     = [ OutPort( Bits1   ) for _ in range( 8 ) ]
    s.sel_alu_is_br     = [ OutPort( Bits1   ) for _ in range( 8 ) ]
    s.sel_alu_br_f3     = [ OutPort( Bits3   ) for _ in range( 8 ) ]
    s.sel_alu_is_jal    = [ OutPort( Bits1   ) for _ in range( 8 ) ]
    s.sel_alu_is_jalr   = [ OutPort( Bits1   ) for _ in range( 8 ) ]
    s.sel_alu_br_type   = [ OutPort( Bits2   ) for _ in range( 8 ) ]
    s.sel_alu_pred_tkn  = [ OutPort( Bits1   ) for _ in range( 8 ) ]
    s.sel_alu_pred_tgt  = [ OutPort( Bits64  ) for _ in range( 8 ) ]
    s.sel_alu_ghr       = [ OutPort( Bits24  ) for _ in range( 8 ) ]
    s.sel_alu_ras_sp    = [ OutPort( Bits4   ) for _ in range( 8 ) ]
    s.sel_alu_chk_cid   = [ OutPort( Bits4   ) for _ in range( 8 ) ]
    s.sel_alu_s1_val    = [ OutPort( Bits64  ) for _ in range( 8 ) ]
    s.sel_alu_s2_val    = [ OutPort( Bits64  ) for _ in range( 8 ) ]

    # 2 Memory issue outputs
    s.sel_mem_v         = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_iq        = [ OutPort( Bits5   ) for _ in range( 2 ) ]
    s.sel_mem_rob       = [ OutPort( RobTagT ) for _ in range( 2 ) ]
    s.sel_mem_imm       = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_mem_is_store  = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_is_fp     = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_size      = [ OutPort( Bits4   ) for _ in range( 2 ) ]
    s.sel_mem_uns       = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_sq_idx    = [ OutPort( SqIdxT  ) for _ in range( 2 ) ]
    s.sel_mem_s1_val    = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_mem_s2_val    = [ OutPort( Bits64  ) for _ in range( 2 ) ]

    # 2 FPU issue outputs
    s.sel_fpu_v         = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_fpu_rob       = [ OutPort( RobTagT ) for _ in range( 2 ) ]
    s.sel_fpu_op        = [ OutPort( Bits5   ) for _ in range( 2 ) ]
    s.sel_fpu_dbl       = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_fpu_rm        = [ OutPort( Bits3   ) for _ in range( 2 ) ]
    s.sel_fpu_s1_val    = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_fpu_s2_val    = [ OutPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_fpu_s3_val    = [ OutPort( Bits64  ) for _ in range( 2 ) ]

    # Free capacity exports
    s.int_free_cnt      = [ OutPort( Bits5 ) for _ in range( 4 ) ]
    s.mem_free_cnt      = OutPort( Bits6 )
    s.fp_free_cnt       = OutPort( Bits5 )

    #---------------------------------------------------------------------
    # Submodule Instantiation & Structural Wiring
    #---------------------------------------------------------------------

    s.int_iq = [
      HpIntIqBank(
        bank_id=b, width=width, iq_size=16, rob_size=rob_size, nwake=nwake,
      )
      for b in range( 4 )
    ]
    s.mem_iq = HpMemIq(
      width=width, iq_size=32, rob_size=rob_size, sq_size=sq_size, nwake=nwake,
    )
    s.fp_iq  = HpFpIq(
      width=width, iq_size=16, rob_size=rob_size, nwake=nwake,
    )

    for b in range( 4 ):
      iq = s.int_iq[ b ]
      iq.rob_head   //= s.rob_head
      iq.flush      //= s.flush
      iq.squash_en  //= s.squash_en
      iq.squash_rob //= s.squash_rob
      s.int_free_cnt[ b ] //= iq.free_cnt

      for w in range( nwake ):
        iq.wake_v[ w ]   //= s.wake_v[ w ]
        iq.wake_rob[ w ] //= s.wake_rob[ w ]
        iq.wake_val[ w ] //= s.wake_val[ w ]

      for k in range( width ):
        iq.disp_en[ k ]        //= s.disp_en[ k ]
        iq.disp_fu[ k ]        //= s.disp_fu[ k ]
        iq.disp_bank[ k ]      //= s.disp_int_bank[ k ]
        iq.disp_rob[ k ]       //= s.disp_rob[ k ]
        iq.disp_pc[ k ]        //= s.disp_pc[ k ]
        iq.disp_inst_len[ k ]  //= s.disp_inst_len[ k ]
        iq.disp_imm[ k ]       //= s.disp_imm[ k ]
        iq.disp_alu_op[ k ]    //= s.disp_alu_op[ k ]
        iq.disp_alu_a_pc[ k ]  //= s.disp_alu_a_pc[ k ]
        iq.disp_alu_b_imm[ k ] //= s.disp_alu_b_imm[ k ]
        iq.disp_is_br[ k ]     //= s.disp_is_br[ k ]
        iq.disp_br_f3[ k ]     //= s.disp_br_f3[ k ]
        iq.disp_is_jal[ k ]    //= s.disp_is_jal[ k ]
        iq.disp_is_jalr[ k ]   //= s.disp_is_jalr[ k ]
        iq.disp_br_type[ k ]   //= s.disp_br_type[ k ]
        iq.disp_pred_tkn[ k ]  //= s.disp_pred_tkn[ k ]
        iq.disp_pred_tgt[ k ]  //= s.disp_pred_tgt[ k ]
        iq.disp_ghr[ k ]       //= s.disp_ghr[ k ]
        iq.disp_ras_sp[ k ]    //= s.disp_ras_sp[ k ]
        iq.disp_chk_cid[ k ]   //= s.disp_chk_cid[ k ]
        iq.disp_s1_rdy[ k ]    //= s.disp_s1_rdy[ k ]
        iq.disp_s1_tag[ k ]    //= s.disp_s1_tag[ k ]
        iq.disp_s1_val[ k ]    //= s.disp_s1_val[ k ]
        iq.disp_s2_rdy[ k ]    //= s.disp_s2_rdy[ k ]
        iq.disp_s2_tag[ k ]    //= s.disp_s2_tag[ k ]
        iq.disp_s2_val[ k ]    //= s.disp_s2_val[ k ]

      for p in range( 2 ):
        lane = 2 * b + p
        s.sel_alu_v[ lane ]        //= iq.sel_v[ p ]
        s.sel_alu_rob[ lane ]      //= iq.sel_rob[ p ]
        s.sel_alu_pc[ lane ]       //= iq.sel_pc[ p ]
        s.sel_alu_inst_len[ lane ] //= iq.sel_inst_len[ p ]
        s.sel_alu_imm[ lane ]      //= iq.sel_imm[ p ]
        s.sel_alu_op[ lane ]       //= iq.sel_alu_op[ p ]
        s.sel_alu_a_pc[ lane ]     //= iq.sel_a_pc[ p ]
        s.sel_alu_b_imm[ lane ]    //= iq.sel_b_imm[ p ]
        s.sel_alu_is_br[ lane ]    //= iq.sel_is_br[ p ]
        s.sel_alu_br_f3[ lane ]    //= iq.sel_br_f3[ p ]
        s.sel_alu_is_jal[ lane ]   //= iq.sel_is_jal[ p ]
        s.sel_alu_is_jalr[ lane ]  //= iq.sel_is_jalr[ p ]
        s.sel_alu_br_type[ lane ]  //= iq.sel_br_type[ p ]
        s.sel_alu_pred_tkn[ lane ] //= iq.sel_pred_tkn[ p ]
        s.sel_alu_pred_tgt[ lane ] //= iq.sel_pred_tgt[ p ]
        s.sel_alu_ghr[ lane ]      //= iq.sel_ghr[ p ]
        s.sel_alu_ras_sp[ lane ]   //= iq.sel_ras_sp[ p ]
        s.sel_alu_chk_cid[ lane ]  //= iq.sel_chk_cid[ p ]
        s.sel_alu_s1_val[ lane ]   //= iq.sel_s1_val[ p ]
        s.sel_alu_s2_val[ lane ]   //= iq.sel_s2_val[ p ]

    # MemIQ wiring
    s.mem_iq.rob_head          //= s.rob_head
    s.mem_iq.has_unr_st        //= s.has_unr_st
    s.mem_iq.oldest_unr_st_age //= s.oldest_unr_st_age
    s.mem_iq.flush             //= s.flush
    s.mem_iq.squash_en         //= s.squash_en
    s.mem_iq.squash_rob        //= s.squash_rob
    s.mem_iq.ptw_flt_dealloc   //= s.ptw_flt_dealloc
    s.mem_iq.ptw_flt_iq_idx    //= s.ptw_flt_iq_idx
    s.mem_free_cnt             //= s.mem_iq.free_cnt

    for p in range( 2 ):
      s.mem_iq.mem_dealloc_en[ p ] //= s.mem_dealloc_en[ p ]
      s.sel_mem_v[ p ]             //= s.mem_iq.sel_v[ p ]
      s.sel_mem_iq[ p ]            //= s.mem_iq.sel_iq[ p ]
      s.sel_mem_rob[ p ]           //= s.mem_iq.sel_rob[ p ]
      s.sel_mem_imm[ p ]           //= s.mem_iq.sel_imm[ p ]
      s.sel_mem_is_store[ p ]      //= s.mem_iq.sel_is_store[ p ]
      s.sel_mem_is_fp[ p ]         //= s.mem_iq.sel_is_fp[ p ]
      s.sel_mem_size[ p ]          //= s.mem_iq.sel_size[ p ]
      s.sel_mem_uns[ p ]           //= s.mem_iq.sel_uns[ p ]
      s.sel_mem_sq_idx[ p ]        //= s.mem_iq.sel_sq_idx[ p ]
      s.sel_mem_s1_val[ p ]        //= s.mem_iq.sel_s1_val[ p ]
      s.sel_mem_s2_val[ p ]        //= s.mem_iq.sel_s2_val[ p ]

    for w in range( nwake ):
      s.mem_iq.wake_v[ w ]   //= s.wake_v[ w ]
      s.mem_iq.wake_rob[ w ] //= s.wake_rob[ w ]
      s.mem_iq.wake_val[ w ] //= s.wake_val[ w ]

    for k in range( width ):
      s.mem_iq.disp_en[ k ]        //= s.disp_en[ k ]
      s.mem_iq.disp_fu[ k ]        //= s.disp_fu[ k ]
      s.mem_iq.disp_rob[ k ]       //= s.disp_rob[ k ]
      s.mem_iq.disp_imm[ k ]       //= s.disp_imm[ k ]
      s.mem_iq.disp_is_store[ k ]  //= s.disp_is_store[ k ]
      s.mem_iq.disp_is_fp_mem[ k ] //= s.disp_is_fp_mem[ k ]
      s.mem_iq.disp_mem_size[ k ]  //= s.disp_mem_size[ k ]
      s.mem_iq.disp_mem_uns[ k ]   //= s.disp_mem_uns[ k ]
      s.mem_iq.disp_sq_idx[ k ]    //= s.disp_sq_idx[ k ]
      s.mem_iq.disp_s1_rdy[ k ]    //= s.disp_s1_rdy[ k ]
      s.mem_iq.disp_s1_tag[ k ]    //= s.disp_s1_tag[ k ]
      s.mem_iq.disp_s1_val[ k ]    //= s.disp_s1_val[ k ]
      s.mem_iq.disp_s2_rdy[ k ]    //= s.disp_s2_rdy[ k ]
      s.mem_iq.disp_s2_tag[ k ]    //= s.disp_s2_tag[ k ]
      s.mem_iq.disp_s2_val[ k ]    //= s.disp_s2_val[ k ]

    # FpIQ wiring
    s.fp_iq.rob_head   //= s.rob_head
    s.fp_iq.flush      //= s.flush
    s.fp_iq.squash_en  //= s.squash_en
    s.fp_iq.squash_rob //= s.squash_rob
    s.fp_free_cnt      //= s.fp_iq.free_cnt

    for p in range( 2 ):
      s.fp_iq.fpu_busy[ p ] //= s.fpu_busy[ p ]
      s.sel_fpu_v[ p ]      //= s.fp_iq.sel_v[ p ]
      s.sel_fpu_rob[ p ]    //= s.fp_iq.sel_rob[ p ]
      s.sel_fpu_op[ p ]     //= s.fp_iq.sel_op[ p ]
      s.sel_fpu_dbl[ p ]    //= s.fp_iq.sel_dbl[ p ]
      s.sel_fpu_rm[ p ]     //= s.fp_iq.sel_rm[ p ]
      s.sel_fpu_s1_val[ p ] //= s.fp_iq.sel_s1_val[ p ]
      s.sel_fpu_s2_val[ p ] //= s.fp_iq.sel_s2_val[ p ]
      s.sel_fpu_s3_val[ p ] //= s.fp_iq.sel_s3_val[ p ]

    for w in range( nwake ):
      s.fp_iq.wake_v[ w ]   //= s.wake_v[ w ]
      s.fp_iq.wake_rob[ w ] //= s.wake_rob[ w ]
      s.fp_iq.wake_val[ w ] //= s.wake_val[ w ]

    for k in range( width ):
      s.fp_iq.disp_en[ k ]      //= s.disp_en[ k ]
      s.fp_iq.disp_fu[ k ]      //= s.disp_fu[ k ]
      s.fp_iq.disp_rob[ k ]     //= s.disp_rob[ k ]
      s.fp_iq.disp_fpu_op[ k ]  //= s.disp_fpu_op[ k ]
      s.fp_iq.disp_fpu_dbl[ k ] //= s.disp_fpu_dbl[ k ]
      s.fp_iq.disp_fpu_rm[ k ]  //= s.disp_fpu_rm[ k ]
      s.fp_iq.disp_s1_rdy[ k ]  //= s.disp_s1_rdy[ k ]
      s.fp_iq.disp_s1_tag[ k ]  //= s.disp_s1_tag[ k ]
      s.fp_iq.disp_s1_val[ k ]  //= s.disp_s1_val[ k ]
      s.fp_iq.disp_s2_rdy[ k ]  //= s.disp_s2_rdy[ k ]
      s.fp_iq.disp_s2_tag[ k ]  //= s.disp_s2_tag[ k ]
      s.fp_iq.disp_s2_val[ k ]  //= s.disp_s2_val[ k ]
      s.fp_iq.disp_s3_rdy[ k ]  //= s.disp_s3_rdy[ k ]
      s.fp_iq.disp_s3_tag[ k ]  //= s.disp_s3_tag[ k ]
      s.fp_iq.disp_s3_val[ k ]  //= s.disp_s3_val[ k ]

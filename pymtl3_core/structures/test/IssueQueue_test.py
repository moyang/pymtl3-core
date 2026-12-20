"""
==========================================================================
IssueQueue_test.py
==========================================================================
Unit tests for `IssueQueue` (age-ordered selection across ALU/MEM/FPU,
unresolved-store load blocking, multi-CDB wakeup, same-cycle slot reuse,
partial branch squash, and zero-fallback compilation).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from pymtl3_core.structures.IssueQueue import (
  FU_ALU,
  FU_FPU,
  FU_MEM,
  IssueQueue,
)
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helper
#-------------------------------------------------------------------------

def _clear_inputs( dut, width, nwake ):
  dut.rob_head          @= b5( 0 )
  dut.has_unr_st        @= b1( 0 )
  dut.oldest_unr_st_age @= b5( 31 )
  dut.fpu_busy          @= b1( 0 )
  dut.flush             @= b1( 0 )
  dut.squash_en         @= b1( 0 )
  dut.squash_rob        @= b5( 0 )
  dut.mem_dealloc_en    @= b1( 0 )
  dut.ptw_flt_dealloc   @= b1( 0 )
  dut.ptw_flt_iq_idx    @= b4( 0 )
  for w in range( nwake ):
    dut.wake_v[ w ]   @= b1( 0 )
    dut.wake_rob[ w ] @= b5( 0 )
    dut.wake_val[ w ] @= b64( 0 )
  dut.disp_cnt @= b4( 0 )
  for k in range( width ):
    dut.disp_rob[ k ]       @= b5( 0 )
    dut.disp_fu[ k ]        @= b2( FU_ALU )
    dut.disp_pc[ k ]        @= b64( 0 )
    dut.disp_inst_len[ k ]  @= b64( 4 )
    dut.disp_imm[ k ]       @= b64( 0 )
    dut.disp_alu_op[ k ]    @= b5( 0 )
    dut.disp_alu_a_pc[ k ]  @= b1( 0 )
    dut.disp_alu_b_imm[ k ] @= b1( 0 )
    dut.disp_is_br[ k ]     @= b1( 0 )
    dut.disp_br_f3[ k ]     @= b3( 0 )
    dut.disp_is_jal[ k ]    @= b1( 0 )
    dut.disp_is_jalr[ k ]   @= b1( 0 )
    dut.disp_br_type[ k ]   @= b2( 0 )
    dut.disp_pred_tkn[ k ]  @= b1( 0 )
    dut.disp_pred_tgt[ k ]  @= b64( 0 )
    dut.disp_ghr[ k ]       @= b6( 0 )
    dut.disp_ras_sp[ k ]    @= b3( 0 )
    dut.disp_is_store[ k ]  @= b1( 0 )
    dut.disp_is_fp_mem[ k ] @= b1( 0 )
    dut.disp_mem_size[ k ]  @= b4( 8 )
    dut.disp_mem_uns[ k ]   @= b1( 0 )
    dut.disp_sq_idx[ k ]    @= b3( 0 )
    dut.disp_fpu_op[ k ]    @= b5( 0 )
    dut.disp_fpu_dbl[ k ]   @= b1( 1 )
    dut.disp_fpu_rm[ k ]    @= b3( 0 )
    dut.disp_s1_rdy[ k ]    @= b1( 1 )
    dut.disp_s1_tag[ k ]    @= b5( 0 )
    dut.disp_s1_val[ k ]    @= b64( 0 )
    dut.disp_s2_rdy[ k ]    @= b1( 1 )
    dut.disp_s2_tag[ k ]    @= b5( 0 )
    dut.disp_s2_val[ k ]    @= b64( 0 )
    dut.disp_s3_rdy[ k ]    @= b1( 1 )
    dut.disp_s3_tag[ k ]    @= b5( 0 )
    dut.disp_s3_val[ k ]    @= b64( 0 )

#-------------------------------------------------------------------------
# Functional Tests
#-------------------------------------------------------------------------

def test_iq_age_order_wakeup_and_store_blocking():
  width = 5
  nwake = width + 4
  dut   = IssueQueue( width=width, iq_size=16, rob_size=32, sq_size=8 )
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # Dispatch 4 ops:
  #   lane 0: ROB2 ALU (ready)
  #   lane 1: ROB1 ALU (waiting on ROB2)
  #   lane 2: ROB3 LOAD (ready)
  #   lane 3: ROB4 STORE (ready)
  #   lane 4: ROB5 FMA (waiting on ROB2 on s3)
  _clear_inputs( dut, width, nwake )
  dut.disp_cnt @= b4( 5 )

  dut.disp_rob[ 0 ]    @= b5( 2 )
  dut.disp_fu[ 0 ]     @= b2( FU_ALU )
  dut.disp_s1_val[ 0 ] @= b64( 100 )

  dut.disp_rob[ 1 ]    @= b5( 1 )
  dut.disp_fu[ 1 ]     @= b2( FU_ALU )
  dut.disp_s1_rdy[ 1 ] @= b1( 0 )
  dut.disp_s1_tag[ 1 ] @= b5( 2 )

  dut.disp_rob[ 2 ]      @= b5( 3 )
  dut.disp_fu[ 2 ]       @= b2( FU_MEM )
  dut.disp_is_store[ 2 ] @= b1( 0 )

  dut.disp_rob[ 3 ]      @= b5( 4 )
  dut.disp_fu[ 3 ]       @= b2( FU_MEM )
  dut.disp_is_store[ 3 ] @= b1( 1 )

  dut.disp_rob[ 4 ]    @= b5( 5 )
  dut.disp_fu[ 4 ]     @= b2( FU_FPU )
  dut.disp_s3_rdy[ 4 ] @= b1( 0 )
  dut.disp_s3_tag[ 4 ] @= b5( 2 )
  dut.sim_tick()

  # Unresolved store at age 2 blocks LOAD (ROB3), so STORE (ROB4) issues!
  _clear_inputs( dut, width, nwake )
  dut.has_unr_st        @= b1( 1 )
  dut.oldest_unr_st_age @= b5( 2 )
  dut.mem_dealloc_en    @= b1( 1 )
  dut.wake_v[ 0 ]       @= b1( 1 )
  dut.wake_rob[ 0 ]     @= b5( 2 )
  dut.wake_val[ 0 ]     @= b64( 0xCAFE )
  dut.sim_eval_combinational()

  assert int( dut.sel_alu_v[ 0 ] ) == 1
  assert int( dut.sel_alu_rob[ 0 ] ) == 2
  assert int( dut.sel_alu_v[ 1 ] ) == 0
  assert int( dut.sel_mem_v ) == 1
  assert int( dut.sel_mem_rob ) == 4
  assert int( dut.sel_fpu_v ) == 0
  # 16 total - 5 occupied + 2 freed (ROB2 ALU + ROB4 MEM) = 13 free
  assert int( dut.free_cnt ) == 13
  dut.sim_tick()

  # Next cycle: ROB1 ALU and ROB5 FMA woke up; ROB3 LOAD unblocked
  _clear_inputs( dut, width, nwake )
  dut.sim_eval_combinational()

  assert int( dut.sel_alu_v[ 0 ] ) == 1
  assert int( dut.sel_alu_rob[ 0 ] ) == 1
  assert int( dut.sel_alu_s1_val[ 0 ] ) == 0xCAFE
  assert int( dut.sel_mem_v ) == 1
  assert int( dut.sel_mem_rob ) == 3
  assert int( dut.sel_fpu_v ) == 1
  assert int( dut.sel_fpu_rob ) == 5
  assert int( dut.sel_fpu_s3_val ) == 0xCAFE

  # Partial squash at ROB2 -> removes ROB3 & ROB5 (ROB1 already issuing)
  dut.squash_en  @= b1( 1 )
  dut.squash_rob @= b5( 2 )
  dut.sim_tick()

  _clear_inputs( dut, width, nwake )
  dut.sim_eval_combinational()
  assert int( dut.sel_alu_v[ 0 ] ) == 0
  assert int( dut.sel_mem_v ) == 0
  assert int( dut.sel_fpu_v ) == 0
  assert int( dut.free_cnt ) == 16

def test_iq_zero_fallback():
  assert_zero_fallback( IssueQueue, width=5, iq_size=16 )
  assert_zero_fallback( IssueQueue, width=2, iq_size=16 )

"""
==========================================================================
ReorderBuffer_test.py
==========================================================================
Unit tests for `ReorderBuffer` (W-wide dispatch, out-of-order CDB
writeback, W-wide commit stopping on store/exception/misaligned head,
eager partial branch squash, and zero-fallback compilation).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from pymtl3_core.structures.ReorderBuffer import ReorderBuffer
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helper
#-------------------------------------------------------------------------

def _clear_inputs( dut, width ):
  dut.head_idle         @= b1( 1 )
  dut.dmem_is_commit_st @= b1( 0 )
  dut.dmem_resp_val     @= b1( 0 )
  dut.dmem_resp_err     @= b1( 0 )
  dut.sq_head_vaddr     @= b64( 0 )
  dut.arch_pc           @= b64( 0x80000000 )
  dut.head_pop_one      @= b1( 0 )
  dut.flush             @= b1( 0 )
  dut.squash_en         @= b1( 0 )
  dut.squash_rob        @= b5( 0 )
  for p in range( width ):
    dut.alu_wb_v[ p ]       @= b1( 0 )
    dut.alu_wb_rob[ p ]     @= b5( 0 )
    dut.alu_wb_val[ p ]     @= b64( 0 )
    dut.alu_wb_br_tkn[ p ]  @= b1( 0 )
    dut.alu_wb_next_pc[ p ] @= b64( 0 )
  dut.ld_resp_v         @= b1( 0 )
  dut.ld_resp_rob       @= b5( 0 )
  dut.ld_resp_val       @= b64( 0 )
  dut.ld_resp_exc       @= b1( 0 )
  dut.ld_resp_exc_cause @= b6( 0 )
  dut.ld_resp_exc_tval  @= b64( 0 )
  dut.ld_fwd_v          @= b1( 0 )
  dut.ld_fwd_rob        @= b5( 0 )
  dut.ld_fwd_val        @= b64( 0 )
  dut.fpu_wb_v          @= b1( 0 )
  dut.fpu_wb_rob        @= b5( 0 )
  dut.fpu_wb_val        @= b64( 0 )
  dut.fpu_wb_fflags     @= b5( 0 )
  dut.st_agu_v          @= b1( 0 )
  dut.st_agu_rob        @= b5( 0 )
  dut.mem_mis_v         @= b1( 0 )
  dut.mem_mis_rob       @= b5( 0 )
  dut.mem_mis_vaddr     @= b64( 0 )
  dut.mem_mis_wdata     @= b64( 0 )
  dut.mem_flt_v         @= b1( 0 )
  dut.mem_flt_rob       @= b5( 0 )
  dut.mem_flt_cause     @= b6( 0 )
  dut.mem_flt_tval      @= b64( 0 )
  dut.ptw_flt_v         @= b1( 0 )
  dut.ptw_flt_rob       @= b5( 0 )
  dut.ptw_flt_cause     @= b6( 0 )
  dut.ptw_flt_tval      @= b64( 0 )
  dut.disp_cnt          @= b4( 0 )
  for k in range( width ):
    dut.disp_pc[ k ]        @= b64( 0 )
    dut.disp_next_pc[ k ]   @= b64( 0 )
    dut.disp_raw[ k ]       @= b32( 0 )
    dut.disp_is_rvc[ k ]    @= b1( 0 )
    dut.disp_rd[ k ]        @= b5( 0 )
    dut.disp_we_x[ k ]      @= b1( 0 )
    dut.disp_we_f[ k ]      @= b1( 0 )
    dut.disp_is_store[ k ]  @= b1( 0 )
    dut.disp_is_ctrl[ k ]   @= b1( 0 )
    dut.disp_is_br[ k ]     @= b1( 0 )
    dut.disp_br_type[ k ]   @= b2( 0 )
    dut.disp_ghr[ k ]       @= b6( 0 )
    dut.disp_ras_sp[ k ]    @= b3( 0 )
    dut.disp_mem_is_fp[ k ] @= b1( 0 )
    dut.disp_mem_size[ k ]  @= b4( 8 )
    dut.disp_mem_uns[ k ]   @= b1( 0 )

#-------------------------------------------------------------------------
# Functional Tests
#-------------------------------------------------------------------------

def test_rob_ooo_wb_wide_commit_and_store_stop():
  width = 5
  dut   = ReorderBuffer( width=width, rob_size=32 )
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # Dispatch 4 insts: ROB0(ALU), ROB1(ALU), ROB2(STORE), ROB3(ALU)
  _clear_inputs( dut, width )
  dut.disp_cnt @= b4( 4 )
  for k in range( 4 ):
    dut.disp_pc[ k ]       @= b64( 0x80000000 + 4 * k )
    dut.disp_next_pc[ k ]  @= b64( 0x80000004 + 4 * k )
    dut.disp_rd[ k ]       @= b5( k + 1 )
    dut.disp_we_x[ k ]     @= b1( 0 if k == 2 else 1 )
    dut.disp_is_store[ k ] @= b1( 1 if k == 2 else 0 )
  dut.sim_tick()

  assert int( dut.head ) == 0
  assert int( dut.tail ) == 4
  assert int( dut.cnt ) == 4

  # Out-of-order completion: ROB3, ROB2 (store AGU), ROB1, ROB0 all finish
  _clear_inputs( dut, width )
  dut.alu_wb_v[ 0 ]       @= b1( 1 )
  dut.alu_wb_rob[ 0 ]     @= b5( 3 )
  dut.alu_wb_val[ 0 ]     @= b64( 33 )
  dut.alu_wb_next_pc[ 0 ] @= b64( 0x80000010 )

  dut.alu_wb_v[ 1 ]       @= b1( 1 )
  dut.alu_wb_rob[ 1 ]     @= b5( 1 )
  dut.alu_wb_val[ 1 ]     @= b64( 11 )
  dut.alu_wb_next_pc[ 1 ] @= b64( 0x80000008 )

  dut.alu_wb_v[ 2 ]       @= b1( 1 )
  dut.alu_wb_rob[ 2 ]     @= b5( 0 )
  dut.alu_wb_val[ 2 ]     @= b64( 10 )
  dut.alu_wb_next_pc[ 2 ] @= b64( 0x80000004 )

  dut.st_agu_v            @= b1( 1 )
  dut.st_agu_rob          @= b5( 2 )
  dut.sim_tick()

  # Evaluate commit: ROB0 & ROB1 commit, stopping before ROB2 (store)
  _clear_inputs( dut, width )
  dut.sim_eval_combinational()
  assert int( dut.commit_cnt ) == 2
  assert int( dut.st_head_issue ) == 0
  dut.sim_tick()

  assert int( dut.head ) == 2
  assert int( dut.cnt ) == 2

  # Now ROB2 (store) is at head -> st_head_issue asserts, commit_cnt == 0
  _clear_inputs( dut, width )
  dut.sim_eval_combinational()
  assert int( dut.st_head_issue ) == 1
  assert int( dut.commit_cnt ) == 0
  dut.sim_tick()

  # Store response arrives -> ROB2 + ready ROB3 commit together!
  _clear_inputs( dut, width )
  dut.dmem_is_commit_st @= b1( 1 )
  dut.dmem_resp_val     @= b1( 1 )
  dut.sim_eval_combinational()
  assert int( dut.st_head_done ) == 1
  assert int( dut.commit_cnt ) == 2
  dut.sim_tick()

  assert int( dut.head ) == 4
  assert int( dut.cnt ) == 0

def test_rob_partial_branch_squash():
  width = 5
  dut   = ReorderBuffer( width=width, rob_size=32 )
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # Dispatch 5 instructions: ROB0(ALU), ROB1(BR), ROB2..4(wrong path)
  _clear_inputs( dut, width )
  dut.disp_cnt @= b4( 5 )
  for k in range( 5 ):
    dut.disp_pc[ k ]      @= b64( 0x80000000 + 4 * k )
    dut.disp_next_pc[ k ] @= b64( 0x80000004 + 4 * k )
    dut.disp_is_br[ k ]   @= b1( 1 if k == 1 else 0 )
  dut.sim_tick()

  # ROB0 finishes first
  _clear_inputs( dut, width )
  dut.alu_wb_v[ 0 ]       @= b1( 1 )
  dut.alu_wb_rob[ 0 ]     @= b5( 0 )
  dut.alu_wb_val[ 0 ]     @= b64( 42 )
  dut.alu_wb_next_pc[ 0 ] @= b64( 0x80000004 )
  dut.sim_tick()

  # Same cycle: ROB0 commits, ROB1 mispredicts (squash younger ROB2..4),
  # and wrong-path ROB3 tries to write back (must be dropped)
  _clear_inputs( dut, width )
  dut.squash_en           @= b1( 1 )
  dut.squash_rob          @= b5( 1 )
  dut.alu_wb_v[ 0 ]       @= b1( 1 )
  dut.alu_wb_rob[ 0 ]     @= b5( 1 )
  dut.alu_wb_br_tkn[ 0 ]  @= b1( 1 )
  dut.alu_wb_next_pc[ 0 ] @= b64( 0x80000100 )
  dut.alu_wb_v[ 1 ]       @= b1( 1 )
  dut.alu_wb_rob[ 1 ]     @= b5( 3 )
  dut.alu_wb_val[ 1 ]     @= b64( 999 )
  dut.sim_tick()

  # Only ROB1 survives (head=1, tail=2, cnt=1), done=1, target=0x80000100
  assert int( dut.head ) == 1
  assert int( dut.tail ) == 2
  assert int( dut.cnt ) == 1
  assert int( dut.valid[ 1 ] ) == 1
  assert int( dut.done[ 1 ] ) == 1
  assert int( dut.next_pc[ 1 ] ) == 0x80000100
  assert int( dut.valid[ 2 ] ) == 0
  assert int( dut.valid[ 3 ] ) == 0
  assert int( dut.done[ 3 ] ) == 0

def test_rob_zero_fallback():
  assert_zero_fallback( ReorderBuffer, width=5, rob_size=32 )
  assert_zero_fallback( ReorderBuffer, width=2, rob_size=32 )

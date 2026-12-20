"""
==========================================================================
RenameTable_test.py
==========================================================================
Unit tests for `RenameTable` (W-wide rename, WAW override, commit clear vs
same-cycle dispatch, 1-cycle ROB recovery, flush, and zero-fallback
compilation).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from pymtl3_core.structures.RenameTable import RenameTable
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helper
#-------------------------------------------------------------------------

def _clear_inputs( dut, width, rob_size ):
  dut.flush        @= b1( 0 )
  dut.recover_en   @= b1( 0 )
  dut.recover_head @= b5( 0 )
  dut.recover_cnt  @= b6( 0 )
  for i in range( rob_size ):
    dut.rob_rd[ i ]   @= b5( 0 )
    dut.rob_we_x[ i ] @= b1( 0 )
    dut.rob_we_f[ i ] @= b1( 0 )
  for k in range( width ):
    dut.commit_en[ k ]   @= b1( 0 )
    dut.commit_we_x[ k ] @= b1( 0 )
    dut.commit_we_f[ k ] @= b1( 0 )
    dut.commit_rd[ k ]   @= b5( 0 )
    dut.commit_rob[ k ]  @= b5( 0 )
    dut.disp_en[ k ]     @= b1( 0 )
    dut.disp_we_x[ k ]   @= b1( 0 )
    dut.disp_we_f[ k ]   @= b1( 0 )
    dut.disp_rd[ k ]     @= b5( 0 )
    dut.disp_rob[ k ]    @= b5( 0 )

#-------------------------------------------------------------------------
# Functional Tests
#-------------------------------------------------------------------------

def test_rename_table_dispatch_commit_and_waw():
  width    = 5
  rob_size = 32
  dut      = RenameTable( width=width, rob_size=rob_size )
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # Dispatch 4 lanes: x1->ROB0, x1->ROB1 (WAW), f0->ROB2, x0->ROB3
  _clear_inputs( dut, width, rob_size )
  dut.disp_en[ 0 ]   @= b1( 1 )
  dut.disp_we_x[ 0 ] @= b1( 1 )
  dut.disp_rd[ 0 ]   @= b5( 1 )
  dut.disp_rob[ 0 ]  @= b5( 0 )

  dut.disp_en[ 1 ]   @= b1( 1 )
  dut.disp_we_x[ 1 ] @= b1( 1 )
  dut.disp_rd[ 1 ]   @= b5( 1 )
  dut.disp_rob[ 1 ]  @= b5( 1 )

  dut.disp_en[ 2 ]   @= b1( 1 )
  dut.disp_we_f[ 2 ] @= b1( 1 )
  dut.disp_rd[ 2 ]   @= b5( 0 )
  dut.disp_rob[ 2 ]  @= b5( 2 )

  dut.disp_en[ 3 ]   @= b1( 1 )
  dut.disp_we_x[ 3 ] @= b1( 1 )
  dut.disp_rd[ 3 ]   @= b5( 0 )
  dut.disp_rob[ 3 ]  @= b5( 3 )
  dut.sim_tick()

  assert int( dut.rat_valid[ 0 ] ) == 0
  assert int( dut.rat_valid[ 1 ] ) == 1
  assert int( dut.rat_tag[ 1 ] ) == 1
  assert int( dut.frat_valid[ 0 ] ) == 1
  assert int( dut.frat_tag[ 0 ] ) == 2

  # Commit ROB0 (x1): must NOT clear RAT[1] (owned by ROB1)
  # Commit ROB2 (f0) and dispatch f0->ROB4 on same cycle (dispatch wins)
  _clear_inputs( dut, width, rob_size )
  dut.commit_en[ 0 ]   @= b1( 1 )
  dut.commit_we_x[ 0 ] @= b1( 1 )
  dut.commit_rd[ 0 ]   @= b5( 1 )
  dut.commit_rob[ 0 ]  @= b5( 0 )

  dut.commit_en[ 1 ]   @= b1( 1 )
  dut.commit_we_f[ 1 ] @= b1( 1 )
  dut.commit_rd[ 1 ]   @= b5( 0 )
  dut.commit_rob[ 1 ]  @= b5( 2 )

  dut.disp_en[ 0 ]     @= b1( 1 )
  dut.disp_we_f[ 0 ]   @= b1( 1 )
  dut.disp_rd[ 0 ]     @= b5( 0 )
  dut.disp_rob[ 0 ]    @= b5( 4 )
  dut.sim_tick()

  assert int( dut.rat_valid[ 1 ] ) == 1
  assert int( dut.rat_tag[ 1 ] ) == 1
  assert int( dut.frat_valid[ 0 ] ) == 1
  assert int( dut.frat_tag[ 0 ] ) == 4

  # Commit ROB1 (x1) -> clears RAT[1]
  _clear_inputs( dut, width, rob_size )
  dut.commit_en[ 0 ]   @= b1( 1 )
  dut.commit_we_x[ 0 ] @= b1( 1 )
  dut.commit_rd[ 0 ]   @= b5( 1 )
  dut.commit_rob[ 0 ]  @= b5( 1 )
  dut.sim_tick()

  assert int( dut.rat_valid[ 1 ] ) == 0

def test_rename_table_recovery_and_flush():
  width    = 5
  rob_size = 32
  dut      = RenameTable( width=width, rob_size=rob_size )
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # Speculative mappings in RAT before recovery (x5->ROB20, x6->ROB21)
  _clear_inputs( dut, width, rob_size )
  dut.disp_en[ 0 ]   @= b1( 1 )
  dut.disp_we_x[ 0 ] @= b1( 1 )
  dut.disp_rd[ 0 ]   @= b5( 5 )
  dut.disp_rob[ 0 ]  @= b5( 20 )
  dut.disp_en[ 1 ]   @= b1( 1 )
  dut.disp_we_x[ 1 ] @= b1( 1 )
  dut.disp_rd[ 1 ]   @= b5( 6 )
  dut.disp_rob[ 1 ]  @= b5( 21 )
  dut.sim_tick()

  assert int( dut.rat_valid[ 6 ] ) == 1

  # Recover across ROB wrap: head=30, cnt=3 -> ROB30(x5), ROB31(x5), ROB0(f3)
  _clear_inputs( dut, width, rob_size )
  dut.recover_en       @= b1( 1 )
  dut.recover_head     @= b5( 30 )
  dut.recover_cnt      @= b6( 3 )
  dut.rob_rd[ 30 ]     @= b5( 5 )
  dut.rob_we_x[ 30 ]   @= b1( 1 )
  dut.rob_rd[ 31 ]     @= b5( 5 )
  dut.rob_we_x[ 31 ]   @= b1( 1 )
  dut.rob_rd[ 0 ]      @= b5( 3 )
  dut.rob_we_f[ 0 ]    @= b1( 1 )
  dut.sim_tick()

  # x5 should point to younger ROB31, x6 squashed, f3 -> ROB0
  assert int( dut.rat_valid[ 5 ] ) == 1
  assert int( dut.rat_tag[ 5 ] ) == 31
  assert int( dut.rat_valid[ 6 ] ) == 0
  assert int( dut.frat_valid[ 3 ] ) == 1
  assert int( dut.frat_tag[ 3 ] ) == 0

  # Flush clears all mappings
  _clear_inputs( dut, width, rob_size )
  dut.flush @= b1( 1 )
  dut.sim_tick()

  assert int( dut.rat_valid[ 5 ] ) == 0
  assert int( dut.frat_valid[ 3 ] ) == 0

def test_rename_table_zero_fallback():
  assert_zero_fallback( RenameTable, width=5, rob_size=32 )
  assert_zero_fallback( RenameTable, width=2, rob_size=32 )

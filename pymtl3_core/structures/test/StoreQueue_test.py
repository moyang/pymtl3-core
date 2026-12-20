"""
==========================================================================
StoreQueue_test.py
==========================================================================
Unit tests for `StoreQueue` (allocation, unresolved store age tracking,
exact/overridden/partial/MMIO store-to-load forwarding, pop, partial
branch squash, and zero-fallback compilation).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from pymtl3_core.structures.StoreQueue import StoreQueue
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helper
#-------------------------------------------------------------------------

def _clear_inputs( dut, width ):
  dut.rob_head       @= b5( 0 )
  dut.flush          @= b1( 0 )
  dut.pop_head       @= b1( 0 )
  dut.squash_en      @= b1( 0 )
  dut.squash_rob     @= b5( 0 )
  dut.agu_fill_en    @= b1( 0 )
  dut.agu_fill_idx   @= b3( 0 )
  dut.agu_fill_vaddr @= b64( 0 )
  dut.agu_fill_paddr @= b64( 0 )
  dut.agu_fill_data  @= b64( 0 )
  dut.mis_fill_en    @= b1( 0 )
  dut.mis_fill_idx   @= b3( 0 )
  dut.flt_fill_en    @= b1( 0 )
  dut.flt_fill_idx   @= b3( 0 )
  dut.ptw_flt_en     @= b1( 0 )
  dut.ptw_flt_idx    @= b3( 0 )
  for k in range( width ):
    dut.disp_en[ k ]       @= b1( 0 )
    dut.disp_is_store[ k ] @= b1( 0 )
    dut.disp_rob[ k ]      @= b5( 0 )
    dut.disp_size[ k ]     @= b4( 8 )
  dut.ld_query_en    @= b1( 0 )
  dut.ld_rob         @= b5( 0 )
  dut.ld_paddr       @= b64( 0 )
  dut.ld_size        @= b4( 8 )
  dut.ld_is_mmio     @= b1( 0 )

#-------------------------------------------------------------------------
# Functional Tests
#-------------------------------------------------------------------------

def test_store_queue_stlf_override_and_partial_block():
  width = 5
  dut   = StoreQueue( width=width, sq_size=8, rob_size=32 )
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # Dispatch 2 stores: SQ0 (ROB1, 4B) and SQ1 (ROB3, 8B)
  _clear_inputs( dut, width )
  dut.disp_en[ 0 ]       @= b1( 1 )
  dut.disp_is_store[ 0 ] @= b1( 1 )
  dut.disp_rob[ 0 ]      @= b5( 1 )
  dut.disp_size[ 0 ]     @= b4( 4 )

  dut.disp_en[ 1 ]       @= b1( 1 )
  dut.disp_is_store[ 1 ] @= b1( 1 )
  dut.disp_rob[ 1 ]      @= b5( 3 )
  dut.disp_size[ 1 ]     @= b4( 8 )
  dut.sim_tick()

  assert int( dut.cnt ) == 2

  # Before AGU resolution: has_unr_st=1, oldest_unr_st_age=1
  _clear_inputs( dut, width )
  dut.sim_eval_combinational()
  assert int( dut.has_unr_st ) == 1
  assert int( dut.oldest_unr_st_age ) == 1

  # Resolve SQ0 (ROB1) at 0x80001004 (4B, upper word of doubleword)
  dut.agu_fill_en    @= b1( 1 )
  dut.agu_fill_idx   @= b3( 0 )
  dut.agu_fill_vaddr @= b64( 0x80001004 )
  dut.agu_fill_paddr @= b64( 0x80001004 )
  dut.agu_fill_data  @= b64( 0xAAAA5555 )
  dut.sim_tick()

  # Load at ROB2 (between SQ0 and SQ1) for 8B @ 0x80001000 -> partial block
  _clear_inputs( dut, width )
  dut.ld_query_en @= b1( 1 )
  dut.ld_rob      @= b5( 2 )
  dut.ld_paddr    @= b64( 0x80001000 )
  dut.ld_size     @= b4( 8 )
  dut.sim_eval_combinational()
  assert int( dut.ld_sq_block ) == 1
  assert int( dut.ld_sq_fwd_hit ) == 0

  # Resolve SQ1 (ROB3) at 0x80001000 (8B full overwrite)
  dut.agu_fill_en    @= b1( 1 )
  dut.agu_fill_idx   @= b3( 1 )
  dut.agu_fill_vaddr @= b64( 0x80001000 )
  dut.agu_fill_paddr @= b64( 0x80001000 )
  dut.agu_fill_data  @= b64( 0x1122334455667788 )
  dut.sim_tick()

  # Load at ROB4 for 8B @ 0x80001000 -> SQ1 overrides SQ0 partial overlap!
  _clear_inputs( dut, width )
  dut.ld_query_en @= b1( 1 )
  dut.ld_rob      @= b5( 4 )
  dut.ld_paddr    @= b64( 0x80001000 )
  dut.ld_size     @= b4( 8 )
  dut.sim_eval_combinational()
  assert int( dut.has_unr_st ) == 0
  assert int( dut.ld_sq_block ) == 0
  assert int( dut.ld_sq_fwd_hit ) == 1
  assert int( dut.ld_sq_fwd_raw ) == 0x1122334455667788

  # Same load marked MMIO -> must block, never forward
  dut.ld_is_mmio @= b1( 1 )
  dut.sim_eval_combinational()
  assert int( dut.ld_sq_block ) == 1
  assert int( dut.ld_sq_fwd_hit ) == 0

  # Partial branch squash at ROB2 -> pops SQ1 (ROB3), keeps SQ0 (ROB1)
  _clear_inputs( dut, width )
  dut.squash_en  @= b1( 1 )
  dut.squash_rob @= b5( 2 )
  dut.sim_tick()

  assert int( dut.cnt ) == 1
  assert int( dut.head ) == 0
  assert int( dut.tail ) == 1
  assert int( dut.head_paddr ) == 0x80001004

  # Pop head -> empty
  _clear_inputs( dut, width )
  dut.pop_head @= b1( 1 )
  dut.sim_tick()
  assert int( dut.cnt ) == 0
  assert int( dut.head ) == 1

def test_store_queue_zero_fallback():
  assert_zero_fallback( StoreQueue, width=5, sq_size=8, rob_size=32 )
  assert_zero_fallback( StoreQueue, width=2, sq_size=8, rob_size=32 )

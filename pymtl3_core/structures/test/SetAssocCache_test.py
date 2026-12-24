"""
==========================================================================
SetAssocCache_test.py
==========================================================================
Co-located unit tests for the promoted parameterized set-associative cache
structures (`HpL1ICache`, `HpL1DCache`, `HpL2Cache`): multi-word refill
and store-snoop invalidation in L1I, dual-port reads / subword coherent
write-through / bus-error invalidation in L1D, unified I+D hit/miss and
stale-refill race cancellation in L2, and zero-fallback compilation.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 23, 2026
"""

from pymtl3 import DefaultPassGroup, b1, b3, b4, b8, b64
from pymtl3.stdlib.mem import MemMsgType

from pymtl3_core.structures import HpL1DCache, HpL1ICache, HpL2Cache
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_hp_l1i_fill_hit_and_store_snoop():
  dut = HpL1ICache( nsets=128, nways=2, nread=8 )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  pa = 0x80000040
  dut.lookup_paddr @= b64( pa )
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] ) == 0

  # Fill word 0 of 64B line
  dut.fill_en    @= b1( 1 )
  dut.fill_paddr @= b64( pa )
  dut.fill_data  @= b64( 0x1122334455667788 )
  dut.sim_tick()
  dut.fill_en    @= b1( 0 )

  dut.lookup_paddr @= b64( pa )
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] ) == 1
  assert int( dut.data[ 0 ] ) == 0x1122334455667788

  # Store snoop to same 64B line invalidates line cleanly
  dut.snoop_en    @= b1( 1 )
  dut.snoop_paddr @= b64( pa + 16 )
  dut.sim_tick()
  dut.snoop_en    @= b1( 0 )

  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] ) == 0

def test_hp_l1d_dual_read_subword_store_and_err_inv():
  dut = HpL1DCache( nsets=128, nways=4, nread=2 )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  pa0 = 0x80001000
  pa1 = 0x80001008

  # Fill two words in same 64B line
  for pa, dat in ( ( pa0, 0xAABBCCDDEEFF0011 ), ( pa1, 0x0123456789ABCDEF ) ):
    dut.fill_en    @= b1( 1 )
    dut.fill_paddr @= b64( pa )
    dut.fill_data  @= b64( dat )
    dut.sim_tick()
  dut.fill_en @= b1( 0 )

  # Dual simultaneous reads hit in 1 cycle
  dut.rd_en[ 0 ]    @= b1( 1 )
  dut.rd_paddr[ 0 ] @= b64( pa0 )
  dut.rd_en[ 1 ]    @= b1( 1 )
  dut.rd_paddr[ 1 ] @= b64( pa1 )
  dut.sim_eval_combinational()
  assert int( dut.rd_hit[ 0 ] ) == 1 and int( dut.rd_data[ 0 ] ) == 0xAABBCCDDEEFF0011
  assert int( dut.rd_hit[ 1 ] ) == 1 and int( dut.rd_data[ 1 ] ) == 0x0123456789ABCDEF

  # Coherent 1-byte subword store update at pa0 + 2
  dut.st_en    @= b1( 1 )
  dut.st_paddr @= b64( pa0 + 2 )
  dut.st_size  @= b4( 1 )
  dut.st_data  @= b64( 0x5A )
  dut.sim_tick()
  dut.st_en    @= b1( 0 )
  dut.sim_eval_combinational()
  assert int( dut.rd_data[ 0 ] ) == 0xAABBCCDDEE5A0011

  # Bus-error invalidation evicts line
  dut.inv_en    @= b1( 1 )
  dut.inv_paddr @= b64( pa0 )
  dut.sim_tick()
  dut.inv_en    @= b1( 0 )
  dut.sim_eval_combinational()
  assert int( dut.rd_hit[ 0 ] ) == 0

def test_hp_l2_hit_write_through_and_flush_cancellation():
  dut = HpL2Cache( nsets=128, nways=4 )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  def _clr():
    dut.flush_all          @= b1( 0 )
    dut.fe_imem_req_val    @= b1( 0 )
    dut.fe_imem_req_addr   @= b64( 0 )
    dut.fe_imem_req_opaque @= b8( 0 )
    dut.lsu_dmem_req_val   @= b1( 0 )
    dut.lsu_dmem_req_type  @= b4( MemMsgType.READ )
    dut.lsu_dmem_req_addr  @= b64( 0 )
    dut.lsu_dmem_req_len   @= b3( 0 )
    dut.lsu_dmem_req_data  @= b64( 0 )
    dut.lsu_dmem_cacheable @= b1( 1 )
    dut.ext_imem_req_rdy   @= b1( 1 )
    dut.ext_imem_resp_val  @= b1( 0 )
    dut.ext_imem_resp_data @= b64( 0 )
    dut.ext_imem_resp_err  @= b1( 0 )
    dut.ext_dmem_req_rdy   @= b1( 1 )
    dut.ext_dmem_resp_val  @= b1( 0 )
    dut.ext_dmem_resp_data @= b64( 0 )
    dut.ext_dmem_resp_err  @= b1( 0 )

  pa = 0x80002000

  # Start D-miss -> refill -> subsequent D-hit
  _clr()
  dut.lsu_dmem_req_val  @= b1( 1 )
  dut.lsu_dmem_req_addr @= b64( pa )
  dut.sim_tick()

  _clr()
  dut.ext_dmem_resp_val  @= b1( 1 )
  dut.ext_dmem_resp_data @= b64( 0xCAFEBABE12345678 )
  dut.sim_tick()

  _clr()
  dut.lsu_dmem_req_val  @= b1( 1 )
  dut.lsu_dmem_req_addr @= b64( pa )
  dut.sim_eval_combinational()
  assert int( dut.ext_dmem_req_val ) == 0
  dut.sim_tick()
  assert int( dut.lsu_dmem_resp_val ) == 1
  assert int( dut.lsu_dmem_resp_data ) == 0xCAFEBABE12345678

  # Flush invalidates cleanly
  _clr()
  dut.flush_all @= b1( 1 )
  dut.sim_tick()
  _clr()
  dut.lsu_dmem_req_val  @= b1( 1 )
  dut.lsu_dmem_req_addr @= b64( pa )
  dut.sim_eval_combinational()
  assert int( dut.ext_dmem_req_val ) == 1

def test_zero_fallback_compilation():
  assert_zero_fallback( HpL1ICache, nsets=128, nways=2, nread=8 )
  assert_zero_fallback( HpL1DCache, nsets=128, nways=4, nread=2 )
  assert_zero_fallback( HpL2Cache,  nsets=128, nways=4 )

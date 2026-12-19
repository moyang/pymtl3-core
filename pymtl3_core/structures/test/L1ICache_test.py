"""
==========================================================================
L1ICache_test.py
==========================================================================
Co-located unit tests for `L1ICache`: scalar 512 B and 4-word 1 KiB
lookup, same-cycle fill bypass, 4 KiB page-boundary truncation, coherent
store-snoop invalidation, `flush_all`, and zero-fallback compilation.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.structures.L1ICache import L1ICache
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

def _mk_ic( nlines=64, nread=1 ):
  dut = L1ICache( nlines=nlines, nread=nread )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()
  return dut

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_scalar_fill_bypass_snoop_and_flush():
  dut  = _mk_ic( nlines=64, nread=1 )
  addr = 0x0000000080000200
  word = 0xDEADBEEF12345678

  # Miss before fill, but same-cycle bypass sees fill_data on byp_*
  dut.lookup_paddr @= addr
  dut.fill_en      @= 1
  dut.fill_paddr   @= addr
  dut.fill_data    @= word
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] )      == 0
  assert int( dut.byp_hit[ 0 ] )  == 1
  assert int( dut.byp_data[ 0 ] ) == word

  dut.sim_tick()
  dut.fill_en @= 0
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] )  == 1
  assert int( dut.data[ 0 ] ) == word

  # Snoop to different tag with same index does NOT invalidate
  dut.snoop_en    @= 1
  dut.snoop_paddr @= addr + 0x200
  dut.sim_tick()
  dut.snoop_en    @= 0
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] ) == 1

  # Snoop to matching address invalidates coherently
  dut.snoop_en    @= 1
  dut.snoop_paddr @= addr + 4  # within same 8-byte line
  dut.sim_tick()
  dut.snoop_en    @= 0
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] ) == 0

  # Refill and verify flush_all clears cache
  dut.fill_en    @= 1
  dut.fill_paddr @= addr
  dut.fill_data  @= word
  dut.sim_tick()
  dut.fill_en    @= 0
  assert int( dut.hit[ 0 ] ) == 1

  dut.flush_all @= 1
  dut.sim_tick()
  dut.flush_all @= 0
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] ) == 0

def test_multiword_1k_and_page_boundary():
  dut  = _mk_ic( nlines=128, nread=4 )
  base = 0x80000FF0  # 16 bytes before 4 KiB page boundary 0x80001000

  # Fill 4 consecutive lines across the page boundary (0xFF0..0x1008)
  for k in range( 4 ):
    dut.fill_en    @= 1
    dut.fill_paddr @= base + 8 * k
    dut.fill_data  @= 0xAA00 + k
    dut.sim_tick()
  dut.fill_en @= 0

  # Lookup at 0x80000FF0: lanes 0 & 1 (0xFF0, 0xFF8) hit; lanes 2 & 3
  # cross the 4 KiB boundary so must report hit=0!
  dut.lookup_paddr @= base
  dut.sim_eval_combinational()
  assert [ int( dut.hit[ k ] ) for k in range( 4 ) ] == [ 1, 1, 0, 0 ]
  assert int( dut.data[ 0 ] ) == 0xAA00
  assert int( dut.data[ 1 ] ) == 0xAA01

  # Tag-0 lookup (0x200) exercises post-snoop fill bypass regression
  dut.lookup_paddr @= 0x200
  dut.fill_en      @= 1
  dut.fill_paddr   @= 0x200
  dut.fill_data    @= 0x55551234
  dut.sim_eval_combinational()
  assert int( dut.hit[ 0 ] )      == 0
  assert int( dut.byp_hit[ 0 ] )  == 1
  assert int( dut.byp_data[ 0 ] ) == 0x55551234

def test_zero_fallback_compilation():
  assert_zero_fallback( L1ICache, nlines=64,  nread=1 )
  assert_zero_fallback( L1ICache, nlines=128, nread=4 )

"""
==========================================================================
FetchQueue_test.py
==========================================================================
Unit tests for `FetchQueue` (refill, partial compaction, simultaneous
drain+refill, flush priority, and zero-fallback compilation).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from pymtl3_core.structures.FetchQueue import FetchQueue
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helper
#-------------------------------------------------------------------------

def _clear_inputs( dut, width ):
  dut.flush       @= b1( 0 )
  dut.consume_cnt @= b4( 0 )
  dut.refill_en   @= b1( 0 )
  dut.refill_cnt  @= b4( 0 )
  for k in range( width ):
    dut.refill_pc[ k ]          @= b64( 0 )
    dut.refill_raw[ k ]         @= b32( 0 )
    dut.refill_pred_taken[ k ]  @= b1( 0 )
    dut.refill_pred_target[ k ] @= b64( 0 )
    dut.refill_ghr[ k ]         @= b6( 0 )
    dut.refill_ras_sp[ k ]      @= b3( 0 )
    dut.refill_exc[ k ]         @= b1( 0 )
    dut.refill_exc_cause[ k ]   @= b6( 0 )
    dut.refill_exc_tval[ k ]    @= b64( 0 )

#-------------------------------------------------------------------------
# Functional Tests
#-------------------------------------------------------------------------

def test_fetch_queue_refill_compact_and_flush():
  width = 5
  dut   = FetchQueue( width=width )
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  assert int( dut.cnt ) == 0

  # Refill 4 entries
  _clear_inputs( dut, width )
  dut.refill_en  @= b1( 1 )
  dut.refill_cnt @= b4( 4 )
  for k in range( 4 ):
    dut.refill_pc[ k ]          @= b64( 0x80000000 + 4 * k )
    dut.refill_raw[ k ]         @= b32( 0x00000013 + ( k << 7 ) )
    dut.refill_pred_taken[ k ]  @= b1( 1 if k == 3 else 0 )
    tgt = 0x80000100 if k == 3 else 0x80000004 + 4 * k
    dut.refill_pred_target[ k ] @= b64( tgt )
    dut.refill_ghr[ k ]         @= b6( k + 1 )
    dut.refill_ras_sp[ k ]      @= b3( k )
  dut.sim_tick()

  assert int( dut.cnt ) == 4
  for k in range( 4 ):
    assert int( dut.pc[ k ] ) == 0x80000000 + 4 * k
    assert int( dut.ghr[ k ] ) == k + 1

  # Partial dispatch: consume 2 entries -> remaining 2 shift to lanes 0..1
  _clear_inputs( dut, width )
  dut.consume_cnt @= b4( 2 )
  dut.sim_tick()

  assert int( dut.cnt ) == 2
  assert int( dut.pc[ 0 ] ) == 0x80000008
  assert int( dut.pc[ 1 ] ) == 0x8000000C
  assert int( dut.pred_taken[ 1 ] ) == 1
  assert int( dut.pred_target[ 1 ] ) == 0x80000100
  assert int( dut.ghr[ 0 ] ) == 3
  assert int( dut.ras_sp[ 1 ] ) == 3

  # Simultaneous drain + refill on the same cycle (refill beats consume)
  _clear_inputs( dut, width )
  dut.consume_cnt           @= b4( 2 )
  dut.refill_en             @= b1( 1 )
  dut.refill_cnt            @= b4( 1 )
  dut.refill_pc[ 0 ]        @= b64( 0x80000100 )
  dut.refill_exc[ 0 ]       @= b1( 1 )
  dut.refill_exc_cause[ 0 ] @= b6( 12 )
  dut.refill_exc_tval[ 0 ]  @= b64( 0x80000100 )
  dut.sim_tick()

  assert int( dut.cnt ) == 1
  assert int( dut.pc[ 0 ] ) == 0x80000100
  assert int( dut.exc[ 0 ] ) == 1
  assert int( dut.exc_cause[ 0 ] ) == 12
  assert int( dut.exc_tval[ 0 ] ) == 0x80000100

  # Flush beats refill
  _clear_inputs( dut, width )
  dut.flush      @= b1( 1 )
  dut.refill_en  @= b1( 1 )
  dut.refill_cnt @= b4( 3 )
  dut.sim_tick()

  assert int( dut.cnt ) == 0

def test_fetch_queue_zero_fallback():
  assert_zero_fallback( FetchQueue, width=5 )
  assert_zero_fallback( FetchQueue, width=2 )

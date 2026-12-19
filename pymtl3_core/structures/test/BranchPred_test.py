"""
==========================================================================
BranchPred_test.py
==========================================================================
Co-located unit tests for `BranchPred`: BTB allocation, 2-bit GShare BHT
saturation, RAS call/return prediction, mispredict GHR/RAS recovery,
multi-lane superscalar bundle prediction stopping on first taken branch,
and zero-fallback compilation.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import BTB_CALL, BTB_COND, BTB_JMP, BTB_RET
from pymtl3_core.structures.BranchPred import BranchPred
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

def _mk_bp( npred=1, nupd=1 ):
  dut = BranchPred( npred=npred, nupd=nupd )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()
  return dut

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_btb_and_gshare_training():
  dut = _mk_bp( npred=1, nupd=1 )
  pc  = 0x80000100
  tgt = 0x80000080

  # Initially BTB miss -> predicted not-taken, target = pc + 4
  dut.pred_valid[ 0 ] @= 1
  dut.pred_pc[ 0 ]    @= pc
  dut.pred_ilen[ 0 ]  @= 4
  dut.sim_eval_combinational()
  assert int( dut.pred_hit[ 0 ] )   == 0
  assert int( dut.pred_taken[ 0 ] ) == 0
  assert int( dut.pred_target[ 0 ] ) == pc + 4

  # Train taken conditional branch once (BHT 1 -> 2, weakly taken)
  dut.upd_en[ 0 ]      @= 1
  dut.upd_pc[ 0 ]      @= pc
  dut.upd_is_br[ 0 ]   @= 1
  dut.upd_taken[ 0 ]   @= 1
  dut.upd_target[ 0 ]  @= tgt
  dut.upd_br_type[ 0 ] @= BTB_COND
  dut.upd_ghr[ 0 ]     @= 0
  dut.sim_tick()
  dut.upd_en[ 0 ]      @= 0

  # Lookup with ghr=0 -> hit & predicted taken to tgt
  dut.sim_eval_combinational()
  assert int( dut.pred_hit[ 0 ] )    == 1
  assert int( dut.pred_taken[ 0 ] )  == 1
  assert int( dut.pred_target[ 0 ] ) == tgt

  # Speculative commit shifts GHR (0 -> 1)
  dut.spec_en @= 1
  dut.sim_tick()
  dut.spec_en @= 0
  assert int( dut.ghr_out ) == 1

def test_ras_call_return_and_mispred_restore():
  dut     = _mk_bp( npred=1, nupd=1 )
  call_pc = 0x80000200
  fn_pc   = 0x80000400
  ret_pc  = 0x80000420

  # Train CALL and RET in BTB
  dut.upd_en[ 0 ]      @= 1
  dut.upd_pc[ 0 ]      @= call_pc
  dut.upd_is_br[ 0 ]   @= 0
  dut.upd_taken[ 0 ]   @= 1
  dut.upd_target[ 0 ]  @= fn_pc
  dut.upd_br_type[ 0 ] @= BTB_CALL
  dut.sim_tick()

  dut.upd_pc[ 0 ]      @= ret_pc
  dut.upd_target[ 0 ]  @= call_pc + 4
  dut.upd_br_type[ 0 ] @= BTB_RET
  dut.sim_tick()
  dut.upd_en[ 0 ]      @= 0

  # Predict CALL -> pushes call_pc + 4 onto RAS, ras_sp 0 -> 1
  dut.pred_valid[ 0 ] @= 1
  dut.pred_pc[ 0 ]    @= call_pc
  dut.pred_ilen[ 0 ]  @= 4
  dut.spec_en         @= 1
  dut.sim_eval_combinational()
  assert int( dut.pred_taken[ 0 ] )  == 1
  assert int( dut.pred_target[ 0 ] ) == fn_pc
  dut.sim_tick()
  assert int( dut.ras_sp_out ) == 1

  # Predict RET -> pops call_pc + 4 from RAS, ras_sp 1 -> 0
  dut.pred_pc[ 0 ]   @= ret_pc
  dut.pred_ilen[ 0 ] @= 2
  dut.sim_eval_combinational()
  assert int( dut.pred_taken[ 0 ] )  == 1
  assert int( dut.pred_target[ 0 ] ) == call_pc + 4
  dut.sim_tick()
  dut.spec_en @= 0
  assert int( dut.ras_sp_out ) == 0

  # Mispredict restore beats spec_en and restores exact GHR + RAS
  dut.restore_en      @= 1
  dut.restore_is_br   @= 1
  dut.restore_taken   @= 1
  dut.restore_br_type @= BTB_CALL
  dut.restore_ghr     @= 0b010101
  dut.restore_ras_sp  @= 2
  dut.restore_link    @= 0x80000998
  dut.sim_tick()
  dut.restore_en      @= 0
  assert int( dut.ghr_out )    == 0b101011
  assert int( dut.ras_sp_out ) == 3

def test_superscalar_bundle_stops_at_taken():
  dut = _mk_bp( npred=4, nupd=2 )
  # Train lane 1 (0x104) as unconditional jump to 0x300
  dut.upd_en[ 0 ]      @= 1
  dut.upd_pc[ 0 ]      @= 0x104
  dut.upd_is_br[ 0 ]   @= 0
  dut.upd_taken[ 0 ]   @= 1
  dut.upd_target[ 0 ]  @= 0x300
  dut.upd_br_type[ 0 ] @= BTB_JMP
  dut.sim_tick()
  dut.upd_en[ 0 ]      @= 0

  for k in range( 4 ):
    dut.pred_valid[ k ] @= 1
    dut.pred_pc[ k ]    @= 0x100 + 4 * k
    dut.pred_ilen[ k ]  @= 4
  dut.sim_eval_combinational()
  assert int( dut.pred_cnt )     == 2
  assert int( dut.pred_next_pc ) == 0x300

def test_zero_fallback_compilation():
  assert_zero_fallback( BranchPred, npred=1, nupd=1 )
  assert_zero_fallback( BranchPred, npred=5, nupd=5 )

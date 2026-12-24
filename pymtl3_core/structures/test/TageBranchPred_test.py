"""
==========================================================================
TageBranchPred_test.py
==========================================================================
Co-located unit tests for the promoted `TageBranchPred` structure:
2-way BTB + `is_indirect` gating against 4 MiB-aliased `iBTB`, 4-table
geometric TAGE `T1-T3` allocation, multi-commit 16-entry Hardware Loop
Predictor, 16-entry RAS recovery, and zero-fallback compilation.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 23, 2026
"""

from pymtl3 import DefaultPassGroup, b1, b2, b12, b24, b64

from pymtl3_core.isa import BTB_CALL, BTB_COND, BTB_JMP, BTB_RET
from pymtl3_core.structures import TageBranchPred
from pymtl3_core.test_utils import assert_zero_fallback

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

def _mk_tage( npred=10, nupd=10 ):
  dut = TageBranchPred( npred=npred, nupd=nupd )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()
  return dut

def _clear_upd( dut, nupd=10 ):
  dut.spec_en    @= b1( 0 )
  dut.restore_en @= b1( 0 )
  for k in range( nupd ):
    dut.upd_en[ k ]      @= b1( 0 )
    dut.upd_pc[ k ]      @= b64( 0 )
    dut.upd_is_br[ k ]   @= b1( 0 )
    dut.upd_is_jalr[ k ] @= b1( 0 )
    dut.upd_taken[ k ]   @= b1( 0 )
    dut.upd_target[ k ]  @= b64( 0 )
    dut.upd_br_type[ k ] @= b2( 0 )
    dut.upd_ghr[ k ]     @= b24( 0 )
    dut.upd_meta[ k ]    @= b12( 0 )
    dut.upd_mispred[ k ] @= b1( 0 )

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_tage_allocation_loop_multicommit_and_btb_indirect():
  dut = _mk_tage( npred=10, nupd=10 )

  # 1. TAGE T1 allocation on misprediction from provider T0 (prov_id == 0)
  _clear_upd( dut )
  br_pc = 0x80000100
  dut.upd_en[ 0 ]      @= b1( 1 )
  dut.upd_pc[ 0 ]      @= b64( br_pc )
  dut.upd_is_br[ 0 ]   @= b1( 1 )
  dut.upd_taken[ 0 ]   @= b1( 1 )
  dut.upd_target[ 0 ]  @= b64( 0x80000140 )
  dut.upd_br_type[ 0 ] @= b2( BTB_COND )
  dut.upd_ghr[ 0 ]     @= b24( 0x5 )
  dut.upd_meta[ 0 ]    @= b12( 0 )
  dut.upd_mispred[ 0 ] @= b1( 1 )
  dut.sim_tick()
  t1_alloc = sum( 1 for x in dut.t1_tag if int( x ) != 0xFF )
  assert t1_alloc == 1

  # 2. Multi-commit tight loop (4 taken + 1 exit in a single commit cycle)
  loop_pc  = 0x80000220
  loop_tgt = 0x80000218
  lp_idx   = ( loop_pc >> 1 ) & 0xF
  for _ in range( 5 ):
    _clear_upd( dut )
    for k in range( 4 ):
      dut.upd_en[ k ]      @= b1( 1 )
      dut.upd_pc[ k ]      @= b64( loop_pc )
      dut.upd_is_br[ k ]   @= b1( 1 )
      dut.upd_taken[ k ]   @= b1( 1 )
      dut.upd_target[ k ]  @= b64( loop_tgt )
      dut.upd_br_type[ k ] @= b2( BTB_COND )
    dut.upd_en[ 4 ]      @= b1( 1 )
    dut.upd_pc[ 4 ]      @= b64( loop_pc )
    dut.upd_is_br[ 4 ]   @= b1( 1 )
    dut.upd_taken[ 4 ]   @= b1( 0 )
    dut.upd_target[ 4 ]  @= b64( loop_pc + 4 )
    dut.upd_br_type[ 4 ] @= b2( BTB_COND )
    dut.sim_tick()
  assert int( dut.lp_past[ lp_idx ] ) == 4
  assert int( dut.lp_conf[ lp_idx ] ) >= 3

  # 3. BTB is_indirect gates iBTB lookup on 4 MiB-aliased direct JAL
  pc_ind = 0x80000300
  pc_dir = pc_ind + 0x00400000
  t_ind  = 0x80001110
  t_dir  = 0x80402220
  _clear_upd( dut )
  dut.upd_en[ 0 ]      @= b1( 1 )
  dut.upd_pc[ 0 ]      @= b64( pc_ind )
  dut.upd_is_jalr[ 0 ] @= b1( 1 )
  dut.upd_taken[ 0 ]   @= b1( 1 )
  dut.upd_target[ 0 ]  @= b64( t_ind )
  dut.upd_br_type[ 0 ] @= b2( BTB_JMP )

  dut.upd_en[ 1 ]      @= b1( 1 )
  dut.upd_pc[ 1 ]      @= b64( pc_dir )
  dut.upd_is_jalr[ 1 ] @= b1( 0 )
  dut.upd_taken[ 1 ]   @= b1( 1 )
  dut.upd_target[ 1 ]  @= b64( t_dir )
  dut.upd_br_type[ 1 ] @= b2( BTB_JMP )
  dut.sim_tick()

  _clear_upd( dut )
  dut.pred_valid[ 0 ] @= b1( 1 )
  dut.pred_pc[ 0 ]    @= b64( pc_dir )
  dut.pred_ilen[ 0 ]  @= b64( 4 )
  dut.sim_eval_combinational()
  assert int( dut.pred_hit[ 0 ] ) == 1
  assert int( dut.pred_target[ 0 ] ) == t_dir

  # 4. RAS call/return check
  call_pc = 0x80000400
  ret_pc  = 0x80000500
  _clear_upd( dut )
  dut.upd_en[ 0 ]      @= b1( 1 )
  dut.upd_pc[ 0 ]      @= b64( call_pc )
  dut.upd_taken[ 0 ]   @= b1( 1 )
  dut.upd_target[ 0 ]  @= b64( ret_pc )
  dut.upd_br_type[ 0 ] @= b2( BTB_CALL )
  dut.upd_en[ 1 ]      @= b1( 1 )
  dut.upd_pc[ 1 ]      @= b64( ret_pc )
  dut.upd_taken[ 1 ]   @= b1( 1 )
  dut.upd_target[ 1 ]  @= b64( call_pc + 4 )
  dut.upd_br_type[ 1 ] @= b2( BTB_RET )
  dut.sim_tick()

  _clear_upd( dut )
  dut.pred_valid[ 0 ] @= b1( 1 )
  dut.pred_pc[ 0 ]    @= b64( call_pc )
  dut.pred_ilen[ 0 ]  @= b64( 4 )
  dut.spec_en         @= b1( 1 )
  dut.sim_tick()
  assert int( dut.ras_sp_out ) == 1

  dut.pred_pc[ 0 ]   @= b64( ret_pc )
  dut.pred_ilen[ 0 ] @= b64( 2 )
  dut.sim_eval_combinational()
  assert int( dut.pred_target[ 0 ] ) == call_pc + 4

def test_zero_fallback_compilation():
  assert_zero_fallback( TageBranchPred, npred=10, nupd=10 )

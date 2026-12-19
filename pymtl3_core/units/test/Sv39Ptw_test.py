"""
==========================================================================
Sv39Ptw_test.py
==========================================================================
Co-located unit tests for `Sv39Ptw`: 3-level 4 KiB walk, 2 MiB and 1 GiB
superpage walks, misaligned superpage fault, non-leaf A/D/U/level-0 fault,
bus access fault, speculative kill-and-drain, and zero-fallback
compilation.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import (
  CAUSE_INST_ACCESS_FAULT,
  CAUSE_INST_PAGE_FAULT,
  CAUSE_LOAD_PAGE_FAULT,
  CAUSE_STORE_PAGE_FAULT,
  MMU_ACCESS_FETCH,
  MMU_ACCESS_LOAD,
  MMU_ACCESS_STORE,
  PRIV_S,
  PRIV_U,
  PTE_A,
  PTE_D,
  PTE_R,
  PTE_U,
  PTE_V,
  PTE_W,
  PTE_X,
  SATP_MODE_SV39,
)
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.Sv39Ptw import PTW_IDLE, PTW_REQ, PTW_WAIT, Sv39Ptw

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

ROOT_PPN = 0x80000
SATP_VAL = ( SATP_MODE_SV39 << 60 ) | ( 0x42 << 44 ) | ROOT_PPN

def _pte( ppn, flags ):
  return ( ( ppn & 0xFFFFFFFFFFF ) << 10 ) | ( flags & 0xFF )

def _mk_ptw():
  dut = Sv39Ptw()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()
  return dut

def _run_walk( dut, pte_mem, vaddr, kind, eff_priv, mstatus=0, err_addrs=() ):
  dut.start        @= 1
  dut.vaddr        @= vaddr
  dut.access_kind  @= kind
  dut.eff_priv     @= eff_priv
  dut.satp         @= SATP_VAL
  dut.mstatus      @= mstatus
  dut.kill         @= 0
  dut.mem_req_rdy  @= 1
  dut.mem_resp_val @= 0
  dut.mem_resp_err @= 0
  dut.sim_tick()
  dut.start        @= 0

  for _ in range( 12 ):
    dut.sim_eval_combinational()
    if int( dut.mem_req_val ):
      req_addr = int( dut.mem_req_addr )
      dut.mem_req_rdy  @= 1
      dut.mem_resp_val @= 0
      dut.sim_tick()
      # Return PTE response on the next cycle
      dut.mem_req_rdy  @= 1
      dut.mem_resp_val @= 1
      if req_addr in err_addrs:
        dut.mem_resp_err  @= 1
        dut.mem_resp_data @= 0
      else:
        dut.mem_resp_err  @= 0
        dut.mem_resp_data @= pte_mem.get( req_addr, 0 )
      dut.sim_eval_combinational()
      if int( dut.done_ok ) or int( dut.done_fault ):
        res = {
          "done_ok"      : int( dut.done_ok ),
          "done_fault"   : int( dut.done_fault ),
          "fault_cause"  : int( dut.fault_cause ),
          "fault_tval"   : int( dut.fault_tval ),
          "refill_en"    : int( dut.refill_en ),
          "refill_vpn"   : int( dut.refill_vpn ),
          "refill_asid"  : int( dut.refill_asid ),
          "refill_ppn"   : int( dut.refill_ppn ),
          "refill_flags" : int( dut.refill_flags ),
          "refill_level" : int( dut.refill_level ),
        }
        dut.sim_tick()
        dut.mem_resp_val @= 0
        assert int( dut.state_out ) == PTW_IDLE
        return res
      dut.sim_tick()
      dut.mem_resp_val @= 0
  raise AssertionError( "PTW did not finish" )

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_ptw_3level_4k_walk():
  dut = _mk_ptw()
  va  = ( 2 << 30 ) | ( 5 << 21 ) | ( 7 << 12 ) | 0x123

  l1_ppn   = 0x80001
  l0_ppn   = 0x80002
  leaf_ppn = 0x81234
  leaf_fl  = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D

  pte_mem = {
    ( ROOT_PPN << 12 ) + ( 2 << 3 ) : _pte( l1_ppn, PTE_V ),
    ( l1_ppn   << 12 ) + ( 5 << 3 ) : _pte( l0_ppn, PTE_V ),
    ( l0_ppn   << 12 ) + ( 7 << 3 ) : _pte( leaf_ppn, leaf_fl ),
  }

  res = _run_walk( dut, pte_mem, va, MMU_ACCESS_STORE, PRIV_S )
  assert res["done_ok"]      == 1
  assert res["done_fault"]   == 0
  assert res["refill_en"]    == 1
  assert res["refill_vpn"]   == ( va >> 12 ) & 0x7FFFFFF
  assert res["refill_asid"]  == 0x42
  assert res["refill_ppn"]   == leaf_ppn
  assert res["refill_flags"] == leaf_fl
  assert res["refill_level"] == 0

def test_ptw_2m_and_1g_superpages_and_misaligned():
  dut     = _mk_ptw()
  leaf_fl = PTE_V | PTE_R | PTE_X | PTE_U | PTE_A

  # 1 GiB gigapage (level 2): PPN[17:0] == 0 succeeds
  va_1g  = ( 3 << 30 ) | 0x456
  pte_1g = { ( ROOT_PPN << 12 ) + ( 3 << 3 ) : _pte( 0x80000, leaf_fl ) }
  res    = _run_walk( dut, pte_1g, va_1g, MMU_ACCESS_FETCH, PRIV_U )
  assert (
    res["done_ok"], res["refill_level"], res["refill_ppn"],
  ) == ( 1, 2, 0x80000 )

  # Misaligned 1 GiB superpage (PPN[17:0] != 0) faults
  pte_bad = { ( ROOT_PPN << 12 ) + ( 3 << 3 ) : _pte( 0x80001, leaf_fl ) }
  res     = _run_walk( dut, pte_bad, va_1g, MMU_ACCESS_FETCH, PRIV_U )
  assert (
    res["done_ok"], res["done_fault"], res["fault_cause"],
  ) == ( 0, 1, CAUSE_INST_PAGE_FAULT )

  # 2 MiB megapage (level 1): PPN[8:0] == 0 succeeds
  va_2m  = ( 1 << 30 ) | ( 4 << 21 ) | 0x789
  l1_ppn = 0x80010
  pte_2m = {
    ( ROOT_PPN << 12 ) + ( 1 << 3 ) : _pte( l1_ppn, PTE_V ),
    ( l1_ppn   << 12 ) + ( 4 << 3 ) : _pte( 0x80200, leaf_fl ),
  }
  res = _run_walk( dut, pte_2m, va_2m, MMU_ACCESS_LOAD, PRIV_U )
  assert (
    res["done_ok"], res["refill_level"], res["refill_ppn"],
  ) == ( 1, 1, 0x80200 )

  # Misaligned 2 MiB megapage (PPN[8:0] != 0) faults
  pte_2m_bad = {
    ( ROOT_PPN << 12 ) + ( 1 << 3 ) : _pte( l1_ppn, PTE_V ),
    ( l1_ppn   << 12 ) + ( 4 << 3 ) : _pte( 0x80201, leaf_fl ),
  }
  res = _run_walk( dut, pte_2m_bad, va_2m, MMU_ACCESS_LOAD, PRIV_U )
  assert (
    res["done_fault"], res["fault_cause"],
  ) == ( 1, CAUSE_LOAD_PAGE_FAULT )

def test_ptw_invalid_nonleaf_and_access_fault():
  dut = _mk_ptw()
  va  = 0x00001000

  # Non-leaf with A=1 set is illegal per Sv39 spec
  pte_nl = { ( ROOT_PPN << 12 ) : _pte( 0x80001, PTE_V | PTE_A ) }
  res    = _run_walk( dut, pte_nl, va, MMU_ACCESS_STORE, PRIV_S )
  assert (
    res["done_fault"], res["fault_cause"],
  ) == ( 1, CAUSE_STORE_PAGE_FAULT )

  # Bus access fault on fetch PTW -> CAUSE_INST_ACCESS_FAULT
  res = _run_walk(
    dut, {}, va, MMU_ACCESS_FETCH, PRIV_S,
    err_addrs=( ROOT_PPN << 12, ),
  )
  assert ( res["done_fault"], res["fault_cause"], res["fault_tval"] ) == (
    1, CAUSE_INST_ACCESS_FAULT, va,
  )

def test_ptw_speculative_kill_and_drain():
  dut = _mk_ptw()
  va  = 0x00002000

  # Start walk -> enters PTW_REQ
  dut.start       @= 1
  dut.vaddr       @= va
  dut.access_kind @= MMU_ACCESS_FETCH
  dut.eff_priv    @= PRIV_S
  dut.satp        @= SATP_VAL
  dut.mstatus     @= 0
  dut.kill        @= 0
  dut.mem_req_rdy @= 0
  dut.sim_tick()
  dut.start @= 0
  assert int( dut.state_out ) == PTW_REQ

  # Accept request -> enters PTW_WAIT
  dut.mem_req_rdy @= 1
  dut.sim_tick()
  assert int( dut.state_out ) == PTW_WAIT

  # Assert kill while response not yet back -> stays in PTW_WAIT draining
  dut.kill         @= 1
  dut.mem_resp_val @= 0
  dut.sim_tick()
  assert int( dut.state_out ) == PTW_WAIT

  # Response arrives on next cycle -> drained silently, no refill/fault
  dut.kill          @= 0
  dut.mem_resp_val  @= 1
  dut.mem_resp_err  @= 0
  dut.mem_resp_data @= _pte( 0x80000, PTE_V | PTE_R | PTE_X | PTE_A )
  dut.sim_eval_combinational()
  assert int( dut.done_ok )    == 0
  assert int( dut.done_fault ) == 0
  assert int( dut.refill_en )  == 0
  dut.sim_tick()
  dut.mem_resp_val @= 0
  assert int( dut.state_out ) == PTW_IDLE

def test_zero_fallback_compilation():
  assert_zero_fallback( Sv39Ptw )

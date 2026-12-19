"""
==========================================================================
Sv39Tlb_test.py
==========================================================================
Co-located unit tests for `Sv39Tlb`: 4 KiB direct-mapped lookup, 2 MiB
megapage and 1 GiB gigapage matching, ASID isolation, Global PTE.G
semantics, 1-cycle `flush_all`, and zero-fallback compilation.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import PTE_A, PTE_D, PTE_G, PTE_R, PTE_V, PTE_W, PTE_X
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.Sv39Tlb import Sv39Tlb

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

def _mk_tlb():
  dut = Sv39Tlb()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()
  return dut

def _refill( dut, vpn, asid, ppn, flags, level ):
  dut.refill_en    @= 1
  dut.refill_vpn   @= vpn
  dut.refill_asid  @= asid
  dut.refill_ppn   @= ppn
  dut.refill_flags @= flags
  dut.refill_level @= level
  dut.flush_all    @= 0
  dut.sim_tick()
  dut.refill_en    @= 0

def _lookup( dut, vpn, asid ):
  dut.lookup_vpn  @= vpn
  dut.lookup_asid @= asid
  dut.sim_eval_combinational()
  return (
    int( dut.hit ), int( dut.hit_ppn ),
    int( dut.hit_flags ), int( dut.hit_level ),
  )

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_tlb_4k_asid_and_global():
  dut         = _mk_tlb()
  flags_local = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
  flags_glob  = PTE_V | PTE_R | PTE_X | PTE_G | PTE_A

  _refill( dut, vpn=0x12345, asid=1, ppn=0x80010, flags=flags_local, level=0 )
  assert _lookup( dut, 0x12345, 1 )       == ( 1, 0x80010, flags_local, 0 )
  assert _lookup( dut, 0x12345, 2 )[ 0 ]  == 0

  _refill( dut, vpn=0x54321, asid=1, ppn=0x80020, flags=flags_glob, level=0 )
  assert _lookup( dut, 0x54321, 1 )  == ( 1, 0x80020, flags_glob, 0 )
  assert _lookup( dut, 0x54321, 99 ) == ( 1, 0x80020, flags_glob, 0 )

  dut.flush_all @= 1
  dut.sim_tick()
  dut.flush_all @= 0
  assert _lookup( dut, 0x12345, 1 )[ 0 ]  == 0
  assert _lookup( dut, 0x54321, 99 )[ 0 ] == 0

def test_tlb_2m_megapage_and_1g_gigapage():
  dut = _mk_tlb()
  fl  = PTE_V | PTE_R | PTE_W | PTE_X | PTE_G | PTE_A | PTE_D

  mega_vpn = 0x3F000 << 9
  _refill( dut, vpn=mega_vpn, asid=0, ppn=0x80200, flags=fl, level=1 )
  assert _lookup( dut, mega_vpn | 0x000, 0 )      == ( 1, 0x80200, fl, 1 )
  assert _lookup( dut, mega_vpn | 0x1FF, 5 )      == ( 1, 0x80200, fl, 1 )
  assert _lookup( dut, mega_vpn + ( 1 << 9 ), 0 )[ 0 ] == 0

  giga_vpn = 0x1A0 << 18
  _refill( dut, vpn=giga_vpn, asid=3, ppn=0x80000, flags=fl, level=2 )
  assert _lookup( dut, giga_vpn | 0x3FFFF, 7 )      == ( 1, 0x80000, fl, 2 )
  assert _lookup( dut, giga_vpn + ( 1 << 18 ), 7 )[ 0 ] == 0

def test_tlb_global_superpage_refill_overwrites_in_place_across_asids():
  dut      = _mk_tlb()
  fl_clean = PTE_V | PTE_R | PTE_W | PTE_G | PTE_A
  fl_dirty = PTE_V | PTE_R | PTE_W | PTE_G | PTE_A | PTE_D

  mega_vpn = 0x12000 << 9
  _refill( dut, vpn=mega_vpn, asid=1, ppn=0x80200, flags=fl_clean, level=1 )
  assert _lookup( dut, mega_vpn | 0x055, 2 ) == ( 1, 0x80200, fl_clean, 1 )

  _refill( dut, vpn=mega_vpn, asid=2, ppn=0x80200, flags=fl_dirty, level=1 )
  assert _lookup( dut, mega_vpn | 0x055, 1 )  == ( 1, 0x80200, fl_dirty, 1 )
  assert _lookup( dut, mega_vpn | 0x055, 2 )  == ( 1, 0x80200, fl_dirty, 1 )
  assert _lookup( dut, mega_vpn | 0x055, 99 ) == ( 1, 0x80200, fl_dirty, 1 )

def test_zero_fallback_compilation():
  assert_zero_fallback( Sv39Tlb )

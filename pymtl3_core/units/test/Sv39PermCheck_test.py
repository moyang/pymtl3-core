"""
==========================================================================
Sv39PermCheck_test.py
==========================================================================
Co-located unit tests for `Sv39PermCheck`: Bare/M-mode bypass, canonical
address check, U/S/SUM/MXR/A/D permission rules, 4 KiB / 2 MiB / 1 GiB
physical address assembly, TLB permission-mismatch re-walk, and
zero-fallback compilation.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import (
  MMU_ACCESS_FETCH,
  MMU_ACCESS_LOAD,
  MMU_ACCESS_STORE,
  PRIV_M,
  PRIV_S,
  PRIV_U,
  PTE_A,
  PTE_D,
  PTE_R,
  PTE_U,
  PTE_V,
  PTE_W,
  PTE_X,
  SATP_MODE_BARE,
  SATP_MODE_SV39,
)
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.Sv39PermCheck import Sv39PermCheck

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

SATP_BARE = SATP_MODE_BARE << 60
SATP_SV39 = ( SATP_MODE_SV39 << 60 ) | 0x80000

def _mk_dut():
  dut = Sv39PermCheck()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()
  return dut

def _eval(
  dut, vaddr, kind, eff_priv, satp=SATP_SV39, mstatus=0,
  hit=1, ppn=0x80010, flags=0, level=0,
):
  dut.vaddr       @= vaddr
  dut.access_kind @= kind
  dut.eff_priv    @= eff_priv
  dut.satp        @= satp
  dut.mstatus     @= mstatus
  dut.tlb_hit     @= hit
  dut.tlb_ppn     @= ppn
  dut.tlb_flags   @= flags
  dut.tlb_level   @= level
  dut.sim_eval_combinational()
  return (
    int( dut.mmu_en ), int( dut.canon_ok ), int( dut.perm_ok ),
    int( dut.paddr ), int( dut.tlb_ok ), int( dut.need_walk ),
    int( dut.fault ),
  )

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_bare_and_mmode_bypass():
  dut = _mk_dut()
  va  = 0x0000123456789ABC  # non-canonical under Sv39, fine in Bare/M-mode

  # Bare mode in S-mode bypasses translation
  mmu_en, _, _, pa, ok, walk, flt = _eval(
    dut, va, MMU_ACCESS_LOAD, PRIV_S, satp=SATP_BARE, hit=0,
  )
  assert ( mmu_en, pa, ok, walk, flt ) == ( 0, va, 1, 0, 0 )

  # Sv39 enabled in M-mode still bypasses translation
  mmu_en, _, _, pa, ok, walk, flt = _eval(
    dut, va, MMU_ACCESS_FETCH, PRIV_M, satp=SATP_SV39, hit=0,
  )
  assert ( mmu_en, pa, ok, walk, flt ) == ( 0, va, 1, 0, 0 )

def test_canonical_and_tlb_miss():
  dut = _mk_dut()

  # Non-canonical address raises immediate fault (no walk)
  mmu_en, canon, _, _, ok, walk, flt = _eval(
    dut, 0x0000004000000000, MMU_ACCESS_LOAD, PRIV_S, hit=0,
  )
  assert ( mmu_en, canon, ok, walk, flt ) == ( 1, 0, 0, 0, 1 )

  # High canonical kernel address (bits [63:38] all 1s) misses -> walk
  mmu_en, canon, _, _, ok, walk, flt = _eval(
    dut, 0xFFFFFFE000001234, MMU_ACCESS_FETCH, PRIV_S, hit=0,
  )
  assert ( mmu_en, canon, ok, walk, flt ) == ( 1, 1, 0, 1, 0 )

def test_pa_assembly_4k_2m_1g():
  dut = _mk_dut()
  fl  = PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D

  # Level 0 (4 KiB): PPN[43:0] || vaddr[11:0]
  _, _, _, pa, ok, walk, flt = _eval(
    dut, 0x0000000000005678, MMU_ACCESS_LOAD, PRIV_S,
    hit=1, ppn=0x80123, flags=fl, level=0,
  )
  assert ( ok, walk, flt ) == ( 1, 0, 0 )
  assert pa == ( ( 0x80123 << 12 ) | 0x678 )

  # Level 1 (2 MiB): PPN[43:9] || vaddr[20:0]
  _, _, _, pa, ok, walk, flt = _eval(
    dut, 0x00000000401ABCDE, MMU_ACCESS_LOAD, PRIV_S,
    hit=1, ppn=0x80200, flags=fl, level=1,
  )
  assert ( ok, walk, flt ) == ( 1, 0, 0 )
  assert pa == ( ( ( 0x80200 >> 9 ) << 21 ) | ( 0x401ABCDE & 0x1FFFFF ) )

  # Level 2 (1 GiB): PPN[43:18] || vaddr[29:0]
  _, _, _, pa, ok, walk, flt = _eval(
    dut, 0xFFFFFFC012345678, MMU_ACCESS_LOAD, PRIV_S,
    hit=1, ppn=0x80000, flags=fl, level=2,
  )
  assert ( ok, walk, flt ) == ( 1, 0, 0 )
  assert pa == ( ( ( 0x80000 >> 18 ) << 30 ) | ( 0x12345678 & 0x3FFFFFFF ) )

def test_permissions_sum_mxr_ad_and_rewalk():
  dut    = _mk_dut()
  sum_on = 1 << 18
  mxr_on = 1 << 19

  # S-mode accessing U=1 page: fails load without SUM, succeeds with SUM,
  # NEVER succeeds for fetch even with SUM=1.
  fl_u = PTE_V | PTE_R | PTE_X | PTE_U | PTE_A
  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x1000, MMU_ACCESS_LOAD, PRIV_S, mstatus=0, flags=fl_u,
  )
  assert ( perm, ok, walk, flt ) == ( 0, 0, 1, 0 )

  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x1000, MMU_ACCESS_LOAD, PRIV_S, mstatus=sum_on, flags=fl_u,
  )
  assert ( perm, ok, walk, flt ) == ( 1, 1, 0, 0 )

  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x1000, MMU_ACCESS_FETCH, PRIV_S, mstatus=sum_on, flags=fl_u,
  )
  assert ( perm, ok, walk, flt ) == ( 0, 0, 1, 0 )

  # U-mode accessing U=0 page -> re-walk
  fl_s = PTE_V | PTE_R | PTE_A
  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x1000, MMU_ACCESS_LOAD, PRIV_U, flags=fl_s,
  )
  assert ( perm, ok, walk, flt ) == ( 0, 0, 1, 0 )

  # Execute-only page: load fails without MXR, succeeds with MXR=1
  fl_xo = PTE_V | PTE_X | PTE_U | PTE_A
  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x2000, MMU_ACCESS_LOAD, PRIV_U, mstatus=0, flags=fl_xo,
  )
  assert ( perm, ok, walk, flt ) == ( 0, 0, 1, 0 )

  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x2000, MMU_ACCESS_LOAD, PRIV_U, mstatus=mxr_on, flags=fl_xo,
  )
  assert ( perm, ok, walk, flt ) == ( 1, 1, 0, 0 )

  # Store requires both A=1 and D=1 (A=1, D=0 -> re-walk)
  fl_rw_nod = PTE_V | PTE_R | PTE_W | PTE_A
  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x3000, MMU_ACCESS_STORE, PRIV_S, flags=fl_rw_nod,
  )
  assert ( perm, ok, walk, flt ) == ( 0, 0, 1, 0 )

  _, _, perm, _, ok, walk, flt = _eval(
    dut, 0x3000, MMU_ACCESS_STORE, PRIV_S, flags=fl_rw_nod | PTE_D,
  )
  assert ( perm, ok, walk, flt ) == ( 1, 1, 0, 0 )

def test_zero_fallback_compilation():
  assert_zero_fallback( Sv39PermCheck )

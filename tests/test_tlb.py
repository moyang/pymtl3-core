"""
========================================================================
tests/test_tlb.py
========================================================================
Unit tests for `Sv39TlbRTL`: 4 KiB direct-mapped lookup, 2 MiB megapage
and 1 GiB gigapage superpage matching, ASID isolation, Global PTE.G
matching, and single-cycle `flush_all` (`SFENCE.VMA`).

Author : Moyang Wang (moyangwang@gmail.com)
"""

from pymtl3 import DefaultPassGroup
from rv64gc_linux.rtl.defs import PTE_A, PTE_D, PTE_G, PTE_R, PTE_V, PTE_W, PTE_X
from rv64gc_linux.rtl.tlb import Sv39TlbRTL


def _mk_tlb():
  dut = Sv39TlbRTL()
  dut.elaborate()
  dut.apply(DefaultPassGroup())
  dut.sim_reset()
  return dut


def _refill(dut, vpn, asid, ppn, flags, level):
  dut.refill_en    @= 1
  dut.refill_vpn   @= vpn
  dut.refill_asid  @= asid
  dut.refill_ppn   @= ppn
  dut.refill_flags @= flags
  dut.refill_level @= level
  dut.flush_all    @= 0
  dut.sim_tick()
  dut.refill_en    @= 0


def _lookup(dut, vpn, asid):
  dut.lookup_vpn  @= vpn
  dut.lookup_asid @= asid
  dut.sim_eval_combinational()
  return int(dut.hit), int(dut.hit_ppn), int(dut.hit_flags), int(dut.hit_level)


def test_tlb_4k_asid_and_global():
  dut = _mk_tlb()
  flags_local = PTE_V | PTE_R | PTE_W | PTE_A | PTE_D
  flags_glob  = PTE_V | PTE_R | PTE_X | PTE_G | PTE_A

  # Insert local 4 KiB page for ASID 1
  _refill(dut, vpn=0x12345, asid=1, ppn=0x80010, flags=flags_local, level=0)
  assert _lookup(dut, 0x12345, 1) == (1, 0x80010, flags_local, 0)
  # Different ASID must miss for non-global entry
  assert _lookup(dut, 0x12345, 2)[0] == 0

  # Insert global 4 KiB page for ASID 1 -> must hit for ANY ASID
  _refill(dut, vpn=0x54321, asid=1, ppn=0x80020, flags=flags_glob, level=0)
  assert _lookup(dut, 0x54321, 1) == (1, 0x80020, flags_glob, 0)
  assert _lookup(dut, 0x54321, 99) == (1, 0x80020, flags_glob, 0)

  # Single-cycle flush_all clears all entries
  dut.flush_all @= 1
  dut.sim_tick()
  dut.flush_all @= 0
  assert _lookup(dut, 0x12345, 1)[0] == 0
  assert _lookup(dut, 0x54321, 99)[0] == 0


def test_tlb_2m_megapage_and_1g_gigapage():
  dut = _mk_tlb()
  fl = PTE_V | PTE_R | PTE_W | PTE_X | PTE_G | PTE_A | PTE_D

  # 2 MiB megapage (level=1): matches VPN[26:9], ignores VPN[8:0]
  mega_vpn_base = 0x3F000 << 9  # lower 9 bits = 0
  _refill(dut, vpn=mega_vpn_base, asid=0, ppn=0x80200, flags=fl, level=1)
  assert _lookup(dut, mega_vpn_base | 0x000, 0) == (1, 0x80200, fl, 1)
  assert _lookup(dut, mega_vpn_base | 0x1FF, 5) == (1, 0x80200, fl, 1)
  assert _lookup(dut, mega_vpn_base + (1 << 9), 0)[0] == 0

  # 1 GiB gigapage (level=2): matches VPN[26:18], ignores VPN[17:0]
  giga_vpn_base = 0x1A0 << 18
  _refill(dut, vpn=giga_vpn_base, asid=3, ppn=0x80000, flags=fl, level=2)
  assert _lookup(dut, giga_vpn_base | 0x3FFFF, 7) == (1, 0x80000, fl, 2)
  assert _lookup(dut, giga_vpn_base + (1 << 18), 7)[0] == 0


def test_tlb_global_superpage_refill_overwrites_in_place_across_asids():
  """Regression test: refilling an existing Global (PTE.G=1) superpage under a
  different ASID must overwrite the original slot rather than creating a
  duplicate lower-priority slot that shadows the updated PTE flags."""
  dut = _mk_tlb()
  fl_clean = PTE_V | PTE_R | PTE_W | PTE_G | PTE_A
  fl_dirty = PTE_V | PTE_R | PTE_W | PTE_G | PTE_A | PTE_D

  mega_vpn_base = 0x12000 << 9
  # Fill slot 0 as Global under ASID 1 with D=0
  _refill(dut, vpn=mega_vpn_base, asid=1, ppn=0x80200, flags=fl_clean, level=1)
  assert _lookup(dut, mega_vpn_base | 0x055, 2) == (1, 0x80200, fl_clean, 1)

  # Refill the same Global superpage under ASID 2 with D=1 -> must update slot 0
  _refill(dut, vpn=mega_vpn_base, asid=2, ppn=0x80200, flags=fl_dirty, level=1)
  assert _lookup(dut, mega_vpn_base | 0x055, 1) == (1, 0x80200, fl_dirty, 1)
  assert _lookup(dut, mega_vpn_base | 0x055, 2) == (1, 0x80200, fl_dirty, 1)
  assert _lookup(dut, mega_vpn_base | 0x055, 99) == (1, 0x80200, fl_dirty, 1)

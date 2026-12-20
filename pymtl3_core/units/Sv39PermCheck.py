"""
==========================================================================
Sv39PermCheck.py
==========================================================================
Combinational RISC-V Sv39 address canonicalization, TLB permission check,
and physical address assembly unit.

Pairs with Sv39Tlb to evaluate a virtual address translation lookup:
  - Bypasses translation when satp.MODE != Sv39 or eff_priv == M-mode.
  - Flags immediate non-canonical page faults (bits [63:39] != bit [38]).
  - Checks U/S privilege, mstatus.SUM, mstatus.MXR, R/W/X, and A/D bits.
  - Assembles 4 KiB (level 0), 2 MiB (level 1), or 1 GiB (level 2) PAs.
  - Requests a page-table re-walk on any TLB permission mismatch so OS
    PTE upgrades without SFENCE.VMA observe live memory PTEs before
    raising a page fault.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..isa.defs import (
  MMU_ACCESS_FETCH,
  MMU_ACCESS_LOAD,
  PRIV_M,
  PRIV_U,
  SATP_MODE_SV39,
)

#-------------------------------------------------------------------------
# Sv39PermCheck
#-------------------------------------------------------------------------

class Sv39PermCheck( Component ):

  def construct( s ):

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.vaddr       = InPort( Bits64 )
    s.access_kind = InPort( Bits2 )
    s.eff_priv    = InPort( Bits2 )
    s.satp        = InPort( Bits64 )
    s.mstatus     = InPort( Bits64 )

    s.tlb_hit     = InPort( Bits1 )
    s.tlb_ppn     = InPort( Bits44 )
    s.tlb_flags   = InPort( Bits8 )
    s.tlb_level   = InPort( Bits2 )

    s.mmu_en      = OutPort( Bits1 )
    s.canon_ok    = OutPort( Bits1 )
    s.perm_ok     = OutPort( Bits1 )
    s.paddr       = OutPort( Bits64 )
    s.tlb_ok      = OutPort( Bits1 )
    s.need_walk   = OutPort( Bits1 )
    s.fault       = OutPort( Bits1 )

    #---------------------------------------------------------------------
    # Combinational Translation & Permission Check
    #---------------------------------------------------------------------

    @update
    def up_perm_check():
      vaddr  = s.vaddr
      mkind  = s.access_kind
      epriv  = s.eff_priv
      mmu_en = ( s.satp[60:64] == b4( SATP_MODE_SV39 ) ) & \
               ( epriv != b2( PRIV_M ) )

      # Canonical Sv39 check: bits [63:39] must all equal bit [38]
      sign_hi  = vaddr[38:64]
      canon_ok = ( sign_hi == b26( 0 ) ) | ( sign_hi == b26( 0x3FFFFFF ) )

      fl      = s.tlb_flags
      f_r     = fl[1:2]
      f_w     = fl[2:3]
      f_x     = fl[3:4]
      f_u     = fl[4:5]
      f_a     = fl[6:7]
      f_d     = fl[7:8]
      sum_bit = s.mstatus[18:19]
      mxr_bit = s.mstatus[19:20]

      if epriv == b2( PRIV_U ):
        priv_ok = f_u == b1( 1 )
      else:
        if mkind == b2( MMU_ACCESS_FETCH ):
          priv_ok = f_u == b1( 0 )
        else:
          priv_ok = ( f_u == b1( 0 ) ) | ( sum_bit == b1( 1 ) )

      if mkind == b2( MMU_ACCESS_FETCH ):
        rwx_ok = f_x == b1( 1 )
        ad_ok  = f_a == b1( 1 )
      elif mkind == b2( MMU_ACCESS_LOAD ):
        rwx_ok = ( f_r == b1( 1 ) ) | \
                 ( ( mxr_bit == b1( 1 ) ) & ( f_x == b1( 1 ) ) )
        ad_ok  = f_a == b1( 1 )
      else:
        rwx_ok = f_w == b1( 1 )
        ad_ok  = ( f_a == b1( 1 ) ) & ( f_d == b1( 1 ) )

      perm_ok = priv_ok & rwx_ok & ad_ok

      s.mmu_en   @= mmu_en
      s.canon_ok @= canon_ok
      s.perm_ok  @= perm_ok

      if mmu_en == b1( 0 ):
        s.paddr     @= vaddr
        s.tlb_ok    @= b1( 1 )
        s.need_walk @= b1( 0 )
        s.fault     @= b1( 0 )
      elif canon_ok == b1( 0 ):
        s.paddr     @= b64( 0 )
        s.tlb_ok    @= b1( 0 )
        s.need_walk @= b1( 0 )
        s.fault     @= b1( 1 )
      elif s.tlb_hit == b1( 1 ):
        if s.tlb_level == b2( 0 ):
          pa = concat( b8( 0 ), s.tlb_ppn, vaddr[0:12] )
        elif s.tlb_level == b2( 1 ):
          pa = concat( b8( 0 ), s.tlb_ppn[9:44], vaddr[0:21] )
        else:
          pa = concat( b8( 0 ), s.tlb_ppn[18:44], vaddr[0:30] )
        s.paddr @= pa
        if perm_ok == b1( 1 ):
          s.tlb_ok    @= b1( 1 )
          s.need_walk @= b1( 0 )
          s.fault     @= b1( 0 )
        else:
          # Re-walk live page tables on TLB permission mismatch
          s.tlb_ok    @= b1( 0 )
          s.need_walk @= b1( 1 )
          s.fault     @= b1( 0 )
      else:
        s.paddr     @= b64( 0 )
        s.tlb_ok    @= b1( 0 )
        s.need_walk @= b1( 1 )
        s.fault     @= b1( 0 )

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if not int( s.mmu_en ):
      return "BAR"
    if int( s.fault ):
      return "FLT"
    if int( s.tlb_ok ):
      return "HIT"
    return "WLK"

"""
==========================================================================
Sv39Ptw.py
==========================================================================
Reusable 3-level hardware RISC-V Sv39 Page Table Walker (PTW) FSM.

Walks 4 KiB (level 0), 2 MiB (level 1), and 1 GiB (level 2) Sv39 page
tables over a decoupled 64-bit memory request/response handshake and
drives direct TLB refill outputs on leaf completion. Supports clean
speculative kill-and-drain for pipelined and out-of-order processors.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..isa.defs import (
  CAUSE_INST_ACCESS_FAULT,
  CAUSE_INST_PAGE_FAULT,
  CAUSE_LOAD_ACCESS_FAULT,
  CAUSE_LOAD_PAGE_FAULT,
  CAUSE_STORE_ACCESS_FAULT,
  CAUSE_STORE_PAGE_FAULT,
  MMU_ACCESS_FETCH,
  MMU_ACCESS_LOAD,
  PRIV_U,
)

#-------------------------------------------------------------------------
# PTW FSM State Encodings
#-------------------------------------------------------------------------

PTW_IDLE = 0
PTW_REQ  = 1
PTW_WAIT = 2

#-------------------------------------------------------------------------
# Sv39Ptw
#-------------------------------------------------------------------------

class Sv39Ptw( Component ):

  def construct( s ):

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Walk request & speculative kill
    s.start         = InPort( Bits1 )
    s.vaddr         = InPort( Bits64 )
    s.access_kind   = InPort( Bits2 )
    s.eff_priv      = InPort( Bits2 )
    s.satp          = InPort( Bits64 )
    s.mstatus       = InPort( Bits64 )
    s.kill          = InPort( Bits1 )

    # Decoupled 8-byte PTE memory read channel
    s.mem_req_val   = OutPort( Bits1 )
    s.mem_req_rdy   = InPort( Bits1 )
    s.mem_req_addr  = OutPort( Bits64 )
    s.mem_resp_val  = InPort( Bits1 )
    s.mem_resp_rdy  = OutPort( Bits1 )
    s.mem_resp_data = InPort( Bits64 )
    s.mem_resp_err  = InPort( Bits1 )

    # Status & completion outputs
    s.busy          = OutPort( Bits1 )
    s.state_out     = OutPort( Bits2 )
    s.level_out     = OutPort( Bits2 )
    s.vaddr_out     = OutPort( Bits64 )
    s.kind_out      = OutPort( Bits2 )

    s.done_ok       = OutPort( Bits1 )
    s.done_fault    = OutPort( Bits1 )
    s.fault_cause   = OutPort( Bits6 )
    s.fault_tval    = OutPort( Bits64 )

    # Direct TLB refill outputs
    s.refill_en     = OutPort( Bits1 )
    s.refill_vpn    = OutPort( Bits27 )
    s.refill_asid   = OutPort( Bits16 )
    s.refill_ppn    = OutPort( Bits44 )
    s.refill_flags  = OutPort( Bits8 )
    s.refill_level  = OutPort( Bits2 )

    #---------------------------------------------------------------------
    # Internal Registers
    #---------------------------------------------------------------------

    s.state_r    = Wire( Bits2 )
    s.vaddr_r    = Wire( Bits64 )
    s.base_r     = Wire( Bits64 )
    s.asid_r     = Wire( Bits16 )
    s.level_r    = Wire( Bits2 )
    s.kind_r     = Wire( Bits2 )
    s.eff_priv_r = Wire( Bits2 )
    s.killed_r   = Wire( Bits1 )

    # Internal decoded PTE completion wires
    s.leaf_ok_w    = Wire( Bits1 )
    s.step_next_w  = Wire( Bits1 )
    s.next_ppn_w   = Wire( Bits44 )
    s.resp_fault_w = Wire( Bits1 )
    s.resp_cause_w = Wire( Bits6 )

    #---------------------------------------------------------------------
    # Combinational Registered Status & PTE Address Drive (Layer 0)
    #---------------------------------------------------------------------

    @update
    def up_status():
      if s.level_r == b2( 2 ):
        vpn_sel = s.vaddr_r[30:39]
      elif s.level_r == b2( 1 ):
        vpn_sel = s.vaddr_r[21:30]
      else:
        vpn_sel = s.vaddr_r[12:21]

      s.mem_req_addr @= s.base_r + ( zext( vpn_sel, 64 ) << b64( 3 ) )
      s.mem_resp_rdy @= b1( 1 ) if s.state_r == b2( PTW_WAIT ) else b1( 0 )

      s.busy      @= b1( 1 ) if s.state_r != b2( PTW_IDLE ) else b1( 0 )
      s.state_out @= s.state_r
      s.level_out @= s.level_r
      s.vaddr_out @= s.vaddr_r
      s.kind_out  @= s.kind_r

    #---------------------------------------------------------------------
    # Combinational Memory Request Valid (Layer 1 — gated by kill)
    #---------------------------------------------------------------------

    @update
    def up_req():
      s.mem_req_val @= ( ~s.reset ) & ( s.state_r == b2( PTW_REQ ) ) & \
                       ( ~s.killed_r ) & ( ~s.kill )

    #---------------------------------------------------------------------
    # Combinational PTE Validation & TLB Refill Drive
    #---------------------------------------------------------------------

    @update
    def up_resp():
      leaf_ok    = b1( 0 )
      step_next  = b1( 0 )
      resp_fault = b1( 0 )
      resp_cause = b6( 0 )
      pte_ppn    = b44( 0 )
      pte_flags  = b8( 0 )

      active_resp = ( s.state_r == b2( PTW_WAIT ) ) & s.mem_resp_val & \
                    ( ~s.killed_r ) & ( ~s.kill )

      if active_resp == b1( 1 ):
        if s.mem_resp_err == b1( 1 ):
          resp_fault = b1( 1 )
          if s.kind_r == b2( MMU_ACCESS_FETCH ):
            resp_cause = b6( CAUSE_INST_ACCESS_FAULT )
          elif s.kind_r == b2( MMU_ACCESS_LOAD ):
            resp_cause = b6( CAUSE_LOAD_ACCESS_FAULT )
          else:
            resp_cause = b6( CAUSE_STORE_ACCESS_FAULT )
        else:
          pte   = s.mem_resp_data
          p_v   = pte[0:1]
          p_r   = pte[1:2]
          p_w   = pte[2:3]
          p_x   = pte[3:4]
          p_u   = pte[4:5]
          p_a   = pte[6:7]
          p_d   = pte[7:8]
          p_ppn = pte[10:54]
          p_hi  = pte[54:64]

          if s.kind_r == b2( MMU_ACCESS_FETCH ):
            pf_cause = b6( CAUSE_INST_PAGE_FAULT )
          elif s.kind_r == b2( MMU_ACCESS_LOAD ):
            pf_cause = b6( CAUSE_LOAD_PAGE_FAULT )
          else:
            pf_cause = b6( CAUSE_STORE_PAGE_FAULT )

          valid_p = ( p_v == b1( 1 ) ) & \
                    ( ~( ( p_r == b1( 0 ) ) & ( p_w == b1( 1 ) ) ) ) & \
                    ( p_hi == b10( 0 ) )

          if valid_p == b1( 0 ):
            resp_fault = b1( 1 )
            resp_cause = pf_cause
          elif ( p_r == b1( 1 ) ) | ( p_x == b1( 1 ) ):
            # Leaf PTE: check superpage alignment, privilege, RWX, and A/D
            sp_ok = b1( 1 )
            if ( s.level_r == b2( 2 ) ) & ( p_ppn[0:18] != b18( 0 ) ):
              sp_ok = b1( 0 )
            elif ( s.level_r == b2( 1 ) ) & ( p_ppn[0:9] != b9( 0 ) ):
              sp_ok = b1( 0 )

            sum_b = s.mstatus[18:19]
            mxr_b = s.mstatus[19:20]
            if s.eff_priv_r == b2( PRIV_U ):
              up_ok = p_u == b1( 1 )
            else:
              if s.kind_r == b2( MMU_ACCESS_FETCH ):
                up_ok = p_u == b1( 0 )
              else:
                up_ok = ( p_u == b1( 0 ) ) | ( sum_b == b1( 1 ) )

            if s.kind_r == b2( MMU_ACCESS_FETCH ):
              ac_ok = ( p_x == b1( 1 ) ) & ( p_a == b1( 1 ) )
            elif s.kind_r == b2( MMU_ACCESS_LOAD ):
              rd_or_x = ( p_r == b1( 1 ) ) | \
                        ( ( mxr_b == b1( 1 ) ) & ( p_x == b1( 1 ) ) )
              ac_ok   = rd_or_x & ( p_a == b1( 1 ) )
            else:
              ac_ok = ( p_w == b1( 1 ) ) & ( p_a == b1( 1 ) ) & \
                      ( p_d == b1( 1 ) )

            if sp_ok & up_ok & ac_ok:
              leaf_ok   = b1( 1 )
              pte_ppn   = p_ppn
              pte_flags = pte[0:8]
            else:
              resp_fault = b1( 1 )
              resp_cause = pf_cause
          else:
            # Non-leaf pointer: level must be > 0 and D/A/U must be 0
            if ( s.level_r == b2( 0 ) ) | ( p_d == b1( 1 ) ) | \
               ( p_a == b1( 1 ) ) | ( p_u == b1( 1 ) ):
              resp_fault = b1( 1 )
              resp_cause = pf_cause
            else:
              step_next = b1( 1 )
              pte_ppn   = p_ppn

      s.leaf_ok_w    @= leaf_ok
      s.step_next_w  @= step_next
      s.next_ppn_w   @= pte_ppn
      s.resp_fault_w @= resp_fault
      s.resp_cause_w @= resp_cause

      s.done_ok      @= leaf_ok
      s.done_fault   @= resp_fault
      s.fault_cause  @= resp_cause
      s.fault_tval   @= s.vaddr_r

      s.refill_en    @= leaf_ok
      s.refill_vpn   @= s.vaddr_r[12:39]
      s.refill_asid  @= s.asid_r
      s.refill_ppn   @= pte_ppn
      s.refill_flags @= pte_flags
      s.refill_level @= s.level_r

    #---------------------------------------------------------------------
    # Sequential FSM State Transitions
    #---------------------------------------------------------------------

    @update_ff
    def up_ptw_ff():
      if s.reset:
        s.state_r    <<= b2( PTW_IDLE )
        s.vaddr_r    <<= b64( 0 )
        s.base_r     <<= b64( 0 )
        s.asid_r     <<= b16( 0 )
        s.level_r    <<= b2( 0 )
        s.kind_r     <<= b2( 0 )
        s.eff_priv_r <<= b2( 0 )
        s.killed_r   <<= b1( 0 )
      else:
        if s.state_r == b2( PTW_IDLE ):
          if s.start & ( ~s.kill ):
            s.vaddr_r    <<= s.vaddr
            s.base_r     <<= concat( b8( 0 ), s.satp[0:44], b12( 0 ) )
            s.asid_r     <<= s.satp[44:60]
            s.level_r    <<= b2( 2 )
            s.kind_r     <<= s.access_kind
            s.eff_priv_r <<= s.eff_priv
            s.killed_r   <<= b1( 0 )
            s.state_r    <<= b2( PTW_REQ )
        elif s.state_r == b2( PTW_REQ ):
          if s.kill == b1( 1 ):
            s.state_r  <<= b2( PTW_IDLE )
            s.killed_r <<= b1( 0 )
          elif s.mem_req_rdy == b1( 1 ):
            s.state_r <<= b2( PTW_WAIT )
        elif s.state_r == b2( PTW_WAIT ):
          if s.mem_resp_val == b1( 1 ):
            if s.killed_r | s.kill:
              s.state_r  <<= b2( PTW_IDLE )
              s.killed_r <<= b1( 0 )
            elif s.step_next_w == b1( 1 ):
              s.base_r  <<= concat( b8( 0 ), s.next_ppn_w, b12( 0 ) )
              s.level_r <<= s.level_r - b2( 1 )
              s.state_r <<= b2( PTW_REQ )
            else:
              s.state_r  <<= b2( PTW_IDLE )
              s.killed_r <<= b1( 0 )
          elif s.kill == b1( 1 ):
            s.killed_r <<= b1( 1 )
        else:
          s.state_r  <<= b2( PTW_IDLE )
          s.killed_r <<= b1( 0 )

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    st  = int( s.state_r )
    lvl = int( s.level_r )
    if st == PTW_IDLE:
      return "   "
    if st == PTW_REQ:
      return f"RQ{lvl}"
    if int( s.killed_r ):
      return f"KL{lvl}"
    return f"WT{lvl}"

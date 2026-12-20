"""
==========================================================================
FetchFrontend.py
==========================================================================
W-wide superscalar instruction fetch front-end for `OooProc`.

Structurally composes:
  - `L1ICache( nlines=128, nread=4 )`: 1 KiB 4-word (32 B) multi-line
    I-cache with store-snoop coherence and same-cycle fill bypass.
  - `BranchPred( btb_entries=64, ras_entries=8, npred=W, nupd=W )`:
    Chained W-wide BTB + GShare BHT + RAS predictor with commit training
    and exact misprediction history recovery.
  - `Sv39Tlb` + `Sv39PermCheck`: Instruction TLB & Sv39 permission checker.
  - `FetchQueue( width=W )`: Decoupled F2D bundle buffer supporting
    partial-dispatch compaction and same-cycle drain+refill.

Combinational blocks are strictly layered (`up_itlb_drive` ->
`up_ic_and_bpu_ctrl` -> `up_imem_req` / `up_extract` -> `up_f2d_ctrl`)
so `imem_req_val` never depends on `imem_req_rdy` or `disp_cnt`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ....isa.defs import (
  CAUSE_INST_ACCESS_FAULT,
  CAUSE_INST_PAGE_FAULT,
  MMU_ACCESS_FETCH,
)
from ....structures.BranchPred import BranchPred
from ....structures.FetchQueue import FetchQueue
from ....structures.L1ICache import L1ICache
from ....units.Sv39PermCheck import Sv39PermCheck
from ....units.Sv39Tlb import Sv39Tlb

#-------------------------------------------------------------------------
# FetchFrontend
#-------------------------------------------------------------------------

class FetchFrontend( Component ):

  def construct(
    s,
    width            : int = 5,
    default_reset_pc : int = 0x80000000,
  ):
    assert 1 <= width <= 8
    s.width            = width
    s.default_reset_pc = default_reset_pc

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.reset_pc            = InPort ( Bits64 )

    # Privilege & MMU CSR context
    s.priv                = InPort ( Bits2  )
    s.satp                = InPort ( Bits64 )
    s.mstatus             = InPort ( Bits64 )

    # Pipeline control & redirects
    s.wfi_stall           = InPort ( Bits1  )
    s.commit_trap         = InPort ( Bits1  )
    s.take_irq            = InPort ( Bits1  )
    s.br_mispred          = InPort ( Bits1  )
    s.br_mispred_tgt      = InPort ( Bits64 )
    s.exec_serial         = InPort ( Bits1  )
    s.launch_amo          = InPort ( Bits1  )
    s.flush_all           = InPort ( Bits1  )
    s.flush_icache        = InPort ( Bits1  )
    s.flush_tlb           = InPort ( Bits1  )
    s.trap_en             = InPort ( Bits1  )
    s.trap_pc             = InPort ( Bits64 )
    s.redirect_en         = InPort ( Bits1  )
    s.redirect_pc         = InPort ( Bits64 )

    # Dispatch feedback
    s.disp_cnt            = InPort ( Bits4  )

    # BPU commit training (W lanes)
    s.bpu_upd_en          = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.bpu_upd_pc          = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.bpu_upd_is_br       = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.bpu_upd_taken       = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.bpu_upd_target      = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.bpu_upd_br_type     = [ InPort ( Bits2  ) for _ in range( width ) ]
    s.bpu_upd_ghr         = [ InPort ( Bits6  ) for _ in range( width ) ]

    # BPU branch-mispredict recovery
    s.bpu_restore_is_br   = InPort ( Bits1  )
    s.bpu_restore_taken   = InPort ( Bits1  )
    s.bpu_restore_br_type = InPort ( Bits2  )
    s.bpu_restore_ghr     = InPort ( Bits6  )
    s.bpu_restore_ras_sp  = InPort ( Bits3  )
    s.bpu_restore_link    = InPort ( Bits64 )

    # Store-snoop invalidation & ITLB refill / PTW fault from LSU
    s.ic_snoop_en         = InPort ( Bits1  )
    s.ic_snoop_paddr      = InPort ( Bits64 )

    s.itlb_refill_en      = InPort ( Bits1  )
    s.itlb_refill_vpn     = InPort ( Bits27 )
    s.itlb_refill_asid    = InPort ( Bits16 )
    s.itlb_refill_ppn     = InPort ( Bits44 )
    s.itlb_refill_flags   = InPort ( Bits8  )
    s.itlb_refill_level   = InPort ( Bits2  )

    s.ptw_imem_fault      = InPort ( Bits1  )
    s.ptw_fault_cause     = InPort ( Bits6  )
    s.ptw_fault_tval      = InPort ( Bits64 )

    # Instruction memory channel
    s.imem_req_val        = OutPort( Bits1  )
    s.imem_req_rdy        = InPort ( Bits1  )
    s.imem_req_addr       = OutPort( Bits64 )
    s.imem_req_opaque     = OutPort( Bits8  )
    s.imem_resp_val       = InPort ( Bits1  )
    s.imem_resp_opaque    = InPort ( Bits8  )
    s.imem_resp_data      = InPort ( Bits64 )
    s.imem_resp_err       = InPort ( Bits1  )

    # Registered status & ITLB translation outputs
    s.fetch_pc_out        = OutPort( Bits64 )
    s.if_wait_imem_out    = OutPort( Bits1  )
    s.if_exc_hold_out     = OutPort( Bits1  )
    s.if_va_out           = OutPort( Bits64 )
    s.if_tlb_ok           = OutPort( Bits1  )
    s.if_need_walk        = OutPort( Bits1  )
    s.if_fault            = OutPort( Bits1  )
    s.if_paddr            = OutPort( Bits64 )

    # FetchQueue outputs (Layer 0)
    s.f2d_cnt             = OutPort( Bits4  )
    s.f2d_pc              = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.f2d_raw             = [ OutPort( Bits32 ) for _ in range( width ) ]
    s.f2d_pred_taken      = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.f2d_pred_target     = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.f2d_ghr             = [ OutPort( Bits6  ) for _ in range( width ) ]
    s.f2d_ras_sp          = [ OutPort( Bits3  ) for _ in range( width ) ]
    s.f2d_exc             = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.f2d_exc_cause       = [ OutPort( Bits6  ) for _ in range( width ) ]
    s.f2d_exc_tval        = [ OutPort( Bits64 ) for _ in range( width ) ]

    #---------------------------------------------------------------------
    # Submodules
    #---------------------------------------------------------------------

    s.icache = L1ICache( nlines=128, nread=4 )
    s.bpu    = BranchPred(
      btb_entries=64, ras_entries=8, npred=width, nupd=width,
    )
    s.itlb   = Sv39Tlb()
    s.iperm  = Sv39PermCheck()
    s.f2d    = FetchQueue( width=width )

    # Direct structural wiring for FetchQueue outputs & BPU/ITLB feeds
    s.f2d_cnt //= s.f2d.cnt
    for k in range( width ):
      s.f2d_pc[ k ]          //= s.f2d.pc[ k ]
      s.f2d_raw[ k ]         //= s.f2d.raw[ k ]
      s.f2d_pred_taken[ k ]  //= s.f2d.pred_taken[ k ]
      s.f2d_pred_target[ k ] //= s.f2d.pred_target[ k ]
      s.f2d_ghr[ k ]         //= s.f2d.ghr[ k ]
      s.f2d_ras_sp[ k ]      //= s.f2d.ras_sp[ k ]
      s.f2d_exc[ k ]         //= s.f2d.exc[ k ]
      s.f2d_exc_cause[ k ]   //= s.f2d.exc_cause[ k ]
      s.f2d_exc_tval[ k ]    //= s.f2d.exc_tval[ k ]

      s.bpu.upd_en[ k ]      //= s.bpu_upd_en[ k ]
      s.bpu.upd_pc[ k ]      //= s.bpu_upd_pc[ k ]
      s.bpu.upd_is_br[ k ]   //= s.bpu_upd_is_br[ k ]
      s.bpu.upd_taken[ k ]   //= s.bpu_upd_taken[ k ]
      s.bpu.upd_target[ k ]  //= s.bpu_upd_target[ k ]
      s.bpu.upd_br_type[ k ] //= s.bpu_upd_br_type[ k ]
      s.bpu.upd_ghr[ k ]     //= s.bpu_upd_ghr[ k ]

    s.bpu.restore_is_br   //= s.bpu_restore_is_br
    s.bpu.restore_taken   //= s.bpu_restore_taken
    s.bpu.restore_br_type //= s.bpu_restore_br_type
    s.bpu.restore_ghr     //= s.bpu_restore_ghr
    s.bpu.restore_ras_sp  //= s.bpu_restore_ras_sp
    s.bpu.restore_link    //= s.bpu_restore_link

    s.itlb.flush_all      //= s.flush_tlb
    s.itlb.refill_en      //= s.itlb_refill_en
    s.itlb.refill_vpn     //= s.itlb_refill_vpn
    s.itlb.refill_asid    //= s.itlb_refill_asid
    s.itlb.refill_ppn     //= s.itlb_refill_ppn
    s.itlb.refill_flags   //= s.itlb_refill_flags
    s.itlb.refill_level   //= s.itlb_refill_level

    s.iperm.tlb_hit       //= s.itlb.hit
    s.iperm.tlb_ppn       //= s.itlb.hit_ppn
    s.iperm.tlb_flags     //= s.itlb.hit_flags
    s.iperm.tlb_level     //= s.itlb.hit_level

    s.icache.snoop_en     //= s.ic_snoop_en
    s.icache.snoop_paddr  //= s.ic_snoop_paddr

    #---------------------------------------------------------------------
    # Front-End Registers & Internal Wires
    #---------------------------------------------------------------------

    s.fetch_pc      = Wire( Bits64 )
    s.if_epoch      = Wire( Bits2  )
    s.if_wait_imem  = Wire( Bits1  )
    s.if_fill_paddr = Wire( Bits64 )
    s.if_hi_pending = Wire( Bits1  )
    s.if_lo16       = Wire( Bits16 )
    s.if_exc_hold   = Wire( Bits1  )

    s.imem_val_resp_w  = Wire( Bits1  )
    s.imem_err_resp_w  = Wire( Bits1  )
    s.imem_req_fire_w  = Wire( Bits1  )
    s.refill_active_w  = Wire( Bits1  )

    s.cand_pc_w        = [ Wire( Bits64 ) for _ in range( width ) ]
    s.cand_raw_w       = [ Wire( Bits32 ) for _ in range( width ) ]
    s.straddle_lane0_w = Wire( Bits1  )
    s.straddle_lo16_w  = Wire( Bits16 )

    #---------------------------------------------------------------------
    # 0. Layer-0 / Layer-1 ITLB & Sv39 Permission Check Drive
    #---------------------------------------------------------------------

    @update
    def up_itlb_drive():
      if_va = (
        ( s.fetch_pc + b64( 2 ) ) if s.if_hi_pending == b1( 1 )
        else s.fetch_pc
      )
      s.fetch_pc_out     @= s.fetch_pc
      s.if_wait_imem_out @= s.if_wait_imem
      s.if_exc_hold_out  @= s.if_exc_hold
      s.if_va_out        @= if_va

      s.itlb.lookup_vpn  @= if_va[ 12:39 ]
      s.itlb.lookup_asid @= s.satp[ 44:60 ]

      s.iperm.vaddr       @= if_va
      s.iperm.access_kind @= b2( MMU_ACCESS_FETCH )
      s.iperm.eff_priv    @= s.priv
      s.iperm.satp        @= s.satp
      s.iperm.mstatus     @= s.mstatus

    #---------------------------------------------------------------------
    # 1. Layer-1B I-Cache Address/Fill/Flush & ITLB Status Export
    #---------------------------------------------------------------------

    @update
    def up_ic_and_bpu_ctrl():
      s.if_tlb_ok    @= s.iperm.tlb_ok
      s.if_need_walk @= s.iperm.need_walk
      s.if_fault     @= s.iperm.fault
      s.if_paddr     @= s.iperm.paddr

      s.icache.lookup_paddr @= s.iperm.paddr
      s.icache.flush_all    @= s.flush_all & s.flush_icache

      imem_ok  = (
        s.if_wait_imem & s.imem_resp_val &
        ( s.imem_resp_opaque[ 0:2 ] == s.if_epoch )
      )
      imem_err = imem_ok & s.imem_resp_err
      imem_val = imem_ok & ( ~s.imem_resp_err )

      s.imem_val_resp_w    @= imem_val
      s.imem_err_resp_w    @= imem_err
      s.icache.fill_en     @= imem_val & ( ~s.flush_all ) & ( ~s.br_mispred )
      s.icache.fill_paddr  @= s.if_fill_paddr
      s.icache.fill_data   @= s.imem_resp_data

      s.bpu.restore_en     @= ( ~s.flush_all ) & s.br_mispred

    #---------------------------------------------------------------------
    # 2A. Instruction Memory Request (never reads imem_req_rdy / disp_cnt)
    #---------------------------------------------------------------------

    @update
    def up_imem_req():
      pa_al  = s.iperm.paddr & b64( 0xFFFFFFFFFFFFFFF8 )
      can_if = (
        ( ~s.reset ) & ( s.f2d.cnt == b4( 0 ) ) & ( ~s.wfi_stall ) &
        ( ~s.if_exc_hold ) & ( ~s.commit_trap ) & ( ~s.take_irq ) &
        ( ~s.br_mispred ) & ( ~s.exec_serial ) & ( ~s.launch_amo ) &
        ( ~s.if_wait_imem ) & s.iperm.tlb_ok & ( ~s.icache.hit[ 0 ] )
      )
      s.imem_req_val    @= can_if
      s.imem_req_addr   @= pa_al
      s.imem_req_opaque @= zext( s.if_epoch, 8 )

    @update
    def up_imem_fire():
      s.imem_req_fire_w @= s.imem_req_val & s.imem_req_rdy

    #---------------------------------------------------------------------
    # 2B. W-Wide 16/32-bit Instruction Extraction & BPU Lookup Drive
    #---------------------------------------------------------------------

    @update
    def up_extract():
      w0  = s.icache.byp_data[ 0 ]
      w1  = s.icache.byp_data[ 1 ]
      w2  = s.icache.byp_data[ 2 ]
      w3  = s.icache.byp_data[ 3 ]
      ok0 = s.icache.byp_hit[ 0 ]
      ok1 = s.icache.byp_hit[ 1 ]
      ok2 = s.icache.byp_hit[ 2 ]
      ok3 = s.icache.byp_hit[ 3 ]

      str_l0   = b1( 0 )
      str_lo16 = b16( 0 )

      if s.if_hi_pending == b1( 1 ):
        raw32 = concat( trunc( w0, 16 ), s.if_lo16 )
        for lane in range( width ):
          if lane == 0:
            s.bpu.pred_valid[ lane ] @= ok0
            s.bpu.pred_pc[ lane ]    @= s.fetch_pc
            s.bpu.pred_ilen[ lane ]  @= b64( 4 )
            s.cand_pc_w[ lane ]      @= s.fetch_pc
            s.cand_raw_w[ lane ]     @= raw32
          else:
            s.bpu.pred_valid[ lane ] @= b1( 0 )
            s.bpu.pred_pc[ lane ]    @= b64( 0 )
            s.bpu.pred_ilen[ lane ]  @= b64( 4 )
            s.cand_pc_w[ lane ]      @= b64( 0 )
            s.cand_raw_w[ lane ]     @= b32( 0 )
      else:
        cur_off = zext( s.iperm.paddr[ 0:3 ], 6 )
        cur_pc  = s.fetch_pc
        stop_f  = ~ok0

        for lane in range( width ):
          got_i = b1( 0 )
          raw32 = b32( 0 )
          ilen  = b64( 4 )
          if ( stop_f == b1( 0 ) ) & ( cur_off[ 5:6 ] == b1( 0 ) ):
            wsel = cur_off[ 3:5 ]
            boff = cur_off[ 0:3 ]
            if wsel == b2( 0 ):
              wc = w0; wc_ok = ok0; wn = w1; wn_ok = ok1
            elif wsel == b2( 1 ):
              wc = w1; wc_ok = ok1; wn = w2; wn_ok = ok2
            elif wsel == b2( 2 ):
              wc = w2; wc_ok = ok2; wn = w3; wn_ok = ok3
            else:
              wc = w3; wc_ok = ok3; wn = b64( 0 ); wn_ok = b1( 0 )

            if wc_ok == b1( 1 ):
              sh_b    = zext( boff, 64 ) << b64( 3 )
              shifted = wc >> sh_b
              lo16    = trunc( shifted, 16 )
              if lo16[ 0:2 ] != b2( 3 ):
                raw32 = zext( lo16, 32 )
                ilen  = b64( 2 )
                got_i = b1( 1 )
              elif boff != b3( 6 ):
                raw32 = trunc( shifted, 32 )
                ilen  = b64( 4 )
                got_i = b1( 1 )
              elif wn_ok == b1( 1 ):
                raw32 = concat( trunc( wn, 16 ), lo16 )
                ilen  = b64( 4 )
                got_i = b1( 1 )
              else:
                stop_f = b1( 1 )
                if lane == 0:
                  str_l0   = b1( 1 )
                  str_lo16 = lo16
            else:
              stop_f = b1( 1 )

          s.bpu.pred_valid[ lane ] @= got_i
          s.bpu.pred_pc[ lane ]    @= cur_pc
          s.bpu.pred_ilen[ lane ]  @= ilen
          s.cand_pc_w[ lane ]      @= cur_pc
          s.cand_raw_w[ lane ]     @= raw32

          if got_i == b1( 1 ):
            cur_pc  = cur_pc + ilen
            cur_off = cur_off + trunc( ilen, 6 )

      s.straddle_lane0_w @= str_l0
      s.straddle_lo16_w  @= str_lo16

    #---------------------------------------------------------------------
    # 3. FetchQueue Refill / Compaction & BPU Speculative Update Control
    #---------------------------------------------------------------------

    @update
    def up_f2d_ctrl():
      f2d_can_refill = (
        ( s.f2d.cnt == b4( 0 ) ) |
        ( ( ~s.launch_amo ) & ( s.f2d.cnt == s.disp_cnt ) )
      )
      refill_act = (
        ( ~s.flush_all ) & ( ~s.br_mispred ) &
        f2d_can_refill & ( ~s.launch_amo ) &
        ( ~s.wfi_stall ) & ( ~s.if_exc_hold )
      )
      s.refill_active_w @= refill_act

      s.f2d.flush       @= s.flush_all | s.br_mispred
      s.f2d.consume_cnt @= b4( 1 ) if s.launch_amo == b1( 1 ) else s.disp_cnt

      r_en   = b1( 0 )
      r_cnt  = b4( 0 )
      spec   = b1( 0 )
      exc0   = b1( 0 )
      exc_c0 = b6( 0 )
      exc_t0 = b64( 0 )

      if refill_act == b1( 1 ):
        if s.ptw_imem_fault == b1( 1 ):
          r_en   = b1( 1 )
          r_cnt  = b4( 1 )
          exc0   = b1( 1 )
          exc_c0 = s.ptw_fault_cause
          exc_t0 = s.ptw_fault_tval
        elif s.imem_err_resp_w == b1( 1 ):
          r_en   = b1( 1 )
          r_cnt  = b4( 1 )
          exc0   = b1( 1 )
          exc_c0 = b6( CAUSE_INST_ACCESS_FAULT )
          exc_t0 = s.if_va_out
        elif s.iperm.fault == b1( 1 ):
          r_en   = b1( 1 )
          r_cnt  = b4( 1 )
          exc0   = b1( 1 )
          exc_c0 = b6( CAUSE_INST_PAGE_FAULT )
          exc_t0 = s.if_va_out
        elif (
          s.iperm.tlb_ok & s.icache.byp_hit[ 0 ] &
          ( s.bpu.pred_cnt != b4( 0 ) )
        ):
          r_en  = b1( 1 )
          r_cnt = s.bpu.pred_cnt
          spec  = b1( 1 )

      s.f2d.refill_en  @= r_en
      s.f2d.refill_cnt @= r_cnt
      s.bpu.spec_en    @= spec

      for k in range( width ):
        if ( k == 0 ) & ( exc0 == b1( 1 ) ):
          s.f2d.refill_pc[ k ]          @= s.fetch_pc
          s.f2d.refill_raw[ k ]         @= b32( 0 )
          s.f2d.refill_pred_taken[ k ]  @= b1( 0 )
          s.f2d.refill_pred_target[ k ] @= s.fetch_pc
          s.f2d.refill_ghr[ k ]         @= s.bpu.ghr_out
          s.f2d.refill_ras_sp[ k ]      @= s.bpu.ras_sp_out
          s.f2d.refill_exc[ k ]         @= b1( 1 )
          s.f2d.refill_exc_cause[ k ]   @= exc_c0
          s.f2d.refill_exc_tval[ k ]    @= exc_t0
        else:
          s.f2d.refill_pc[ k ]          @= s.cand_pc_w[ k ]
          s.f2d.refill_raw[ k ]         @= s.cand_raw_w[ k ]
          s.f2d.refill_pred_taken[ k ]  @= s.bpu.pred_taken[ k ]
          s.f2d.refill_pred_target[ k ] @= s.bpu.pred_target[ k ]
          s.f2d.refill_ghr[ k ]         @= s.bpu.pred_ghr_snap[ k ]
          s.f2d.refill_ras_sp[ k ]      @= s.bpu.pred_rsp_snap[ k ]
          s.f2d.refill_exc[ k ]         @= b1( 0 )
          s.f2d.refill_exc_cause[ k ]   @= b6( 0 )
          s.f2d.refill_exc_tval[ k ]    @= b64( 0 )

    #---------------------------------------------------------------------
    # 4. Sequential Front-End State Update
    #---------------------------------------------------------------------

    @update_ff
    def up_fe_ff():
      if s.reset:
        init_pc = (
          s.reset_pc if s.reset_pc != b64( 0 )
          else b64( s.default_reset_pc )
        )
        s.fetch_pc      <<= init_pc
        s.if_epoch      <<= b2( 0 )
        s.if_wait_imem  <<= b1( 0 )
        s.if_fill_paddr <<= b64( 0 )
        s.if_hi_pending <<= b1( 0 )
        s.if_lo16       <<= b16( 0 )
        s.if_exc_hold   <<= b1( 0 )
      elif s.flush_all == b1( 1 ):
        s.if_hi_pending <<= b1( 0 )
        s.if_exc_hold   <<= b1( 0 )
        s.if_wait_imem  <<= b1( 0 )
        s.if_epoch      <<= s.if_epoch + b2( 1 )
        if s.trap_en == b1( 1 ):
          s.fetch_pc <<= s.trap_pc
        elif s.redirect_en == b1( 1 ):
          s.fetch_pc <<= s.redirect_pc
      elif s.br_mispred == b1( 1 ):
        s.fetch_pc      <<= s.br_mispred_tgt
        s.if_hi_pending <<= b1( 0 )
        s.if_exc_hold   <<= b1( 0 )
        s.if_wait_imem  <<= b1( 0 )
        s.if_epoch      <<= s.if_epoch + b2( 1 )
      else:
        if s.imem_val_resp_w | s.imem_err_resp_w:
          s.if_wait_imem <<= b1( 0 )

        if s.refill_active_w == b1( 1 ):
          if s.ptw_imem_fault | s.imem_err_resp_w | s.iperm.fault:
            s.if_hi_pending <<= b1( 0 )
            s.if_exc_hold   <<= b1( 1 )
          elif s.iperm.tlb_ok == b1( 1 ):
            if s.icache.byp_hit[ 0 ] == b1( 1 ):
              if s.if_hi_pending == b1( 1 ):
                s.if_hi_pending <<= b1( 0 )
                s.fetch_pc      <<= s.bpu.pred_next_pc
              else:
                if s.straddle_lane0_w == b1( 1 ):
                  s.if_lo16       <<= s.straddle_lo16_w
                  s.if_hi_pending <<= b1( 1 )
                if s.bpu.pred_cnt != b4( 0 ):
                  s.fetch_pc <<= s.bpu.pred_next_pc
            else:
              if s.imem_req_fire_w == b1( 1 ):
                s.if_wait_imem  <<= b1( 1 )
                s.if_fill_paddr <<= s.iperm.paddr & b64( 0xFFFFFFFFFFFFFFF8 )

"""
==========================================================================
FsmProcCtrl.py
==========================================================================
Control unit for the multi-cycle RV64GC FSM processor (`FsmProc`).

Implements the 15-state non-pipelined control FSM (delegating 3-level
Sv39 walks to `Sv39Ptw`), system/Zicsr privilege enforcement, unified
trap arbitration, and strictly acyclic `val`/`rdy` stream handshakes:
  - `up_req_out` drives downstream `imem.req.val`, `dmem.req.val`,
    `proc2mngr.val`, `mngr2proc.rdy`, `fpu.req_val`, and `tlb.flush_all`
    with zero dependency on incoming `rdy` / `mngr2proc.val` signals.
  - `up_exec_ctrl` computes next-state transitions, register-file/CSR
    write enables, LSU/FPU/PTW latch strobes, and trap requests that
    feed only sequential (`@update_ff`) logic.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ....isa.defs import (
  CAUSE_BREAKPOINT,
  CAUSE_ECALL_M,
  CAUSE_ECALL_S,
  CAUSE_ECALL_U,
  CAUSE_ILLEGAL_INST,
  CAUSE_INST_ACCESS_FAULT,
  CAUSE_INST_PAGE_FAULT,
  CAUSE_LOAD_ACCESS_FAULT,
  CAUSE_LOAD_MISALIGNED,
  CAUSE_LOAD_PAGE_FAULT,
  CAUSE_STORE_ACCESS_FAULT,
  CAUSE_STORE_MISALIGNED,
  CAUSE_STORE_PAGE_FAULT,
  CSR_MNGR2PROC,
  CSR_PROC2MNGR,
  OP_SYSTEM,
  PRIV_M,
  PRIV_S,
  PRIV_U,
)
from ....units.Sv39Ptw import PTW_REQ, PTW_WAIT

#-------------------------------------------------------------------------
# Core FSM States (5-bit)
#-------------------------------------------------------------------------

ST_FETCH_CHECK    = 0
ST_FETCH_REQ      = 1
ST_FETCH_WAIT     = 2
ST_FETCH_HI_XLATE = 3
ST_FETCH_HI_REQ   = 4
ST_FETCH_HI_WAIT  = 5
ST_PTW            = 6
ST_EXEC           = 8
ST_LSU_XLATE      = 9
ST_MEM_REQ        = 10
ST_MEM_WAIT       = 11
ST_AMO_WR_REQ     = 12
ST_AMO_WR_WAIT    = 13
ST_FPU_WAIT       = 14
ST_WFI            = 15

#-------------------------------------------------------------------------
# Datapath Control Mux Encodings
#-------------------------------------------------------------------------

# PC source select (3-bit)
PC_NEXT        = 0
PC_BR_TARGET   = 1
PC_JALR_TARGET = 2
PC_MRET        = 3
PC_SRET        = 4
PC_TRAP        = 5
PC_LSU_NEXT    = 6
PC_FPU_NEXT    = 7

# Integer RF write-data select (3-bit)
XRF_ALU        = 0
XRF_NEXT_PC    = 1
XRF_CSR        = 2
XRF_FPU        = 3
XRF_LOAD       = 4
XRF_SC_FAIL    = 5
XRF_SC_OK      = 6

# FP RF write-data select (1-bit)
FRF_FPU        = 0
FRF_LOAD       = 1

# Destination register index select (2-bit)
RD_DEC         = 0
RD_LSU         = 1
RD_FPU         = 2

# Trap tval select (3-bit)
TVAL_ZERO      = 0
TVAL_PC        = 1
TVAL_PC_PLUS2  = 2
TVAL_BAD_INST  = 3
TVAL_AMO_VA    = 4
TVAL_LSU_CUR   = 5
TVAL_LSU_BASE  = 6
TVAL_PTW       = 7

# DMEM request source select (2-bit)
DMEM_SEL_PTW      = 0
DMEM_SEL_LSU_FAST = 1
DMEM_SEL_MEM_R    = 2
DMEM_SEL_AMO_WR   = 3

# Raw instruction latch source select (2-bit)
RAW_FROM_IBUF     = 0
RAW_FROM_IMEM     = 1
RAW_HI_FROM_IBUF  = 2
RAW_HI_FROM_IMEM  = 3

#-------------------------------------------------------------------------
# FsmProcCtrl
#-------------------------------------------------------------------------

class FsmProcCtrl( Component ):

  def construct( s ):

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Stream handshakes (scalar val/rdy & error flags)
    s.imem_req_val   = OutPort( Bits1 )
    s.imem_req_rdy   = InPort ( Bits1 )
    s.imem_resp_val  = InPort ( Bits1 )
    s.imem_resp_rdy  = OutPort( Bits1 )
    s.imem_resp_err  = InPort ( Bits1 )

    s.dmem_req_val   = OutPort( Bits1 )
    s.dmem_req_rdy   = InPort ( Bits1 )
    s.dmem_resp_val  = InPort ( Bits1 )
    s.dmem_resp_rdy  = OutPort( Bits1 )
    s.dmem_resp_err  = InPort ( Bits1 )

    s.mngr2proc_val  = InPort ( Bits1 )
    s.mngr2proc_rdy  = OutPort( Bits1 )
    s.proc2mngr_val  = OutPort( Bits1 )
    s.proc2mngr_rdy  = InPort ( Bits1 )

    # Status inputs from FsmProcDpath
    s.dec_inst        = InPort( Bits32 )
    s.rvc_illegal     = InPort( Bits1  )
    s.dec_illegal     = InPort( Bits1  )
    s.dec_we_x        = InPort( Bits1  )
    s.dec_we_f        = InPort( Bits1  )
    s.dec_is_br       = InPort( Bits1  )
    s.dec_is_jal      = InPort( Bits1  )
    s.dec_is_jalr     = InPort( Bits1  )
    s.dec_is_load     = InPort( Bits1  )
    s.dec_is_store    = InPort( Bits1  )
    s.dec_is_lr       = InPort( Bits1  )
    s.dec_is_sc       = InPort( Bits1  )
    s.dec_is_amo      = InPort( Bits1  )
    s.dec_is_fpu      = InPort( Bits1  )
    s.dec_is_fence_i  = InPort( Bits1  )
    s.dec_is_system   = InPort( Bits1  )
    s.br_taken        = InPort( Bits1  )
    s.align_mis       = InPort( Bits1  )

    s.csr_priv        = InPort( Bits2  )
    s.csr_rvalid      = InPort( Bits1  )
    s.csr_ro_csr      = InPort( Bits1  )
    s.csr_tvm         = InPort( Bits1  )
    s.csr_tw          = InPort( Bits1  )
    s.csr_tsr         = InPort( Bits1  )
    s.csr_irq_pending = InPort( Bits1  )
    s.csr_irq_cause   = InPort( Bits6  )
    s.csr_wfi_wake    = InPort( Bits1  )

    s.mmu_tlb_ok      = InPort( Bits1  )
    s.mmu_need_walk   = InPort( Bits1  )
    s.mmu_fault       = InPort( Bits1  )
    s.ibuf_hit        = InPort( Bits1  )
    s.ibuf_straddle   = InPort( Bits1  )
    s.imem_straddle   = InPort( Bits1  )
    s.sc_will_fail    = InPort( Bits1  )

    s.ptw_state       = InPort( Bits2  )
    s.ptw_done_ok     = InPort( Bits1  )
    s.ptw_done_fault  = InPort( Bits1  )
    s.ptw_fault_cause = InPort( Bits6  )

    s.lsu_split_r     = InPort( Bits1  )
    s.lsu_is_store_r  = InPort( Bits1  )
    s.lsu_is_fp_r     = InPort( Bits1  )
    s.lsu_is_lr_r     = InPort( Bits1  )
    s.lsu_is_sc_r     = InPort( Bits1  )
    s.lsu_is_amo_r    = InPort( Bits1  )
    s.lsu_last_byte   = InPort( Bits1  )

    s.fpu_resp_val    = InPort( Bits1  )
    s.fpu_to_int_r    = InPort( Bits1  )

    # Control outputs to FsmProcDpath (request-phase, acyclic)
    s.state_out       = OutPort( Bits5 )
    s.imem_req_fast   = OutPort( Bits1 )
    s.dmem_req_sel    = OutPort( Bits2 )
    s.fpu_req_val     = OutPort( Bits1 )
    s.tlb_flush_all   = OutPort( Bits1 )

    # Control outputs to FsmProcDpath (sequential write/latch strobes)
    s.pc_en           = OutPort( Bits1 )
    s.pc_sel          = OutPort( Bits3 )

    s.xrf_wen         = OutPort( Bits1 )
    s.xrf_wsel        = OutPort( Bits3 )
    s.frf_wen         = OutPort( Bits1 )
    s.frf_wsel        = OutPort( Bits1 )
    s.rd_sel          = OutPort( Bits2 )

    s.csr_wen         = OutPort( Bits1 )
    s.csr_mret_en     = OutPort( Bits1 )
    s.csr_sret_en     = OutPort( Bits1 )
    s.csr_fs_dirty    = OutPort( Bits1 )
    s.csr_fflags_en   = OutPort( Bits1 )
    s.csr_trap_en     = OutPort( Bits1 )
    s.csr_trap_is_irq = OutPort( Bits1 )
    s.csr_trap_cause  = OutPort( Bits6 )
    s.trap_tval_sel   = OutPort( Bits3 )

    s.ptw_start       = OutPort( Bits1 )

    s.fetch_paddr_en  = OutPort( Bits1 )
    s.ibuf_load_en    = OutPort( Bits1 )
    s.ibuf_inval_en   = OutPort( Bits1 )
    s.fetch_lo16_en   = OutPort( Bits1 )
    s.fetch_lo16_imem = OutPort( Bits1 )
    s.raw_inst_en     = OutPort( Bits1 )
    s.raw_inst_sel    = OutPort( Bits2 )

    s.lsu_init_en     = OutPort( Bits1 )
    s.lsu_mem_latch   = OutPort( Bits1 )
    s.lsu_split_step  = OutPort( Bits1 )
    s.amo_latch_old   = OutPort( Bits1 )
    s.lr_set_en       = OutPort( Bits1 )
    s.lr_clr_en       = OutPort( Bits1 )
    s.lr_clr_if_match = OutPort( Bits1 )

    s.fpu_latch_en    = OutPort( Bits1 )
    s.commit_en       = OutPort( Bits1 )

    #---------------------------------------------------------------------
    # State Registers & Next-State Wires
    #---------------------------------------------------------------------

    s.state_r         = Wire( Bits5 )
    s.ptw_ret_state_r = Wire( Bits5 )
    s.next_state      = Wire( Bits5 )
    s.ptw_ret_we      = Wire( Bits1 )
    s.ptw_ret_next    = Wire( Bits5 )

    #---------------------------------------------------------------------
    # 0. Registered State Output (Layer 0 — zero combinational inputs)
    #---------------------------------------------------------------------

    @update
    def up_state_out():
      s.state_out @= s.state_r

    #---------------------------------------------------------------------
    # 1. Acyclic Stream / Unit Request Drive
    #    (Never reads imem.req.rdy, dmem.req.rdy, proc2mngr.rdy,
    #     mngr2proc.val, or fpu.resp_val.)
    #---------------------------------------------------------------------

    @update
    def up_req_out():
      st = s.state_r

      # Instruction memory request & response ready
      imem_fast = (
        ( ( ~s.reset ) & ( st == b5( ST_FETCH_CHECK ) ) &
          ( ~s.csr_irq_pending ) & s.mmu_tlb_ok & ( ~s.ibuf_hit ) ) |
        ( ( ~s.reset ) & ( st == b5( ST_FETCH_HI_XLATE ) ) &
          s.mmu_tlb_ok & ( ~s.ibuf_hit ) )
      )
      imem_req = (
        imem_fast |
        ( ( ~s.reset ) & ( st == b5( ST_FETCH_REQ ) ) ) |
        ( ( ~s.reset ) & ( st == b5( ST_FETCH_HI_REQ ) ) )
      )
      s.imem_req_val  @= imem_req
      s.imem_req_fast @= imem_fast
      s.imem_resp_rdy @= (
        b1( 1 )
        if ( st == b5( ST_FETCH_WAIT ) ) | ( st == b5( ST_FETCH_HI_WAIT ) )
        else b1( 0 )
      )

      # Data memory request (shared by Sv39Ptw, LSU, and AMO)
      dmem_val = b1( 0 )
      dmem_sel = b2( DMEM_SEL_MEM_R )
      if ( ~s.reset ) & ( st == b5( ST_PTW ) ) & \
         ( s.ptw_state == b2( PTW_REQ ) ):
        dmem_val = b1( 1 )
        dmem_sel = b2( DMEM_SEL_PTW )
      elif ( ~s.reset ) & ( st == b5( ST_LSU_XLATE ) ) & \
           s.mmu_tlb_ok & ( ~s.sc_will_fail ):
        dmem_val = b1( 1 )
        dmem_sel = b2( DMEM_SEL_LSU_FAST )
      elif ( ~s.reset ) & ( st == b5( ST_MEM_REQ ) ):
        dmem_val = b1( 1 )
        dmem_sel = b2( DMEM_SEL_MEM_R )
      elif ( ~s.reset ) & ( st == b5( ST_AMO_WR_REQ ) ):
        dmem_val = b1( 1 )
        dmem_sel = b2( DMEM_SEL_AMO_WR )

      s.dmem_req_val  @= dmem_val
      s.dmem_req_sel  @= dmem_sel
      s.dmem_resp_rdy @= (
        b1( 1 )
        if ( ( st == b5( ST_PTW ) ) & ( s.ptw_state == b2( PTW_WAIT ) ) ) |
           ( st == b5( ST_MEM_WAIT ) ) | ( st == b5( ST_AMO_WR_WAIT ) )
        else b1( 0 )
      )

      # FPU launch strobe (valid non-illegal FP op in ST_EXEC)
      s.fpu_req_val @= (
        b1( 1 ) if ( st == b5( ST_EXEC ) ) & s.dec_is_fpu else b1( 0 )
      )

      # SFENCE.VMA TLB flush
      inst = s.dec_inst
      is_sfence = (
        ( st == b5( ST_EXEC ) ) & ( ~s.rvc_illegal ) &
        ( inst[ 0:7 ]   == b7( OP_SYSTEM ) ) &
        ( inst[ 12:15 ] == b3( 0 ) ) &
        ( inst[ 7:12 ]  == b5( 0 ) ) &
        ( inst[ 25:32 ] == b7( 0x09 ) ) &
        ( ( s.csr_priv == b2( PRIV_M ) ) |
          ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tvm == b1( 0 ) ) ) )
      )
      s.tlb_flush_all @= b1( 1 ) if is_sfence else b1( 0 )

      # Manager stream handshakes (mngr2proc / proc2mngr)
      csr_f3 = inst[ 12:15 ]
      csr_r1 = inst[ 15:20 ]
      csr_ad = inst[ 20:32 ]
      csr_op = (
        ( ~s.reset ) & ( st == b5( ST_EXEC ) ) & ( ~s.rvc_illegal ) &
        ( inst[ 0:7 ] == b7( OP_SYSTEM ) ) &
        ( csr_f3 != b3( 0 ) ) & ( csr_f3 != b3( 4 ) ) & s.csr_rvalid
      )
      csr_wr = ( csr_f3[ 0:2 ] == b2( 1 ) ) | ( csr_r1 != b5( 0 ) )
      s.mngr2proc_rdy @= (
        csr_op & ( ~csr_wr ) & ( csr_ad == b12( CSR_MNGR2PROC ) )
      )
      s.proc2mngr_val @= csr_op & csr_wr & ( csr_ad == b12( CSR_PROC2MNGR ) )

    #---------------------------------------------------------------------
    # 2. Next-State, Datapath Control & Trap Arbitration
    #---------------------------------------------------------------------

    @update
    def up_exec_ctrl():
      st = s.state_r

      next_st         = st
      ptw_ret_we      = b1( 0 )
      ptw_ret_next    = s.ptw_ret_state_r

      pc_en           = b1( 0 )
      pc_sel          = b3( PC_NEXT )

      xrf_wen         = b1( 0 )
      xrf_wsel        = b3( XRF_ALU )
      frf_wen         = b1( 0 )
      frf_wsel        = b1( FRF_FPU )
      rd_sel          = b2( RD_DEC )

      csr_wen         = b1( 0 )
      csr_mret_en     = b1( 0 )
      csr_sret_en     = b1( 0 )
      csr_fs_dirty    = b1( 0 )
      csr_fflags_en   = b1( 0 )
      do_trap         = b1( 0 )
      trap_is_irq     = b1( 0 )
      trap_cause      = b6( 0 )
      trap_tval_sel   = b3( TVAL_ZERO )

      ptw_start       = b1( 0 )

      fetch_paddr_en  = b1( 0 )
      ibuf_load_en    = b1( 0 )
      ibuf_inval_en   = b1( 0 )
      fetch_lo16_en   = b1( 0 )
      fetch_lo16_imem = b1( 0 )
      raw_inst_en     = b1( 0 )
      raw_inst_sel    = b2( RAW_FROM_IBUF )

      lsu_init_en     = b1( 0 )
      lsu_mem_latch   = b1( 0 )
      lsu_split_step  = b1( 0 )
      amo_latch_old   = b1( 0 )
      lr_set_en       = b1( 0 )
      lr_clr_en       = b1( 0 )
      lr_clr_if_match = b1( 0 )

      fpu_latch_en    = b1( 0 )
      commit_en       = b1( 0 )

      # ST_FETCH_CHECK: IRQ -> Sv39 ITLB -> ibuf / imem

      if st == b5( ST_FETCH_CHECK ):
        if s.csr_irq_pending == b1( 1 ):
          do_trap       = b1( 1 )
          trap_is_irq   = b1( 1 )
          trap_cause    = s.csr_irq_cause
          trap_tval_sel = b3( TVAL_ZERO )
        elif s.mmu_fault == b1( 1 ):
          do_trap       = b1( 1 )
          trap_cause    = b6( CAUSE_INST_PAGE_FAULT )
          trap_tval_sel = b3( TVAL_PC )
        elif s.mmu_need_walk == b1( 1 ):
          ptw_start    = b1( 1 )
          ptw_ret_we   = b1( 1 )
          ptw_ret_next = b5( ST_FETCH_CHECK )
          next_st      = b5( ST_PTW )
        elif s.ibuf_hit == b1( 1 ):
          if s.ibuf_straddle == b1( 1 ):
            fetch_lo16_en   = b1( 1 )
            fetch_lo16_imem = b1( 0 )
            next_st         = b5( ST_FETCH_HI_XLATE )
          else:
            raw_inst_en  = b1( 1 )
            raw_inst_sel = b2( RAW_FROM_IBUF )
            next_st      = b5( ST_EXEC )
        else:
          fetch_paddr_en = b1( 1 )
          next_st = (
            b5( ST_FETCH_WAIT ) if s.imem_req_rdy else b5( ST_FETCH_REQ )
          )

      # ST_FETCH_REQ / ST_FETCH_WAIT

      elif st == b5( ST_FETCH_REQ ):
        if s.imem_req_rdy == b1( 1 ):
          next_st = b5( ST_FETCH_WAIT )

      elif st == b5( ST_FETCH_WAIT ):
        if s.imem_resp_val == b1( 1 ):
          if s.imem_resp_err == b1( 1 ):
            do_trap       = b1( 1 )
            trap_cause    = b6( CAUSE_INST_ACCESS_FAULT )
            trap_tval_sel = b3( TVAL_PC )
          else:
            ibuf_load_en = b1( 1 )
            if s.imem_straddle == b1( 1 ):
              fetch_lo16_en   = b1( 1 )
              fetch_lo16_imem = b1( 1 )
              next_st         = b5( ST_FETCH_HI_XLATE )
            else:
              raw_inst_en  = b1( 1 )
              raw_inst_sel = b2( RAW_FROM_IMEM )
              next_st      = b5( ST_EXEC )

      # ST_FETCH_HI_XLATE / REQ / WAIT (straddling 32-bit inst at pc+2)

      elif st == b5( ST_FETCH_HI_XLATE ):
        if s.mmu_fault == b1( 1 ):
          do_trap       = b1( 1 )
          trap_cause    = b6( CAUSE_INST_PAGE_FAULT )
          trap_tval_sel = b3( TVAL_PC_PLUS2 )
        elif s.mmu_need_walk == b1( 1 ):
          ptw_start    = b1( 1 )
          ptw_ret_we   = b1( 1 )
          ptw_ret_next = b5( ST_FETCH_HI_XLATE )
          next_st      = b5( ST_PTW )
        elif s.ibuf_hit == b1( 1 ):
          raw_inst_en  = b1( 1 )
          raw_inst_sel = b2( RAW_HI_FROM_IBUF )
          next_st      = b5( ST_EXEC )
        else:
          fetch_paddr_en = b1( 1 )
          next_st = (
            b5( ST_FETCH_HI_WAIT ) if s.imem_req_rdy
            else b5( ST_FETCH_HI_REQ )
          )

      elif st == b5( ST_FETCH_HI_REQ ):
        if s.imem_req_rdy == b1( 1 ):
          next_st = b5( ST_FETCH_HI_WAIT )

      elif st == b5( ST_FETCH_HI_WAIT ):
        if s.imem_resp_val == b1( 1 ):
          if s.imem_resp_err == b1( 1 ):
            do_trap       = b1( 1 )
            trap_cause    = b6( CAUSE_INST_ACCESS_FAULT )
            trap_tval_sel = b3( TVAL_PC_PLUS2 )
          else:
            ibuf_load_en = b1( 1 )
            raw_inst_en  = b1( 1 )
            raw_inst_sel = b2( RAW_HI_FROM_IMEM )
            next_st      = b5( ST_EXEC )

      # ST_PTW: Hardware 3-level Sv39 PTW (handled by Sv39Ptw subunit)

      elif st == b5( ST_PTW ):
        if s.ptw_done_ok == b1( 1 ):
          next_st = s.ptw_ret_state_r
        elif s.ptw_done_fault == b1( 1 ):
          do_trap       = b1( 1 )
          trap_cause    = s.ptw_fault_cause
          trap_tval_sel = b3( TVAL_PTW )

      # ST_EXEC: Execute Decoded Instruction

      elif st == b5( ST_EXEC ):
        if s.dec_illegal == b1( 1 ):
          do_trap       = b1( 1 )
          trap_cause    = b6( CAUSE_ILLEGAL_INST )
          trap_tval_sel = b3( TVAL_BAD_INST )

        elif s.dec_is_br == b1( 1 ):
          pc_en     = b1( 1 )
          pc_sel    = b3( PC_BR_TARGET ) if s.br_taken else b3( PC_NEXT )
          commit_en = b1( 1 )
          next_st   = b5( ST_FETCH_CHECK )

        elif s.dec_is_jal == b1( 1 ):
          xrf_wen   = b1( 1 )
          xrf_wsel  = b3( XRF_NEXT_PC )
          rd_sel    = b2( RD_DEC )
          pc_en     = b1( 1 )
          pc_sel    = b3( PC_BR_TARGET )
          commit_en = b1( 1 )
          next_st   = b5( ST_FETCH_CHECK )

        elif s.dec_is_jalr == b1( 1 ):
          xrf_wen   = b1( 1 )
          xrf_wsel  = b3( XRF_NEXT_PC )
          rd_sel    = b2( RD_DEC )
          pc_en     = b1( 1 )
          pc_sel    = b3( PC_JALR_TARGET )
          commit_en = b1( 1 )
          next_st   = b5( ST_FETCH_CHECK )

        elif s.dec_is_load | s.dec_is_store:
          lsu_init_en = b1( 1 )
          next_st     = b5( ST_LSU_XLATE )

        elif s.dec_is_lr | s.dec_is_sc | s.dec_is_amo:
          if s.align_mis == b1( 1 ):
            do_trap       = b1( 1 )
            trap_cause    = (
              b6( CAUSE_LOAD_MISALIGNED ) if s.dec_is_lr
              else b6( CAUSE_STORE_MISALIGNED )
            )
            trap_tval_sel = b3( TVAL_AMO_VA )
          else:
            lsu_init_en = b1( 1 )
            next_st     = b5( ST_LSU_XLATE )

        elif s.dec_is_fpu == b1( 1 ):
          if s.fpu_resp_val == b1( 1 ):
            rd_sel = b2( RD_DEC )
            if s.dec_we_x == b1( 1 ):
              xrf_wen  = b1( 1 )
              xrf_wsel = b3( XRF_FPU )
            else:
              frf_wen      = b1( 1 )
              frf_wsel     = b1( FRF_FPU )
              csr_fs_dirty = b1( 1 )
            csr_fflags_en = b1( 1 )
            pc_en         = b1( 1 )
            pc_sel        = b3( PC_NEXT )
            commit_en     = b1( 1 )
            next_st       = b5( ST_FETCH_CHECK )
          else:
            fpu_latch_en = b1( 1 )
            next_st      = b5( ST_FPU_WAIT )

        elif s.dec_is_fence_i == b1( 1 ):
          ibuf_inval_en = b1( 1 )
          pc_en         = b1( 1 )
          pc_sel        = b3( PC_NEXT )
          commit_en     = b1( 1 )
          next_st       = b5( ST_FETCH_CHECK )

        elif s.dec_is_system == b1( 1 ):
          inst   = s.dec_inst
          rd     = inst[ 7:12 ]
          funct3 = inst[ 12:15 ]
          rs1    = inst[ 15:20 ]
          funct7 = inst[ 25:32 ]
          csr_ad = inst[ 20:32 ]

          if funct3 == b3( 0 ):
            if inst == b32( 0x00000073 ):
              # ECALL
              do_trap       = b1( 1 )
              trap_tval_sel = b3( TVAL_ZERO )
              if s.csr_priv == b2( PRIV_U ):
                trap_cause = b6( CAUSE_ECALL_U )
              elif s.csr_priv == b2( PRIV_S ):
                trap_cause = b6( CAUSE_ECALL_S )
              else:
                trap_cause = b6( CAUSE_ECALL_M )
            elif inst == b32( 0x00100073 ):
              # EBREAK
              do_trap       = b1( 1 )
              trap_cause    = b6( CAUSE_BREAKPOINT )
              trap_tval_sel = b3( TVAL_PC )
            elif inst == b32( 0x30200073 ):
              # MRET
              if s.csr_priv != b2( PRIV_M ):
                do_trap       = b1( 1 )
                trap_cause    = b6( CAUSE_ILLEGAL_INST )
                trap_tval_sel = b3( TVAL_BAD_INST )
              else:
                csr_mret_en = b1( 1 )
                pc_en       = b1( 1 )
                pc_sel      = b3( PC_MRET )
                lr_clr_en   = b1( 1 )
                commit_en   = b1( 1 )
                next_st     = b5( ST_FETCH_CHECK )
            elif inst == b32( 0x10200073 ):
              # SRET
              if ( s.csr_priv == b2( PRIV_U ) ) | \
                 ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tsr == b1( 1 ) ) ):
                do_trap       = b1( 1 )
                trap_cause    = b6( CAUSE_ILLEGAL_INST )
                trap_tval_sel = b3( TVAL_BAD_INST )
              else:
                csr_sret_en = b1( 1 )
                pc_en       = b1( 1 )
                pc_sel      = b3( PC_SRET )
                lr_clr_en   = b1( 1 )
                commit_en   = b1( 1 )
                next_st     = b5( ST_FETCH_CHECK )
            elif inst == b32( 0x10500073 ):
              # WFI
              if ( s.csr_priv == b2( PRIV_U ) ) | \
                 ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tw == b1( 1 ) ) ):
                do_trap       = b1( 1 )
                trap_cause    = b6( CAUSE_ILLEGAL_INST )
                trap_tval_sel = b3( TVAL_BAD_INST )
              else:
                pc_en     = b1( 1 )
                pc_sel    = b3( PC_NEXT )
                commit_en = b1( 1 )
                next_st   = b5( ST_WFI )
            elif ( funct7 == b7( 0x09 ) ) & ( rd == b5( 0 ) ):
              # SFENCE.VMA
              if ( s.csr_priv == b2( PRIV_U ) ) | \
                 ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tvm == b1( 1 ) ) ):
                do_trap       = b1( 1 )
                trap_cause    = b6( CAUSE_ILLEGAL_INST )
                trap_tval_sel = b3( TVAL_BAD_INST )
              else:
                ibuf_inval_en = b1( 1 )
                pc_en         = b1( 1 )
                pc_sel        = b3( PC_NEXT )
                commit_en     = b1( 1 )
                next_st       = b5( ST_FETCH_CHECK )
            else:
              do_trap       = b1( 1 )
              trap_cause    = b6( CAUSE_ILLEGAL_INST )
              trap_tval_sel = b3( TVAL_BAD_INST )

          elif funct3 == b3( 4 ):
            do_trap       = b1( 1 )
            trap_cause    = b6( CAUSE_ILLEGAL_INST )
            trap_tval_sel = b3( TVAL_BAD_INST )

          else:
            # Zicsr
            do_wr = ( funct3[ 0:2 ] == b2( 1 ) ) | ( rs1 != b5( 0 ) )
            if ( s.csr_rvalid == b1( 0 ) ) | ( do_wr & s.csr_ro_csr ):
              do_trap       = b1( 1 )
              trap_cause    = b6( CAUSE_ILLEGAL_INST )
              trap_tval_sel = b3( TVAL_BAD_INST )
            else:
              mngr_stall = (
                ( ( csr_ad == b12( CSR_MNGR2PROC ) ) & ( ~s.mngr2proc_val ) ) |
                ( do_wr & ( csr_ad == b12( CSR_PROC2MNGR ) ) &
                  ( ~s.proc2mngr_rdy ) )
              )
              if mngr_stall == b1( 0 ):
                xrf_wen   = b1( 1 )
                xrf_wsel  = b3( XRF_CSR )
                rd_sel    = b2( RD_DEC )
                csr_wen   = do_wr
                pc_en     = b1( 1 )
                pc_sel    = b3( PC_NEXT )
                commit_en = b1( 1 )
                next_st   = b5( ST_FETCH_CHECK )

        else:
          # Integer ALU / M-ext / LUI / AUIPC / FENCE
          xrf_wen   = s.dec_we_x
          xrf_wsel  = b3( XRF_ALU )
          rd_sel    = b2( RD_DEC )
          pc_en     = b1( 1 )
          pc_sel    = b3( PC_NEXT )
          commit_en = b1( 1 )
          next_st   = b5( ST_FETCH_CHECK )

      # ST_LSU_XLATE: Translate data address -> issue dmem or PTW

      elif st == b5( ST_LSU_XLATE ):
        is_st_kind = s.lsu_is_store_r | s.lsu_is_sc_r | s.lsu_is_amo_r
        if s.mmu_fault == b1( 1 ):
          do_trap       = b1( 1 )
          trap_cause    = (
            b6( CAUSE_STORE_PAGE_FAULT ) if is_st_kind
            else b6( CAUSE_LOAD_PAGE_FAULT )
          )
          trap_tval_sel = b3( TVAL_LSU_CUR )
        elif s.mmu_need_walk == b1( 1 ):
          ptw_start    = b1( 1 )
          ptw_ret_we   = b1( 1 )
          ptw_ret_next = b5( ST_LSU_XLATE )
          next_st      = b5( ST_PTW )
        elif s.sc_will_fail == b1( 1 ):
          lr_clr_en = b1( 1 )
          xrf_wen   = b1( 1 )
          xrf_wsel  = b3( XRF_SC_FAIL )
          rd_sel    = b2( RD_LSU )
          pc_en     = b1( 1 )
          pc_sel    = b3( PC_LSU_NEXT )
          commit_en = b1( 1 )
          next_st   = b5( ST_FETCH_CHECK )
        else:
          lsu_mem_latch = b1( 1 )
          next_st = (
            b5( ST_MEM_WAIT ) if s.dmem_req_rdy else b5( ST_MEM_REQ )
          )

      # ST_MEM_REQ / ST_MEM_WAIT

      elif st == b5( ST_MEM_REQ ):
        if s.dmem_req_rdy == b1( 1 ):
          next_st = b5( ST_MEM_WAIT )

      elif st == b5( ST_MEM_WAIT ):
        if s.dmem_resp_val == b1( 1 ):
          is_st_kind = s.lsu_is_store_r | s.lsu_is_sc_r | s.lsu_is_amo_r
          if s.dmem_resp_err == b1( 1 ):
            do_trap       = b1( 1 )
            trap_cause    = (
              b6( CAUSE_STORE_ACCESS_FAULT ) if is_st_kind
              else b6( CAUSE_LOAD_ACCESS_FAULT )
            )
            trap_tval_sel = b3( TVAL_LSU_CUR )
          elif s.lsu_split_r == b1( 1 ):
            if s.lsu_is_store_r == b1( 1 ):
              lr_clr_if_match = b1( 1 )
            if s.lsu_last_byte == b1( 0 ):
              lsu_split_step = b1( 1 )
              next_st        = b5( ST_LSU_XLATE )
            else:
              if s.lsu_is_store_r == b1( 0 ):
                rd_sel = b2( RD_LSU )
                if s.lsu_is_fp_r == b1( 1 ):
                  frf_wen      = b1( 1 )
                  frf_wsel     = b1( FRF_LOAD )
                  csr_fs_dirty = b1( 1 )
                else:
                  xrf_wen  = b1( 1 )
                  xrf_wsel = b3( XRF_LOAD )
              pc_en     = b1( 1 )
              pc_sel    = b3( PC_LSU_NEXT )
              commit_en = b1( 1 )
              next_st   = b5( ST_FETCH_CHECK )
          elif s.lsu_is_amo_r == b1( 1 ):
            amo_latch_old = b1( 1 )
            next_st       = b5( ST_AMO_WR_REQ )
          else:
            if s.lsu_is_sc_r == b1( 1 ):
              lr_clr_en = b1( 1 )
              xrf_wen   = b1( 1 )
              xrf_wsel  = b3( XRF_SC_OK )
              rd_sel    = b2( RD_LSU )
            elif s.lsu_is_store_r == b1( 1 ):
              lr_clr_if_match = b1( 1 )
            else:
              if s.lsu_is_lr_r == b1( 1 ):
                lr_set_en = b1( 1 )
              rd_sel = b2( RD_LSU )
              if s.lsu_is_fp_r == b1( 1 ):
                frf_wen      = b1( 1 )
                frf_wsel     = b1( FRF_LOAD )
                csr_fs_dirty = b1( 1 )
              else:
                xrf_wen  = b1( 1 )
                xrf_wsel = b3( XRF_LOAD )
            pc_en     = b1( 1 )
            pc_sel    = b3( PC_LSU_NEXT )
            commit_en = b1( 1 )
            next_st   = b5( ST_FETCH_CHECK )

      # ST_AMO_WR_REQ / ST_AMO_WR_WAIT

      elif st == b5( ST_AMO_WR_REQ ):
        if s.dmem_req_rdy == b1( 1 ):
          next_st = b5( ST_AMO_WR_WAIT )

      elif st == b5( ST_AMO_WR_WAIT ):
        if s.dmem_resp_val == b1( 1 ):
          if s.dmem_resp_err == b1( 1 ):
            do_trap       = b1( 1 )
            trap_cause    = b6( CAUSE_STORE_ACCESS_FAULT )
            trap_tval_sel = b3( TVAL_LSU_BASE )
          else:
            lr_clr_en = b1( 1 )
            xrf_wen   = b1( 1 )
            xrf_wsel  = b3( XRF_LOAD )
            rd_sel    = b2( RD_LSU )
            pc_en     = b1( 1 )
            pc_sel    = b3( PC_LSU_NEXT )
            commit_en = b1( 1 )
            next_st   = b5( ST_FETCH_CHECK )

      # ST_FPU_WAIT: Multi-cycle FDIV / FSQRT completion

      elif st == b5( ST_FPU_WAIT ):
        if s.fpu_resp_val == b1( 1 ):
          rd_sel = b2( RD_FPU )
          if s.fpu_to_int_r == b1( 1 ):
            xrf_wen  = b1( 1 )
            xrf_wsel = b3( XRF_FPU )
          else:
            frf_wen      = b1( 1 )
            frf_wsel     = b1( FRF_FPU )
            csr_fs_dirty = b1( 1 )
          csr_fflags_en = b1( 1 )
          pc_en         = b1( 1 )
          pc_sel        = b3( PC_FPU_NEXT )
          commit_en     = b1( 1 )
          next_st       = b5( ST_FETCH_CHECK )

      # ST_WFI: Wait For Interrupt

      elif st == b5( ST_WFI ):
        if s.csr_wfi_wake == b1( 1 ):
          next_st = b5( ST_FETCH_CHECK )

      else:
        next_st = b5( ST_FETCH_CHECK )

      # Unified Trap Override
      if do_trap == b1( 1 ):
        pc_en     = b1( 1 )
        pc_sel    = b3( PC_TRAP )
        lr_clr_en = b1( 1 )
        next_st   = b5( ST_FETCH_CHECK )

      s.next_state      @= next_st
      s.ptw_ret_we      @= ptw_ret_we
      s.ptw_ret_next    @= ptw_ret_next

      s.pc_en           @= pc_en
      s.pc_sel          @= pc_sel

      s.xrf_wen         @= xrf_wen
      s.xrf_wsel        @= xrf_wsel
      s.frf_wen         @= frf_wen
      s.frf_wsel        @= frf_wsel
      s.rd_sel          @= rd_sel

      s.csr_wen         @= csr_wen
      s.csr_mret_en     @= csr_mret_en
      s.csr_sret_en     @= csr_sret_en
      s.csr_fs_dirty    @= csr_fs_dirty
      s.csr_fflags_en   @= csr_fflags_en
      s.csr_trap_en     @= do_trap
      s.csr_trap_is_irq @= trap_is_irq
      s.csr_trap_cause  @= trap_cause
      s.trap_tval_sel   @= trap_tval_sel

      s.ptw_start       @= ptw_start

      s.fetch_paddr_en  @= fetch_paddr_en
      s.ibuf_load_en    @= ibuf_load_en
      s.ibuf_inval_en   @= ibuf_inval_en
      s.fetch_lo16_en   @= fetch_lo16_en
      s.fetch_lo16_imem @= fetch_lo16_imem
      s.raw_inst_en     @= raw_inst_en
      s.raw_inst_sel    @= raw_inst_sel

      s.lsu_init_en     @= lsu_init_en
      s.lsu_mem_latch   @= lsu_mem_latch
      s.lsu_split_step  @= lsu_split_step
      s.amo_latch_old   @= amo_latch_old
      s.lr_set_en       @= lr_set_en
      s.lr_clr_en       @= lr_clr_en
      s.lr_clr_if_match @= lr_clr_if_match

      s.fpu_latch_en    @= fpu_latch_en
      s.commit_en       @= commit_en

    #---------------------------------------------------------------------
    # 3. Sequential State Registers
    #---------------------------------------------------------------------

    @update_ff
    def up_ctrl_ff():
      if s.reset:
        s.state_r         <<= b5( ST_FETCH_CHECK )
        s.ptw_ret_state_r <<= b5( ST_FETCH_CHECK )
      else:
        s.state_r <<= s.next_state
        if s.ptw_ret_we == b1( 1 ):
          s.ptw_ret_state_r <<= s.ptw_ret_next

"""
==========================================================================
InOrderProcCtrl.py
==========================================================================
Control unit for the 5-stage pipelined single-issue RV64GC processor
(`InOrderProc`).

Implements:
  - Pipeline stage valid registers (`IF/ID`, `ID/EX`, `EX/MEM`, `MEM/WB`),
    LSU sub-FSM (`LSU_IDLE`..`LSU_AMO_WR_WAIT`), shared PTW owner bit,
    WFI stall state, IF fetch-wait / straddle / fault-hold flags, and
    iterative FPU drain tracking.
  - Full hazard & stall detection (load-use stall, serializing ID stall,
    MEM/LSU/PTW stall, WB dmem-wait stall).
  - Strictly acyclic `val`/`rdy` handshakes (`imem`, `dmem`, `mngr2proc`,
    `proc2mngr`), `fpu.req_val`, and `itlb`/`dtlb` flush & refill enables.
  - Unified commit, trap, MRET/SRET, interrupt, and misprediction squash
    arbitration.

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
  CAUSE_LOAD_ACCESS_FAULT,
  CAUSE_STORE_ACCESS_FAULT,
  CSR_MNGR2PROC,
  CSR_PROC2MNGR,
  OP_MISC_MEM,
  OP_SYSTEM,
  PRIV_M,
  PRIV_S,
  PRIV_U,
)
from ....units.Sv39Ptw import PTW_IDLE, PTW_REQ

#-------------------------------------------------------------------------
# LSU Sub-FSM & Mux Encodings
#-------------------------------------------------------------------------

LSU_IDLE        = 0
LSU_SPLIT_WAIT  = 1
LSU_AMO_RD_WAIT = 2
LSU_AMO_WR_REQ  = 3
LSU_AMO_WR_WAIT = 4

DMEM_SEL_PTW    = 0
DMEM_SEL_AMO_WR = 1
DMEM_SEL_LSU    = 2

# Trap / Redirect PC select (3-bit)
REDIR_NONE      = 0
REDIR_ID_NEXT   = 1
REDIR_MRET      = 2
REDIR_SRET      = 3
REDIR_TRAP      = 4

# Trap EPC select (2-bit)
EPC_ARCH_PC     = 0
EPC_WB_PC       = 1
EPC_ID_PC       = 2
EPC_WB_NEXT_PC  = 3

# Trap TVAL select (3-bit)
TVAL_ZERO       = 0
TVAL_WB         = 1
TVAL_ID_EXC     = 2
TVAL_ID_BAD     = 3
TVAL_ID_PC      = 4

#-------------------------------------------------------------------------
# InOrderProcCtrl
#-------------------------------------------------------------------------

class InOrderProcCtrl( Component ):

  def construct( s ):

    #---------------------------------------------------------------------
    # Interface — External Stream Handshakes
    #---------------------------------------------------------------------

    s.imem_req_val     = OutPort( Bits1 )
    s.imem_req_rdy     = InPort ( Bits1 )
    s.imem_resp_val    = InPort ( Bits1 )
    s.imem_resp_rdy    = OutPort( Bits1 )
    s.imem_resp_err    = InPort ( Bits1 )
    s.imem_epoch_match = InPort ( Bits1 )

    s.dmem_req_val     = OutPort( Bits1 )
    s.dmem_req_rdy     = InPort ( Bits1 )
    s.dmem_resp_val    = InPort ( Bits1 )
    s.dmem_resp_rdy    = OutPort( Bits1 )
    s.dmem_resp_err    = InPort ( Bits1 )

    s.mngr2proc_val    = InPort ( Bits1 )
    s.mngr2proc_rdy    = OutPort( Bits1 )
    s.proc2mngr_val    = OutPort( Bits1 )
    s.proc2mngr_rdy    = InPort ( Bits1 )

    #---------------------------------------------------------------------
    # Interface — Status Inputs from InOrderProcDpath
    #---------------------------------------------------------------------

    # IF / I-Cache / ITLB
    s.if_tlb_ok        = InPort( Bits1 )
    s.if_need_walk     = InPort( Bits1 )
    s.if_fault         = InPort( Bits1 )
    s.ic_hit           = InPort( Bits1 )
    s.ic_byp_hit       = InPort( Bits1 )
    s.if_straddle      = InPort( Bits1 )

    # ID decode & hazards
    s.if_id_exc        = InPort( Bits1  )
    s.if_id_exc_cause  = InPort( Bits6  )
    s.id_inst          = InPort( Bits32 )
    s.id_illegal       = InPort( Bits1  )
    s.id_is_serial     = InPort( Bits1  )
    s.id_rs1           = InPort( Bits5  )
    s.id_rs2           = InPort( Bits5  )
    s.id_rs3           = InPort( Bits5  )
    s.id_use_rs1_x     = InPort( Bits1  )
    s.id_use_rs2_x     = InPort( Bits1  )
    s.id_use_rs1_f     = InPort( Bits1  )
    s.id_use_rs2_f     = InPort( Bits1  )
    s.id_use_rs3_f     = InPort( Bits1  )
    s.id_is_lr         = InPort( Bits1  )
    s.id_is_sc         = InPort( Bits1  )
    s.id_is_amo        = InPort( Bits1  )

    # ID/EX registered flags
    s.id_ex_rd         = InPort( Bits5 )
    s.id_ex_we_x       = InPort( Bits1 )
    s.id_ex_we_f       = InPort( Bits1 )
    s.id_ex_is_load    = InPort( Bits1 )
    s.id_ex_is_lr      = InPort( Bits1 )
    s.id_ex_is_sc      = InPort( Bits1 )
    s.id_ex_is_amo     = InPort( Bits1 )
    s.id_ex_is_fpu     = InPort( Bits1 )
    s.ex_mispred       = InPort( Bits1 )
    s.fpu_resp_val     = InPort( Bits1 )

    # EX/MEM registered flags & DTLB
    s.ex_mem_exc       = InPort( Bits1 )
    s.ex_mem_is_load   = InPort( Bits1 )
    s.ex_mem_is_store  = InPort( Bits1 )
    s.ex_mem_split     = InPort( Bits1 )
    s.ex_mem_is_lr     = InPort( Bits1 )
    s.ex_mem_is_sc     = InPort( Bits1 )
    s.ex_mem_is_amo    = InPort( Bits1 )
    s.mem_tlb_ok       = InPort( Bits1 )
    s.mem_need_walk    = InPort( Bits1 )
    s.mem_fault        = InPort( Bits1 )
    s.mem_sc_fail      = InPort( Bits1 )
    s.lsu_last_byte    = InPort( Bits1 )

    # MEM/WB registered flags
    s.mem_wb_rd        = InPort( Bits5 )
    s.mem_wb_we_x      = InPort( Bits1 )
    s.mem_wb_we_f      = InPort( Bits1 )
    s.mem_wb_wait_dmem = InPort( Bits1 )
    s.mem_wb_is_store  = InPort( Bits1 )
    s.mem_wb_is_sc     = InPort( Bits1 )
    s.mem_wb_exc       = InPort( Bits1 )
    s.mem_wb_exc_cause = InPort( Bits6 )

    # CSR & PTW status
    s.csr_priv         = InPort( Bits2 )
    s.csr_rvalid       = InPort( Bits1 )
    s.csr_ro_csr       = InPort( Bits1 )
    s.csr_tvm          = InPort( Bits1 )
    s.csr_tw           = InPort( Bits1 )
    s.csr_tsr          = InPort( Bits1 )
    s.csr_irq_pending  = InPort( Bits1 )
    s.csr_irq_cause    = InPort( Bits6 )
    s.csr_wfi_wake     = InPort( Bits1 )
    s.csr_satp_wr_ok   = InPort( Bits1 )

    s.ptw_state        = InPort( Bits2 )
    s.ptw_done_ok      = InPort( Bits1 )
    s.ptw_done_fault   = InPort( Bits1 )

    #---------------------------------------------------------------------
    # Interface — Control Outputs to InOrderProcDpath
    #---------------------------------------------------------------------

    # Layer 0 registered pipeline state
    s.if_id_valid_out    = OutPort( Bits1 )
    s.id_ex_valid_out    = OutPort( Bits1 )
    s.ex_mem_valid_out   = OutPort( Bits1 )
    s.mem_wb_valid_out   = OutPort( Bits1 )
    s.lsu_state_out      = OutPort( Bits3 )
    s.ptw_for_dmem_out   = OutPort( Bits1 )
    s.if_wait_imem_out   = OutPort( Bits1 )
    s.if_hi_pending_out  = OutPort( Bits1 )
    s.ex_fpu_done_out    = OutPort( Bits1 )

    # WB combinational resolution (feeds ID/EX bypass)
    s.wb_stall_out       = OutPort( Bits1 )
    s.wb_trap_out        = OutPort( Bits1 )
    s.wb_we_x_out        = OutPort( Bits1 )
    s.wb_we_f_out        = OutPort( Bits1 )
    s.wb_retiring_out    = OutPort( Bits1 )

    # Request-phase control outputs (acyclic)
    s.dmem_req_sel       = OutPort( Bits2 )
    s.fpu_req_val        = OutPort( Bits1 )
    s.tlb_flush_all      = OutPort( Bits1 )
    s.itlb_refill_en     = OutPort( Bits1 )
    s.dtlb_refill_en     = OutPort( Bits1 )
    s.ptw_start_dmem     = OutPort( Bits1 )
    s.ptw_start_imem     = OutPort( Bits1 )
    s.ptw_kill           = OutPort( Bits1 )
    s.ex_fpu_use_reg     = OutPort( Bits1 )

    # Pipeline stall / flush / observability flags
    s.if_stall_out       = OutPort( Bits1 )
    s.id_stall_out       = OutPort( Bits1 )
    s.ex_stall_out       = OutPort( Bits1 )
    s.mem_stall_out      = OutPort( Bits1 )
    s.id_exec_serial_out = OutPort( Bits1 )
    s.take_irq_out       = OutPort( Bits1 )

    # Sequential write / advance strobes for Dpath
    s.flush_all_out      = OutPort( Bits1 )
    s.flush_icache_out   = OutPort( Bits1 )
    s.redir_sel_out      = OutPort( Bits3 )
    s.ex_fire_mispred    = OutPort( Bits1 )

    s.csr_wen            = OutPort( Bits1 )
    s.csr_mret_en        = OutPort( Bits1 )
    s.csr_sret_en        = OutPort( Bits1 )
    s.csr_fs_dirty       = OutPort( Bits1 )
    s.csr_trap_en        = OutPort( Bits1 )
    s.csr_trap_is_irq    = OutPort( Bits1 )
    s.csr_trap_cause     = OutPort( Bits6 )
    s.trap_epc_sel       = OutPort( Bits2 )
    s.trap_tval_sel      = OutPort( Bits3 )

    s.id_csr_xrf_wen     = OutPort( Bits1 )
    s.wb_xrf_wen         = OutPort( Bits1 )
    s.wb_frf_wen         = OutPort( Bits1 )
    s.commit_wb_en       = OutPort( Bits1 )
    s.commit_id_en       = OutPort( Bits1 )
    s.arch_pc_wb_en      = OutPort( Bits1 )
    s.arch_pc_id_sel     = OutPort( Bits3 )

    s.ic_fill_en         = OutPort( Bits1 )
    s.ic_snoop_en        = OutPort( Bits1 )
    s.ic_snoop_lsu_pa    = OutPort( Bits1 )

    s.bpu_upd_en         = OutPort( Bits1 )
    s.bpu_spec_en        = OutPort( Bits1 )

    s.if_id_load_en      = OutPort( Bits1 )
    s.if_id_load_exc     = OutPort( Bits1 )
    s.if_id_exc_src      = OutPort( Bits2 )  # 0=ptw, 1=imem_err, 2=if_fault
    s.if_latch_lo16      = OutPort( Bits1 )
    s.if_latch_fill_pa   = OutPort( Bits1 )
    s.fetch_pc_adv       = OutPort( Bits1 )

    s.id_ex_load_en      = OutPort( Bits1 )
    s.id_ex_hold_fwd     = OutPort( Bits1 )
    s.ex_fpu_cap_en      = OutPort( Bits1 )
    s.ex_mem_load_en     = OutPort( Bits1 )
    s.mem_wb_load_en     = OutPort( Bits1 )
    s.mem_wb_src         = OutPort( Bits3 )

    # mem_wb_src: 0=fast, 1=ptw_flt, 2=split_err, 3=split_ok,
    #             4=amo_rd_err, 5=amo_wr_err, 6=amo_wr_ok

    s.lsu_latch_pa       = OutPort( Bits1 )
    s.lsu_split_step     = OutPort( Bits1 )
    s.lsu_reset_split    = OutPort( Bits1 )
    s.amo_latch_old      = OutPort( Bits1 )
    s.lr_set_en          = OutPort( Bits1 )
    s.lr_clr_en          = OutPort( Bits1 )
    s.lr_clr_if_match    = OutPort( Bits1 )
    s.lr_clr_use_lsu_pa  = OutPort( Bits1 )

    #---------------------------------------------------------------------
    # Internal Registered Control State
    #---------------------------------------------------------------------

    s.if_id_valid    = Wire( Bits1 )
    s.id_ex_valid    = Wire( Bits1 )
    s.ex_mem_valid   = Wire( Bits1 )
    s.mem_wb_valid   = Wire( Bits1 )

    s.lsu_state      = Wire( Bits3 )
    s.ptw_for_dmem   = Wire( Bits1 )
    s.wfi_stall      = Wire( Bits1 )

    s.if_wait_imem   = Wire( Bits1 )
    s.if_hi_pending  = Wire( Bits1 )
    s.if_exc_hold    = Wire( Bits1 )

    s.ex_fpu_started = Wire( Bits1 )
    s.ex_fpu_done_r  = Wire( Bits1 )
    s.ex_fpu_killed  = Wire( Bits1 )

    # Internal combinational wires
    s.wb_stall       = Wire( Bits1 )
    s.wb_trap        = Wire( Bits1 )
    s.wb_trap_cause  = Wire( Bits6 )
    s.wb_we_x        = Wire( Bits1 )
    s.wb_we_f        = Wire( Bits1 )
    s.wb_retiring    = Wire( Bits1 )

    s.take_irq       = Wire( Bits1 )
    s.ex_fpu_wait    = Wire( Bits1 )
    s.mem_stall      = Wire( Bits1 )
    s.ex_stall       = Wire( Bits1 )
    s.load_use_stall = Wire( Bits1 )
    s.id_serial_st   = Wire( Bits1 )
    s.id_exec_serial = Wire( Bits1 )
    s.id_stall       = Wire( Bits1 )
    s.if_stall       = Wire( Bits1 )

    s.id_ser_fire    = Wire( Bits1 )
    s.id_ser_trap    = Wire( Bits1 )
    s.id_ser_cause   = Wire( Bits6 )
    s.id_ser_tval    = Wire( Bits3 )
    s.id_ser_redir   = Wire( Bits3 )
    s.id_ser_fl_ic   = Wire( Bits1 )
    s.id_ser_mret    = Wire( Bits1 )
    s.id_ser_sret    = Wire( Bits1 )
    s.id_ser_wfi     = Wire( Bits1 )
    s.id_ser_csr_wen = Wire( Bits1 )
    s.id_ser_xrf_wen = Wire( Bits1 )
    s.id_ser_commit  = Wire( Bits1 )
    s.id_ser_lr_clr  = Wire( Bits1 )

    #---------------------------------------------------------------------
    # 0. Layer 0: Registered State Outputs
    #---------------------------------------------------------------------

    @update
    def up_ctrl_state_out():
      s.if_id_valid_out   @= s.if_id_valid
      s.id_ex_valid_out   @= s.id_ex_valid
      s.ex_mem_valid_out  @= s.ex_mem_valid
      s.mem_wb_valid_out  @= s.mem_wb_valid
      s.lsu_state_out     @= s.lsu_state
      s.ptw_for_dmem_out  @= s.ptw_for_dmem
      s.if_wait_imem_out  @= s.if_wait_imem
      s.if_hi_pending_out @= s.if_hi_pending
      s.ex_fpu_done_out   @= s.ex_fpu_done_r
      s.ex_fpu_use_reg    @= s.ex_fpu_done_r

    #---------------------------------------------------------------------
    # 1. Layer 2: WB Resolution (feeds Dpath ID/EX bypass)
    #---------------------------------------------------------------------

    @update
    def up_wb_ctrl():
      wb_st  = b1( 0 )
      wb_tr  = b1( 0 )
      wb_tc  = b6( 0 )
      wb_wx  = b1( 0 )
      wb_wf  = b1( 0 )
      wb_ret = b1( 0 )

      if s.mem_wb_valid == b1( 1 ):
        if s.mem_wb_exc == b1( 1 ):
          wb_tr = b1( 1 )
          wb_tc = s.mem_wb_exc_cause
        elif s.mem_wb_wait_dmem == b1( 1 ):
          if s.dmem_resp_val == b1( 0 ):
            wb_st = b1( 1 )
          elif s.dmem_resp_err == b1( 1 ):
            wb_tr = b1( 1 )
            wb_tc = (
              b6( CAUSE_STORE_ACCESS_FAULT )
              if ( s.mem_wb_is_store | s.mem_wb_is_sc )
              else b6( CAUSE_LOAD_ACCESS_FAULT )
            )
          else:
            wb_ret = b1( 1 )
            wb_wx  = s.mem_wb_we_x & ( s.mem_wb_rd != b5( 0 ) )
            wb_wf  = s.mem_wb_we_f
        else:
          wb_ret = b1( 1 )
          wb_wx  = s.mem_wb_we_x & ( s.mem_wb_rd != b5( 0 ) )
          wb_wf  = s.mem_wb_we_f

      s.wb_stall        @= wb_st
      s.wb_trap         @= wb_tr
      s.wb_trap_cause   @= wb_tc
      s.wb_we_x         @= wb_wx
      s.wb_we_f         @= wb_wf
      s.wb_retiring     @= wb_ret

      s.wb_stall_out    @= wb_st
      s.wb_trap_out     @= wb_tr
      s.wb_we_x_out     @= wb_wx
      s.wb_we_f_out     @= wb_wf
      s.wb_retiring_out @= wb_ret

    #---------------------------------------------------------------------
    # 2. Layer 3a: Acyclic FPU Launch & DMEM Request Drive
    #    (Never reads fpu.resp_val or dmem.req.rdy!)
    #---------------------------------------------------------------------

    @update
    def up_fpu_and_dmem_req():
      mem_is_op = s.ex_mem_valid & ( ~s.ex_mem_exc ) & (
        s.ex_mem_is_load | s.ex_mem_is_store |
        s.ex_mem_is_lr   | s.ex_mem_is_sc    | s.ex_mem_is_amo
      )
      dmem_busy_irq = (
        ( s.ptw_state != b2( PTW_IDLE ) ) |
        ( s.lsu_state != b3( LSU_IDLE ) ) | s.wb_stall
      )
      take_irq = s.csr_irq_pending & ( ~s.wb_trap ) & ( ~dmem_busy_irq )
      s.take_irq     @= take_irq
      s.take_irq_out @= take_irq

      ahead_empty = (
        ( ~s.id_ex_valid ) & ( ~s.ex_mem_valid ) & ( ~s.mem_wb_valid ) &
        ( s.lsu_state == b3( LSU_IDLE ) ) &
        ( s.ptw_state == b2( PTW_IDLE ) ) & ( ~s.wfi_stall )
      )
      id_is_amo = s.id_is_lr | s.id_is_sc | s.id_is_amo
      exec_ser  = (
        s.if_id_valid & s.id_is_serial & ( ~id_is_amo ) &
        ahead_empty & ( ~take_irq )
      )
      s.id_exec_serial     @= exec_ser
      s.id_exec_serial_out @= exec_ser

      # FPU launch strobe (independent of fpu.resp_val)
      mem_busy_pre = (
        s.wb_stall |
        ( s.ptw_state != b2( PTW_IDLE ) ) |
        ( s.lsu_state != b3( LSU_IDLE ) ) |
        ( mem_is_op & ( ~s.mem_fault ) & ( ~s.mem_sc_fail ) &
          ( s.mem_need_walk | s.ex_mem_split |
            s.ex_mem_is_amo | ( ~s.dmem_req_rdy ) ) )
      )
      s.fpu_req_val @= (
        b1( 1 )
        if ( s.id_ex_valid & s.id_ex_is_fpu & ( ~s.ex_fpu_started ) &
             ( ~s.ex_fpu_done_r ) & ( ~s.ex_fpu_killed ) &
             ( ~s.wb_trap ) & ( ~mem_busy_pre ) )
        else b1( 0 )
      )

      # Data memory request (independent of dmem.req.rdy!)
      d_val = b1( 0 )
      d_sel = b2( DMEM_SEL_LSU )
      if ~s.reset:
        if ( s.ptw_state == b2( PTW_REQ ) ) & ( ~s.wb_trap ) & ( ~take_irq ):
          if ( s.ptw_for_dmem == b1( 1 ) ) | \
             ( ( ~s.ex_mispred ) & ( ~exec_ser ) ):
            d_val = b1( 1 )
            d_sel = b2( DMEM_SEL_PTW )
        elif ( s.ptw_state == b2( PTW_IDLE ) ) & ( ~s.wb_trap ) & \
             ( ~s.wb_stall ) & ( ~take_irq ):
          if s.lsu_state == b3( LSU_AMO_WR_REQ ):
            d_val = b1( 1 )
            d_sel = b2( DMEM_SEL_AMO_WR )
          elif ( s.lsu_state == b3( LSU_IDLE ) ) & mem_is_op & \
               ( ~s.mem_fault ) & s.mem_tlb_ok & ( ~s.mem_sc_fail ):
            d_val = b1( 1 )
            d_sel = b2( DMEM_SEL_LSU )

      s.dmem_req_val  @= d_val
      s.dmem_req_sel  @= d_sel
      s.dmem_resp_rdy @= b1( 1 )

      # SFENCE.VMA TLB flush & manager stream handshakes (acyclic)
      inst      = s.id_inst
      is_sfence = (
        exec_ser & ( ~s.if_id_exc ) & ( ~s.id_illegal ) &
        ( inst[ 0:7 ]   == b7( OP_SYSTEM ) ) &
        ( inst[ 12:15 ] == b3( 0 ) ) &
        ( inst[ 7:12 ]  == b5( 0 ) ) &
        ( inst[ 25:32 ] == b7( 0x09 ) ) &
        ( ( s.csr_priv == b2( PRIV_M ) ) |
          ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tvm == b1( 0 ) ) ) )
      )
      s.tlb_flush_all @= b1( 1 ) if is_sfence else b1( 0 )

      csr_f3 = inst[ 12:15 ]
      csr_r1 = inst[ 15:20 ]
      csr_ad = inst[ 20:32 ]
      csr_op = (
        ( ~s.reset ) & exec_ser & ( ~s.if_id_exc ) & ( ~s.id_illegal ) &
        ( inst[ 0:7 ] == b7( OP_SYSTEM ) ) &
        ( csr_f3 != b3( 0 ) ) & ( csr_f3 != b3( 4 ) ) & s.csr_rvalid
      )
      csr_wr = ( csr_f3[ 0:2 ] == b2( 1 ) ) | ( csr_r1 != b5( 0 ) )
      s.mngr2proc_rdy @= (
        csr_op & ( ~csr_wr ) & ( csr_ad == b12( CSR_MNGR2PROC ) )
      )
      s.proc2mngr_val @= (
        csr_op & csr_wr & ( csr_ad == b12( CSR_PROC2MNGR ) )
      )

    #---------------------------------------------------------------------
    # 3. Layer 3b: Pipeline Stalls, PTW Arbitration & IMEM Request Drive
    #    (Independent of imem.req.rdy and ptw.done_*!)
    #---------------------------------------------------------------------

    @update
    def up_stalls_and_imem_req():
      mem_is_op = s.ex_mem_valid & ( ~s.ex_mem_exc ) & (
        s.ex_mem_is_load | s.ex_mem_is_store |
        s.ex_mem_is_lr   | s.ex_mem_is_sc    | s.ex_mem_is_amo
      )

      # EX FPU wait
      fpu_ready = (
        ( s.ex_fpu_done_r == b1( 1 ) ) |
        ( ( ~s.ex_fpu_killed ) & ( s.fpu_resp_val == b1( 1 ) ) )
      )
      ex_fpu_w = s.id_ex_valid & s.id_ex_is_fpu & ( ~fpu_ready )
      s.ex_fpu_wait @= ex_fpu_w

      # MEM stall
      mem_st = b1( 0 )
      if s.wb_stall == b1( 1 ):
        mem_st = b1( 1 )
      elif ( s.wb_trap == b1( 0 ) ) & ( s.take_irq == b1( 0 ) ):
        if ( s.ptw_state != b2( PTW_IDLE ) ) & ( s.ptw_for_dmem == b1( 1 ) ):
          mem_st = b1( 1 )
        elif s.lsu_state == b3( LSU_SPLIT_WAIT ):
          if ( ~s.dmem_resp_val ) | \
             ( ( ~s.dmem_resp_err ) & ( ~s.lsu_last_byte ) ):
            mem_st = b1( 1 )
        elif s.lsu_state == b3( LSU_AMO_RD_WAIT ):
          if ( ~s.dmem_resp_val ) | ( ~s.dmem_resp_err ):
            mem_st = b1( 1 )
        elif s.lsu_state == b3( LSU_AMO_WR_REQ ):
          mem_st = b1( 1 )
        elif s.lsu_state == b3( LSU_AMO_WR_WAIT ):
          if ~s.dmem_resp_val:
            mem_st = b1( 1 )
        elif mem_is_op == b1( 1 ):
          if s.mem_fault == b1( 1 ):
            mem_st = b1( 0 )
          elif s.mem_need_walk == b1( 1 ):
            mem_st = b1( 1 )
          elif s.mem_sc_fail == b1( 1 ):
            mem_st = b1( 0 )
          elif s.ex_mem_split | s.ex_mem_is_amo:
            mem_st = b1( 1 )
          elif ( s.ptw_state != b2( PTW_IDLE ) ) | ( ~s.dmem_req_rdy ):
            mem_st = b1( 1 )
      s.mem_stall     @= mem_st
      s.mem_stall_out @= mem_st

      ex_st = mem_st | ex_fpu_w
      s.ex_stall     @= ex_st
      s.ex_stall_out @= ex_st

      # Load-use hazard detection
      ex_ld_haz = s.id_ex_valid & (
        s.id_ex_is_load | s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo
      )
      lu_x = ex_ld_haz & s.id_ex_we_x & ( s.id_ex_rd != b5( 0 ) ) & (
        ( s.id_use_rs1_x & ( s.id_rs1 == s.id_ex_rd ) ) |
        ( s.id_use_rs2_x & ( s.id_rs2 == s.id_ex_rd ) )
      )
      lu_f = ex_ld_haz & s.id_ex_we_f & (
        ( s.id_use_rs1_f & ( s.id_rs1 == s.id_ex_rd ) ) |
        ( s.id_use_rs2_f & ( s.id_rs2 == s.id_ex_rd ) ) |
        ( s.id_use_rs3_f & ( s.id_rs3 == s.id_ex_rd ) )
      )
      lu_st = s.if_id_valid & ( ~s.id_is_serial ) & ( lu_x | lu_f )
      s.load_use_stall @= lu_st

      ahead_empty = (
        ( ~s.id_ex_valid ) & ( ~s.ex_mem_valid ) & ( ~s.mem_wb_valid ) &
        ( s.lsu_state == b3( LSU_IDLE ) ) &
        ( s.ptw_state == b2( PTW_IDLE ) ) & ( ~s.wfi_stall )
      )
      amo_inflight = (
        ( s.id_ex_valid &
          ( s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo ) ) |
        ( s.ex_mem_valid &
          ( s.ex_mem_is_lr | s.ex_mem_is_sc | s.ex_mem_is_amo ) )
      )
      id_ser_st = (
        ( s.if_id_valid & s.id_is_serial & ( ~ahead_empty ) ) |
        ( s.if_id_valid & amo_inflight )
      )
      s.id_serial_st @= id_ser_st

      id_st = ex_st | lu_st | id_ser_st | s.id_exec_serial
      s.id_stall     @= id_st
      s.id_stall_out @= id_st

      if_st = id_st | s.wfi_stall | s.if_exc_hold
      s.if_stall     @= if_st
      s.if_stall_out @= if_st

      # PTW start & kill control (DTLB has strict priority over ITLB)
      can_ptw = (
        ( ~s.reset ) & ( s.ptw_state == b2( PTW_IDLE ) ) &
        ( s.lsu_state == b3( LSU_IDLE ) ) &
        ( ~s.wb_trap ) & ( ~s.wb_stall ) & ( ~s.take_irq )
      )
      st_d = can_ptw & mem_is_op & ( ~s.mem_fault ) & s.mem_need_walk
      st_i = (
        can_ptw & ( ~st_d ) & ( ~mem_is_op ) & ( ~s.ex_mispred ) &
        ( ~s.id_exec_serial ) & ( ~if_st ) & ( ~s.if_wait_imem ) &
        ( ~s.if_fault ) & s.if_need_walk
      )
      s.ptw_start_dmem @= st_d
      s.ptw_start_imem @= st_i
      s.ptw_kill       @= (
        s.wb_trap | s.take_irq |
        ( ( ~s.ptw_for_dmem ) & s.ex_mispred & ( ~ex_st ) )
      )

      # Instruction memory request (independent of imem.req.rdy!)
      s.imem_req_val  @= (
        ( ~s.reset ) & ( ~if_st ) & ( ~s.wb_trap ) & ( ~s.take_irq ) &
        ( ~s.ex_mispred ) & ( ~s.id_exec_serial ) & ( ~s.if_wait_imem ) &
        s.if_tlb_ok & ( ~s.ic_hit )
      )
      s.imem_resp_rdy @= b1( 1 )

    #---------------------------------------------------------------------
    # 4. Layer 3c: Serialized ID Instruction Decoder & TLB Refill Routing
    #---------------------------------------------------------------------

    @update
    def up_serial_and_tlb():
      s.itlb_refill_en @= s.ptw_done_ok & ( ~s.ptw_for_dmem )
      s.dtlb_refill_en @= s.ptw_done_ok & s.ptw_for_dmem

      fire    = b1( 0 )
      s_trap  = b1( 0 )
      s_cause = b6( 0 )
      s_tval  = b3( TVAL_ZERO )
      s_redir = b3( REDIR_NONE )
      s_fl_ic = b1( 0 )
      s_mret  = b1( 0 )
      s_sret  = b1( 0 )
      s_wfi   = b1( 0 )
      s_cwen  = b1( 0 )
      s_xwen  = b1( 0 )
      s_comm  = b1( 0 )
      s_lrclr = b1( 0 )

      if ( ~s.wb_trap ) & ( ~s.take_irq ) & s.id_exec_serial:
        inst   = s.id_inst
        opcode = inst[ 0:7 ]
        rd     = inst[ 7:12 ]
        funct3 = inst[ 12:15 ]
        rs1    = inst[ 15:20 ]
        funct7 = inst[ 25:32 ]
        csr_ad = inst[ 20:32 ]

        if s.if_id_exc == b1( 1 ):
          fire    = b1( 1 )
          s_trap  = b1( 1 )
          s_cause = s.if_id_exc_cause
          s_tval  = b3( TVAL_ID_EXC )
        elif s.id_illegal == b1( 1 ):
          fire    = b1( 1 )
          s_trap  = b1( 1 )
          s_cause = b6( CAUSE_ILLEGAL_INST )
          s_tval  = b3( TVAL_ID_BAD )
        elif opcode == b7( OP_MISC_MEM ):
          # FENCE.I
          fire    = b1( 1 )
          s_comm  = b1( 1 )
          s_fl_ic = b1( 1 )
          s_redir = b3( REDIR_ID_NEXT )
        elif opcode == b7( OP_SYSTEM ):
          if funct3 == b3( 0 ):
            if inst == b32( 0x00000073 ):
              fire   = b1( 1 )
              s_trap = b1( 1 )
              s_tval = b3( TVAL_ZERO )
              if   s.csr_priv == b2( PRIV_U ): s_cause = b6( CAUSE_ECALL_U )
              elif s.csr_priv == b2( PRIV_S ): s_cause = b6( CAUSE_ECALL_S )
              else:                            s_cause = b6( CAUSE_ECALL_M )
            elif inst == b32( 0x00100073 ):
              fire    = b1( 1 )
              s_trap  = b1( 1 )
              s_cause = b6( CAUSE_BREAKPOINT )
              s_tval  = b3( TVAL_ID_PC )
            elif inst == b32( 0x30200073 ):
              fire = b1( 1 )
              if s.csr_priv != b2( PRIV_M ):
                s_trap  = b1( 1 )
                s_cause = b6( CAUSE_ILLEGAL_INST )
                s_tval  = b3( TVAL_ID_BAD )
              else:
                s_mret  = b1( 1 )
                s_lrclr = b1( 1 )
                s_comm  = b1( 1 )
                s_redir = b3( REDIR_MRET )
            elif inst == b32( 0x10200073 ):
              fire = b1( 1 )
              if ( s.csr_priv == b2( PRIV_U ) ) | \
                 ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tsr == b1( 1 ) ) ):
                s_trap  = b1( 1 )
                s_cause = b6( CAUSE_ILLEGAL_INST )
                s_tval  = b3( TVAL_ID_BAD )
              else:
                s_sret  = b1( 1 )
                s_lrclr = b1( 1 )
                s_comm  = b1( 1 )
                s_redir = b3( REDIR_SRET )
            elif inst == b32( 0x10500073 ):
              fire = b1( 1 )
              if ( s.csr_priv == b2( PRIV_U ) ) | \
                 ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tw == b1( 1 ) ) ):
                s_trap  = b1( 1 )
                s_cause = b6( CAUSE_ILLEGAL_INST )
                s_tval  = b3( TVAL_ID_BAD )
              else:
                s_wfi   = b1( 1 )
                s_comm  = b1( 1 )
                s_redir = b3( REDIR_ID_NEXT )
            elif ( funct7 == b7( 0x09 ) ) & ( rd == b5( 0 ) ):
              fire = b1( 1 )
              if ( s.csr_priv == b2( PRIV_U ) ) | \
                 ( ( s.csr_priv == b2( PRIV_S ) ) & ( s.csr_tvm == b1( 1 ) ) ):
                s_trap  = b1( 1 )
                s_cause = b6( CAUSE_ILLEGAL_INST )
                s_tval  = b3( TVAL_ID_BAD )
              else:
                s_fl_ic = b1( 1 )
                s_comm  = b1( 1 )
                s_redir = b3( REDIR_ID_NEXT )
            else:
              fire    = b1( 1 )
              s_trap  = b1( 1 )
              s_cause = b6( CAUSE_ILLEGAL_INST )
              s_tval  = b3( TVAL_ID_BAD )
          elif funct3 == b3( 4 ):
            fire    = b1( 1 )
            s_trap  = b1( 1 )
            s_cause = b6( CAUSE_ILLEGAL_INST )
            s_tval  = b3( TVAL_ID_BAD )
          else:
            do_wr = ( funct3[ 0:2 ] == b2( 1 ) ) | ( rs1 != b5( 0 ) )
            if ( s.csr_rvalid == b1( 0 ) ) | ( do_wr & s.csr_ro_csr ):
              fire    = b1( 1 )
              s_trap  = b1( 1 )
              s_cause = b6( CAUSE_ILLEGAL_INST )
              s_tval  = b3( TVAL_ID_BAD )
            else:
              m_stall = (
                ( ( csr_ad == b12( CSR_MNGR2PROC ) ) & ( ~s.mngr2proc_val ) ) |
                ( do_wr & ( csr_ad == b12( CSR_PROC2MNGR ) ) &
                  ( ~s.proc2mngr_rdy ) )
              )
              if m_stall == b1( 0 ):
                fire    = b1( 1 )
                s_xwen  = b1( 1 )
                s_cwen  = do_wr
                s_comm  = b1( 1 )
                s_redir = b3( REDIR_ID_NEXT )

      s.id_ser_fire    @= fire
      s.id_ser_trap    @= s_trap
      s.id_ser_cause   @= s_cause
      s.id_ser_tval    @= s_tval
      s.id_ser_redir   @= s_redir
      s.id_ser_fl_ic   @= s_fl_ic
      s.id_ser_mret    @= s_mret
      s.id_ser_sret    @= s_sret
      s.id_ser_wfi     @= s_wfi
      s.id_ser_csr_wen @= s_cwen
      s.id_ser_xrf_wen @= s_xwen
      s.id_ser_commit  @= s_comm
      s.id_ser_lr_clr  @= s_lrclr

    #---------------------------------------------------------------------
    # 5. Layer 4: Sequential Control Strobes (feeds ONLY @update_ff)
    #---------------------------------------------------------------------

    @update
    def up_pipe_strobes():
      do_trap     = b1( 0 )
      trap_is_irq = b1( 0 )
      trap_cause  = b6( 0 )
      epc_sel     = b2( EPC_ARCH_PC )
      tval_sel    = b3( TVAL_ZERO )
      flush_all   = b1( 0 )
      redir_sel   = b3( REDIR_NONE )
      flush_ic    = b1( 0 )

      if s.wb_trap == b1( 1 ):
        do_trap    = b1( 1 )
        trap_cause = s.wb_trap_cause
        epc_sel    = b2( EPC_WB_PC )
        tval_sel   = b3( TVAL_WB )
        flush_all  = b1( 1 )
        redir_sel  = b3( REDIR_TRAP )
      elif s.take_irq == b1( 1 ):
        do_trap     = b1( 1 )
        trap_is_irq = b1( 1 )
        trap_cause  = s.csr_irq_cause
        epc_sel     = (
          b2( EPC_WB_NEXT_PC ) if s.wb_retiring else b2( EPC_ARCH_PC )
        )
        tval_sel    = b3( TVAL_ZERO )
        flush_all   = b1( 1 )
        redir_sel   = b3( REDIR_TRAP )
      elif s.id_ser_fire == b1( 1 ):
        flush_all = b1( 1 )
        if s.id_ser_trap == b1( 1 ):
          do_trap    = b1( 1 )
          trap_cause = s.id_ser_cause
          epc_sel    = b2( EPC_ID_PC )
          tval_sel   = s.id_ser_tval
          redir_sel  = b3( REDIR_TRAP )
        else:
          redir_sel = s.id_ser_redir
          flush_ic  = s.id_ser_fl_ic | s.csr_satp_wr_ok

      ptw_d_flt = s.ptw_done_fault & s.ptw_for_dmem
      ptw_i_flt = s.ptw_done_fault & ( ~s.ptw_for_dmem )

      # MEM / LSU transitions (when not flushing)
      mem_wb_load    = b1( 0 )
      mem_wb_src     = b3( 0 )
      lsu_latch_pa   = b1( 0 )
      lsu_split_step = b1( 0 )
      lsu_rst_split  = b1( 0 )
      amo_latch_old  = b1( 0 )
      ic_snoop_en    = b1( 0 )
      ic_snoop_lsu   = b1( 0 )
      lr_set         = b1( 0 )
      lr_clr         = do_trap | s.id_ser_lr_clr
      lr_clr_match   = b1( 0 )
      lr_clr_lsu_pa  = b1( 0 )

      mem_op_now = s.ex_mem_valid & ( ~s.ex_mem_exc ) & (
        s.ex_mem_is_load | s.ex_mem_is_store |
        s.ex_mem_is_lr   | s.ex_mem_is_sc    | s.ex_mem_is_amo
      )

      if ( flush_all == b1( 0 ) ) & ( s.wb_stall == b1( 0 ) ):
        if ptw_d_flt == b1( 1 ):
          mem_wb_load   = b1( 1 )
          mem_wb_src    = b3( 1 )
          lsu_rst_split = b1( 1 )
        elif s.lsu_state == b3( LSU_SPLIT_WAIT ):
          if s.dmem_resp_val == b1( 1 ):
            if s.dmem_resp_err == b1( 1 ):
              mem_wb_load   = b1( 1 )
              mem_wb_src    = b3( 2 )
              lsu_rst_split = b1( 1 )
            else:
              if s.ex_mem_is_store == b1( 1 ):
                lr_clr_match  = b1( 1 )
                lr_clr_lsu_pa = b1( 1 )
              if s.lsu_last_byte == b1( 0 ):
                lsu_split_step = b1( 1 )
              else:
                mem_wb_load   = b1( 1 )
                mem_wb_src    = b3( 3 )
                lsu_rst_split = b1( 1 )
        elif s.lsu_state == b3( LSU_AMO_RD_WAIT ):
          if s.dmem_resp_val == b1( 1 ):
            if s.dmem_resp_err == b1( 1 ):
              mem_wb_load = b1( 1 )
              mem_wb_src  = b3( 4 )
            else:
              amo_latch_old = b1( 1 )
        elif s.lsu_state == b3( LSU_AMO_WR_REQ ):
          if s.dmem_req_rdy == b1( 1 ):
            ic_snoop_en  = b1( 1 )
            ic_snoop_lsu = b1( 1 )
        elif s.lsu_state == b3( LSU_AMO_WR_WAIT ):
          if s.dmem_resp_val == b1( 1 ):
            mem_wb_load = b1( 1 )
            if s.dmem_resp_err == b1( 1 ):
              mem_wb_src = b3( 5 )
            else:
              mem_wb_src = b3( 6 )
              lr_clr     = b1( 1 )
        elif s.mem_stall == b1( 1 ):
          if ( s.ptw_state == b2( PTW_IDLE ) ) & mem_op_now & \
             ( ~s.mem_fault ) & s.mem_tlb_ok & s.dmem_req_rdy & \
             ( s.ex_mem_split | s.ex_mem_is_amo ):
            lsu_latch_pa = b1( 1 )
            if s.ex_mem_split & s.ex_mem_is_store:
              ic_snoop_en  = b1( 1 )
              ic_snoop_lsu = b1( 0 )
        elif s.ex_mem_valid == b1( 1 ):
          mem_wb_load = b1( 1 )
          mem_wb_src  = b3( 0 )
          if mem_op_now & ( ~s.mem_fault ) & s.mem_sc_fail:
            lr_clr = b1( 1 )
          elif mem_op_now & ( ~s.mem_fault ):
            if s.ex_mem_is_lr == b1( 1 ):
              lr_set = b1( 1 )
            elif s.ex_mem_is_sc == b1( 1 ):
              lr_clr      = b1( 1 )
              ic_snoop_en = b1( 1 )
            elif s.ex_mem_is_store == b1( 1 ):
              lr_clr_match = b1( 1 )
              ic_snoop_en  = b1( 1 )

      # EX & Branch Misprediction
      ex_adv      = ( flush_all == b1( 0 ) ) & ( ptw_d_flt == b1( 0 ) ) & \
                    ( s.mem_stall == b1( 0 ) )
      ex_mem_load = ex_adv & ( ~s.ex_fpu_wait ) & s.id_ex_valid
      ex_fpu_cap  = (
        ( flush_all == b1( 0 ) ) & ( ~ex_adv ) &
        s.id_ex_valid & s.id_ex_is_fpu & s.ex_fpu_started & s.fpu_resp_val
      )
      ex_misp     = (
        ( flush_all == b1( 0 ) ) & ( ptw_d_flt == b1( 0 ) ) &
        ( ~s.ex_stall ) & s.ex_mispred
      )

      # ID -> ID/EX
      id_ex_load = (
        ( flush_all == b1( 0 ) ) & ( ex_misp == b1( 0 ) ) &
        ( s.ex_stall == b1( 0 ) ) & s.if_id_valid &
        ( ~s.load_use_stall ) & ( ~s.id_serial_st ) & ( ~s.id_exec_serial )
      )
      id_ex_hold = (
        ( flush_all == b1( 0 ) ) & ( ex_misp == b1( 0 ) ) &
        s.ex_stall & s.id_ex_valid
      )

      # IF -> IF/ID & I-Cache fill
      imem_ok  = s.if_wait_imem & s.imem_resp_val & s.imem_epoch_match
      imem_err = imem_ok & s.imem_resp_err
      imem_val = imem_ok & ( ~s.imem_resp_err )

      if_active   = ( flush_all == b1( 0 ) ) & ( ex_misp == b1( 0 ) )
      ic_fill_en  = if_active & imem_val
      if_id_load  = b1( 0 )
      if_id_exc   = b1( 0 )
      if_exc_src  = b2( 0 )
      if_lo16_en  = b1( 0 )
      if_fill_pa  = b1( 0 )
      fetch_adv   = b1( 0 )
      bpu_spec    = b1( 0 )

      if if_active & ( s.id_stall == b1( 0 ) ) & \
         ( ~s.wfi_stall ) & ( ~s.if_exc_hold ):
        if ptw_i_flt == b1( 1 ):
          if_id_load = b1( 1 )
          if_id_exc  = b1( 1 )
          if_exc_src = b2( 0 )
        elif imem_err == b1( 1 ):
          if_id_load = b1( 1 )
          if_id_exc  = b1( 1 )
          if_exc_src = b2( 1 )
        elif s.if_fault == b1( 1 ):
          if_id_load = b1( 1 )
          if_id_exc  = b1( 1 )
          if_exc_src = b2( 2 )
        elif s.if_tlb_ok == b1( 1 ):
          if s.ic_byp_hit == b1( 1 ):
            if ( s.if_hi_pending == b1( 0 ) ) & ( s.if_straddle == b1( 1 ) ):
              if_lo16_en = b1( 1 )
            else:
              if_id_load = b1( 1 )
              fetch_adv  = b1( 1 )
              bpu_spec   = b1( 1 )
          elif ( ~s.if_wait_imem ) & s.imem_req_rdy:
            if_fill_pa = b1( 1 )

      # Drive outputs
      s.flush_all_out     @= flush_all
      s.flush_icache_out  @= flush_ic
      s.redir_sel_out     @= redir_sel
      s.ex_fire_mispred   @= ex_misp

      s.csr_wen           @= s.id_ser_csr_wen
      s.csr_mret_en       @= s.id_ser_mret
      s.csr_sret_en       @= s.id_ser_sret
      s.csr_fs_dirty      @= s.wb_retiring & s.wb_we_f
      s.csr_trap_en       @= do_trap
      s.csr_trap_is_irq   @= trap_is_irq
      s.csr_trap_cause    @= trap_cause
      s.trap_epc_sel      @= epc_sel
      s.trap_tval_sel     @= tval_sel

      s.id_csr_xrf_wen    @= s.id_ser_xrf_wen
      s.wb_xrf_wen        @= s.wb_retiring & s.wb_we_x
      s.wb_frf_wen        @= s.wb_retiring & s.wb_we_f
      s.commit_wb_en      @= s.wb_retiring
      s.commit_id_en      @= s.id_ser_commit
      s.arch_pc_wb_en     @= s.wb_retiring
      s.arch_pc_id_sel    @= redir_sel if s.id_ser_commit else b3( REDIR_NONE )

      s.ic_fill_en        @= ic_fill_en
      s.ic_snoop_en       @= ic_snoop_en
      s.ic_snoop_lsu_pa   @= ic_snoop_lsu

      s.bpu_upd_en        @= ex_mem_load
      s.bpu_spec_en       @= bpu_spec

      s.if_id_load_en     @= if_id_load
      s.if_id_load_exc    @= if_id_exc
      s.if_id_exc_src     @= if_exc_src
      s.if_latch_lo16     @= if_lo16_en
      s.if_latch_fill_pa  @= if_fill_pa
      s.fetch_pc_adv      @= fetch_adv

      s.id_ex_load_en     @= id_ex_load
      s.id_ex_hold_fwd    @= id_ex_hold
      s.ex_fpu_cap_en     @= ex_fpu_cap
      s.ex_mem_load_en    @= ex_mem_load
      s.mem_wb_load_en    @= mem_wb_load
      s.mem_wb_src        @= mem_wb_src

      s.lsu_latch_pa      @= lsu_latch_pa
      s.lsu_split_step    @= lsu_split_step
      s.lsu_reset_split   @= lsu_rst_split
      s.amo_latch_old     @= amo_latch_old
      s.lr_set_en         @= lr_set
      s.lr_clr_en         @= lr_clr
      s.lr_clr_if_match   @= lr_clr_match
      s.lr_clr_use_lsu_pa @= lr_clr_lsu_pa

    #---------------------------------------------------------------------
    # 6. Sequential Control State Updates
    #---------------------------------------------------------------------

    @update_ff
    def up_ctrl_ff():
      if s.reset:
        s.if_id_valid    <<= b1( 0 )
        s.id_ex_valid    <<= b1( 0 )
        s.ex_mem_valid   <<= b1( 0 )
        s.mem_wb_valid   <<= b1( 0 )
        s.lsu_state      <<= b3( LSU_IDLE )
        s.ptw_for_dmem   <<= b1( 0 )
        s.wfi_stall      <<= b1( 0 )
        s.if_wait_imem   <<= b1( 0 )
        s.if_hi_pending  <<= b1( 0 )
        s.if_exc_hold    <<= b1( 0 )
        s.ex_fpu_started <<= b1( 0 )
        s.ex_fpu_done_r  <<= b1( 0 )
        s.ex_fpu_killed  <<= b1( 0 )
      else:
        # Drain previously squashed multi-cycle FPU op
        if s.ex_fpu_killed & s.fpu_resp_val:
          s.ex_fpu_killed <<= b1( 0 )

        # WFI wakeup / enter
        if s.take_irq == b1( 1 ):
          s.wfi_stall <<= b1( 0 )
        elif s.wfi_stall & s.csr_wfi_wake:
          s.wfi_stall <<= b1( 0 )
        elif s.id_ser_wfi == b1( 1 ):
          s.wfi_stall <<= b1( 1 )

        if s.flush_all_out == b1( 1 ):
          s.if_id_valid    <<= b1( 0 )
          s.id_ex_valid    <<= b1( 0 )
          s.ex_mem_valid   <<= b1( 0 )
          s.mem_wb_valid   <<= b1( 0 )
          s.lsu_state      <<= b3( LSU_IDLE )
          s.if_hi_pending  <<= b1( 0 )
          s.if_exc_hold    <<= b1( 0 )
          s.if_wait_imem   <<= b1( 0 )
          s.ex_fpu_started <<= b1( 0 )
          s.ex_fpu_done_r  <<= b1( 0 )
          if ( s.ex_fpu_started | s.fpu_req_val ) & ( ~s.fpu_resp_val ):
            s.ex_fpu_killed <<= b1( 1 )
        else:
          # PTW owner latch
          if s.ptw_start_dmem == b1( 1 ):
            s.ptw_for_dmem <<= b1( 1 )
          elif s.ptw_start_imem == b1( 1 ):
            s.ptw_for_dmem <<= b1( 0 )

          ptw_d_flt = s.ptw_done_fault & s.ptw_for_dmem

          # MEM / WB valid & LSU sub-FSM
          if s.wb_stall == b1( 0 ):
            s.mem_wb_valid <<= s.mem_wb_load_en
            if ptw_d_flt == b1( 1 ):
              s.lsu_state    <<= b3( LSU_IDLE )
              s.ex_mem_valid <<= b1( 0 )
            elif s.lsu_state == b3( LSU_SPLIT_WAIT ):
              if s.dmem_resp_val == b1( 1 ):
                s.lsu_state <<= b3( LSU_IDLE )
            elif s.lsu_state == b3( LSU_AMO_RD_WAIT ):
              if s.dmem_resp_val == b1( 1 ):
                s.lsu_state <<= (
                  b3( LSU_IDLE ) if s.dmem_resp_err
                  else b3( LSU_AMO_WR_REQ )
                )
            elif s.lsu_state == b3( LSU_AMO_WR_REQ ):
              if s.dmem_req_rdy == b1( 1 ):
                s.lsu_state <<= b3( LSU_AMO_WR_WAIT )
            elif s.lsu_state == b3( LSU_AMO_WR_WAIT ):
              if s.dmem_resp_val == b1( 1 ):
                s.lsu_state <<= b3( LSU_IDLE )
            elif s.lsu_latch_pa == b1( 1 ):
              if s.ex_mem_split == b1( 1 ):
                s.lsu_state <<= b3( LSU_SPLIT_WAIT )
              elif s.ex_mem_is_amo == b1( 1 ):
                s.lsu_state <<= b3( LSU_AMO_RD_WAIT )

          # EX -> EX/MEM valid & FPU tracking
          if ( ptw_d_flt == b1( 0 ) ) & ( s.mem_stall == b1( 0 ) ):
            if s.ex_fpu_wait == b1( 1 ):
              if s.ex_fpu_killed == b1( 0 ):
                s.ex_fpu_started <<= b1( 1 )
              s.ex_mem_valid <<= b1( 0 )
            elif s.id_ex_valid == b1( 1 ):
              s.ex_fpu_started <<= b1( 0 )
              s.ex_fpu_done_r  <<= b1( 0 )
              s.ex_mem_valid   <<= b1( 1 )
            else:
              s.ex_mem_valid   <<= b1( 0 )
          elif s.ex_fpu_cap_en == b1( 1 ):
            s.ex_fpu_done_r <<= b1( 1 )

          # Branch misprediction squash vs. normal ID/IF progression
          if s.ex_fire_mispred == b1( 1 ):
            s.if_id_valid   <<= b1( 0 )
            s.id_ex_valid   <<= b1( 0 )
            s.if_hi_pending <<= b1( 0 )
            s.if_exc_hold   <<= b1( 0 )
            s.if_wait_imem  <<= b1( 0 )
          else:
            if s.ex_stall == b1( 0 ):
              s.id_ex_valid <<= s.id_ex_load_en

            imem_ok = s.if_wait_imem & s.imem_resp_val & s.imem_epoch_match
            if imem_ok == b1( 1 ):
              s.if_wait_imem <<= b1( 0 )
            elif s.if_latch_fill_pa == b1( 1 ):
              s.if_wait_imem <<= b1( 1 )

            if s.id_stall == b1( 0 ):
              s.if_id_valid <<= s.if_id_load_en
              if s.if_id_load_exc == b1( 1 ):
                s.if_hi_pending <<= b1( 0 )
                s.if_exc_hold   <<= b1( 1 )
              elif s.if_latch_lo16 == b1( 1 ):
                s.if_hi_pending <<= b1( 1 )
              elif s.if_id_load_en == b1( 1 ):
                s.if_hi_pending <<= b1( 0 )

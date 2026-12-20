"""
==========================================================================
InOrderProc.py
==========================================================================
5-stage pipelined single-issue in-order RV64GC processor core
(`InOrderProc`) following Christopher Batten / ECE 4750 structural
Ctrl/Dpath decomposition.

Structurally composes:
  - `InOrderProcCtrl`  : Pipeline hazard/stall control, LSU/PTW
                         arbitration, trap/commit control, and strictly
                         acyclic `val`/`rdy` handshakes.
  - `InOrderProcDpath` : 4 pipeline registers (`IF/ID`, `ID/EX`,
                         `EX/MEM`, `MEM/WB`), EX/MEM/WB bypass, and 18
                         shared units/structures (`RvcDecomp`,
                         `InstDecode`, `IntRegFile`, `FpRegFile`,
                         `IntAluMulDiv`, `Fpu`, `AmoAlu`, `LoadAlign`,
                         `AddrAlignCheck`, `CsrFile`, split `Sv39Tlb` &
                         `Sv39PermCheck`, `Sv39Ptw`, `BranchPred`, and
                         `L1ICache`).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

from ....isa.disasm import disassemble_inst, disassemble_inst_tiny
from .InOrderProcCtrl import InOrderProcCtrl
from .InOrderProcDpath import InOrderProcDpath

#-------------------------------------------------------------------------
# InOrderProc
#-------------------------------------------------------------------------

class InOrderProc( Component ):

  def construct( s, default_reset_pc=0x00001000 ):
    s.default_reset_pc = default_reset_pc
    req_cls, resp_cls  = mk_mem_msg( 8, 64, 64 )

    #---------------------------------------------------------------------
    # Top-Level Ports (Standard RV64GC Core Interface Contract)
    #---------------------------------------------------------------------

    s.imem             = MasterIfcRTL( req_cls, resp_cls )
    s.dmem             = MasterIfcRTL( req_cls, resp_cls )
    s.mngr2proc        = RecvIfcRTL( Bits64 )
    s.proc2mngr        = SendIfcRTL( Bits64 )
    s.core_id          = InPort ( Bits64 )
    s.reset_pc         = InPort ( Bits64 )
    s.mtime            = InPort ( Bits64 )
    s.meip             = InPort ( Bits1  )
    s.seip             = InPort ( Bits1  )
    s.mtip             = InPort ( Bits1  )
    s.msip             = InPort ( Bits1  )

    s.commit_inst      = OutPort( Bits1  )
    s.commit_pc        = OutPort( Bits64 )
    s.commit_inst_bits = OutPort( Bits32 )
    s.pc_out           = OutPort( Bits64 )
    s.priv_out         = OutPort( Bits2  )
    s.minstret_out     = OutPort( Bits64 )
    s.mcycle_out       = OutPort( Bits64 )
    s.stats_en         = OutPort( Bits1  )
    s.halted           = OutPort( Bits1  )

    #---------------------------------------------------------------------
    # Structural Composition: Ctrl + Dpath
    #---------------------------------------------------------------------

    s.ctrl  = InOrderProcCtrl()
    s.dpath = InOrderProcDpath( default_reset_pc=default_reset_pc )

    # External stream handshakes <-> Ctrl
    s.imem.req.val       //= s.ctrl.imem_req_val
    s.ctrl.imem_req_rdy  //= s.imem.req.rdy
    s.ctrl.imem_resp_val //= s.imem.resp.val
    s.imem.resp.rdy      //= s.ctrl.imem_resp_rdy

    s.dmem.req.val       //= s.ctrl.dmem_req_val
    s.ctrl.dmem_req_rdy  //= s.dmem.req.rdy
    s.ctrl.dmem_resp_val //= s.dmem.resp.val
    s.dmem.resp.rdy      //= s.ctrl.dmem_resp_rdy

    s.ctrl.mngr2proc_val //= s.mngr2proc.val
    s.mngr2proc.rdy      //= s.ctrl.mngr2proc_rdy
    s.proc2mngr.val      //= s.ctrl.proc2mngr_val
    s.ctrl.proc2mngr_rdy //= s.proc2mngr.rdy

    @update
    def up_resp_err():
      s.ctrl.imem_resp_err @= (
        b1( 1 ) if s.imem.resp.msg.test != b2( 0 ) else b1( 0 )
      )
      s.ctrl.dmem_resp_err @= (
        b1( 1 ) if s.dmem.resp.msg.test != b2( 0 ) else b1( 0 )
      )

    # External payloads, system inputs & observability <-> Dpath
    s.imem.req.msg        //= s.dpath.imem_req_msg
    s.dpath.imem_resp_msg //= s.imem.resp.msg
    s.dmem.req.msg        //= s.dpath.dmem_req_msg
    s.dpath.dmem_resp_msg //= s.dmem.resp.msg
    s.dpath.dmem_req_rdy  //= s.dmem.req.rdy
    s.dpath.dmem_resp_val //= s.dmem.resp.val
    s.dpath.mngr2proc_msg //= s.mngr2proc.msg
    s.proc2mngr.msg       //= s.dpath.proc2mngr_msg

    s.dpath.core_id  //= s.core_id
    s.dpath.reset_pc //= s.reset_pc
    s.dpath.mtime    //= s.mtime
    s.dpath.meip     //= s.meip
    s.dpath.seip     //= s.seip
    s.dpath.mtip     //= s.mtip
    s.dpath.msip     //= s.msip

    s.commit_inst      //= s.dpath.commit_inst
    s.commit_pc        //= s.dpath.commit_pc
    s.commit_inst_bits //= s.dpath.commit_inst_bits
    s.pc_out           //= s.dpath.pc_out
    s.priv_out         //= s.dpath.priv_out
    s.minstret_out     //= s.dpath.minstret_out
    s.mcycle_out       //= s.dpath.mcycle_out
    s.stats_en         //= s.dpath.stats_en
    s.halted           //= s.dpath.halted

    # Ctrl -> Dpath control signals
    s.dpath.if_id_valid       //= s.ctrl.if_id_valid_out
    s.dpath.id_ex_valid       //= s.ctrl.id_ex_valid_out
    s.dpath.ex_mem_valid      //= s.ctrl.ex_mem_valid_out
    s.dpath.mem_wb_valid      //= s.ctrl.mem_wb_valid_out
    s.dpath.lsu_state         //= s.ctrl.lsu_state_out
    s.dpath.ptw_for_dmem      //= s.ctrl.ptw_for_dmem_out
    s.dpath.if_wait_imem      //= s.ctrl.if_wait_imem_out
    s.dpath.if_hi_pending     //= s.ctrl.if_hi_pending_out
    s.dpath.ex_fpu_use_reg    //= s.ctrl.ex_fpu_use_reg

    s.dpath.wb_we_x           //= s.ctrl.wb_we_x_out
    s.dpath.wb_we_f           //= s.ctrl.wb_we_f_out

    s.dpath.dmem_req_sel      //= s.ctrl.dmem_req_sel
    s.dpath.fpu_req_val       //= s.ctrl.fpu_req_val
    s.dpath.tlb_flush_all     //= s.ctrl.tlb_flush_all
    s.dpath.itlb_refill_en    //= s.ctrl.itlb_refill_en
    s.dpath.dtlb_refill_en    //= s.ctrl.dtlb_refill_en
    s.dpath.ptw_start_dmem    //= s.ctrl.ptw_start_dmem
    s.dpath.ptw_start_imem    //= s.ctrl.ptw_start_imem
    s.dpath.ptw_kill          //= s.ctrl.ptw_kill

    s.dpath.flush_all         //= s.ctrl.flush_all_out
    s.dpath.flush_icache      //= s.ctrl.flush_icache_out
    s.dpath.redir_sel         //= s.ctrl.redir_sel_out
    s.dpath.ex_fire_mispred   //= s.ctrl.ex_fire_mispred

    s.dpath.csr_wen           //= s.ctrl.csr_wen
    s.dpath.csr_mret_en       //= s.ctrl.csr_mret_en
    s.dpath.csr_sret_en       //= s.ctrl.csr_sret_en
    s.dpath.csr_fs_dirty      //= s.ctrl.csr_fs_dirty
    s.dpath.csr_trap_en       //= s.ctrl.csr_trap_en
    s.dpath.csr_trap_is_irq   //= s.ctrl.csr_trap_is_irq
    s.dpath.csr_trap_cause    //= s.ctrl.csr_trap_cause
    s.dpath.trap_epc_sel      //= s.ctrl.trap_epc_sel
    s.dpath.trap_tval_sel     //= s.ctrl.trap_tval_sel

    s.dpath.id_csr_xrf_wen    //= s.ctrl.id_csr_xrf_wen
    s.dpath.wb_xrf_wen        //= s.ctrl.wb_xrf_wen
    s.dpath.wb_frf_wen        //= s.ctrl.wb_frf_wen
    s.dpath.commit_wb_en      //= s.ctrl.commit_wb_en
    s.dpath.commit_id_en      //= s.ctrl.commit_id_en
    s.dpath.arch_pc_wb_en     //= s.ctrl.arch_pc_wb_en
    s.dpath.arch_pc_id_sel    //= s.ctrl.arch_pc_id_sel

    s.dpath.ic_fill_en        //= s.ctrl.ic_fill_en
    s.dpath.ic_snoop_en       //= s.ctrl.ic_snoop_en
    s.dpath.ic_snoop_lsu_pa   //= s.ctrl.ic_snoop_lsu_pa

    s.dpath.bpu_upd_en        //= s.ctrl.bpu_upd_en
    s.dpath.bpu_spec_en       //= s.ctrl.bpu_spec_en

    s.dpath.if_id_load_en     //= s.ctrl.if_id_load_en
    s.dpath.if_id_load_exc    //= s.ctrl.if_id_load_exc
    s.dpath.if_id_exc_src     //= s.ctrl.if_id_exc_src
    s.dpath.if_latch_lo16     //= s.ctrl.if_latch_lo16
    s.dpath.if_latch_fill_pa  //= s.ctrl.if_latch_fill_pa
    s.dpath.fetch_pc_adv      //= s.ctrl.fetch_pc_adv

    s.dpath.id_ex_load_en     //= s.ctrl.id_ex_load_en
    s.dpath.id_ex_hold_fwd    //= s.ctrl.id_ex_hold_fwd
    s.dpath.ex_fpu_cap_en     //= s.ctrl.ex_fpu_cap_en
    s.dpath.ex_mem_load_en    //= s.ctrl.ex_mem_load_en
    s.dpath.mem_wb_load_en    //= s.ctrl.mem_wb_load_en
    s.dpath.mem_wb_src        //= s.ctrl.mem_wb_src

    s.dpath.lsu_latch_pa      //= s.ctrl.lsu_latch_pa
    s.dpath.lsu_split_step    //= s.ctrl.lsu_split_step
    s.dpath.lsu_reset_split   //= s.ctrl.lsu_reset_split
    s.dpath.amo_latch_old     //= s.ctrl.amo_latch_old
    s.dpath.lr_set_en         //= s.ctrl.lr_set_en
    s.dpath.lr_clr_en         //= s.ctrl.lr_clr_en
    s.dpath.lr_clr_if_match   //= s.ctrl.lr_clr_if_match
    s.dpath.lr_clr_use_lsu_pa //= s.ctrl.lr_clr_use_lsu_pa

    # Dpath -> Ctrl status signals
    s.ctrl.imem_epoch_match //= s.dpath.imem_epoch_match
    s.ctrl.if_tlb_ok        //= s.dpath.if_tlb_ok
    s.ctrl.if_need_walk     //= s.dpath.if_need_walk
    s.ctrl.if_fault         //= s.dpath.if_fault
    s.ctrl.ic_hit           //= s.dpath.ic_hit
    s.ctrl.ic_byp_hit       //= s.dpath.ic_byp_hit
    s.ctrl.if_straddle      //= s.dpath.if_straddle

    s.ctrl.if_id_exc        //= s.dpath.if_id_exc_out
    s.ctrl.if_id_exc_cause  //= s.dpath.if_id_exc_cause_out
    s.ctrl.id_inst          //= s.dpath.id_inst
    s.ctrl.id_illegal       //= s.dpath.id_illegal
    s.ctrl.id_is_serial     //= s.dpath.id_is_serial
    s.ctrl.id_rs1           //= s.dpath.id_rs1
    s.ctrl.id_rs2           //= s.dpath.id_rs2
    s.ctrl.id_rs3           //= s.dpath.id_rs3
    s.ctrl.id_use_rs1_x     //= s.dpath.id_use_rs1_x
    s.ctrl.id_use_rs2_x     //= s.dpath.id_use_rs2_x
    s.ctrl.id_use_rs1_f     //= s.dpath.id_use_rs1_f
    s.ctrl.id_use_rs2_f     //= s.dpath.id_use_rs2_f
    s.ctrl.id_use_rs3_f     //= s.dpath.id_use_rs3_f
    s.ctrl.id_is_lr         //= s.dpath.id_is_lr
    s.ctrl.id_is_sc         //= s.dpath.id_is_sc
    s.ctrl.id_is_amo        //= s.dpath.id_is_amo

    s.ctrl.id_ex_rd         //= s.dpath.id_ex_rd_out
    s.ctrl.id_ex_we_x       //= s.dpath.id_ex_we_x_out
    s.ctrl.id_ex_we_f       //= s.dpath.id_ex_we_f_out
    s.ctrl.id_ex_is_load    //= s.dpath.id_ex_is_load_out
    s.ctrl.id_ex_is_lr      //= s.dpath.id_ex_is_lr_out
    s.ctrl.id_ex_is_sc      //= s.dpath.id_ex_is_sc_out
    s.ctrl.id_ex_is_amo     //= s.dpath.id_ex_is_amo_out
    s.ctrl.id_ex_is_fpu     //= s.dpath.id_ex_is_fpu_out
    s.ctrl.ex_mispred       //= s.dpath.ex_mispred
    s.ctrl.fpu_resp_val     //= s.dpath.fpu_resp_val

    s.ctrl.ex_mem_exc       //= s.dpath.ex_mem_exc_out
    s.ctrl.ex_mem_is_load   //= s.dpath.ex_mem_is_load_out
    s.ctrl.ex_mem_is_store  //= s.dpath.ex_mem_is_store_out
    s.ctrl.ex_mem_split     //= s.dpath.ex_mem_split_out
    s.ctrl.ex_mem_is_lr     //= s.dpath.ex_mem_is_lr_out
    s.ctrl.ex_mem_is_sc     //= s.dpath.ex_mem_is_sc_out
    s.ctrl.ex_mem_is_amo    //= s.dpath.ex_mem_is_amo_out
    s.ctrl.mem_tlb_ok       //= s.dpath.mem_tlb_ok
    s.ctrl.mem_need_walk    //= s.dpath.mem_need_walk
    s.ctrl.mem_fault        //= s.dpath.mem_fault
    s.ctrl.mem_sc_fail      //= s.dpath.mem_sc_fail
    s.ctrl.lsu_last_byte    //= s.dpath.lsu_last_byte

    s.ctrl.mem_wb_rd        //= s.dpath.mem_wb_rd_out
    s.ctrl.mem_wb_we_x      //= s.dpath.mem_wb_we_x_out
    s.ctrl.mem_wb_we_f      //= s.dpath.mem_wb_we_f_out
    s.ctrl.mem_wb_wait_dmem //= s.dpath.mem_wb_wait_dmem_out
    s.ctrl.mem_wb_is_store  //= s.dpath.mem_wb_is_store_out
    s.ctrl.mem_wb_is_sc     //= s.dpath.mem_wb_is_sc_out
    s.ctrl.mem_wb_exc       //= s.dpath.mem_wb_exc_out
    s.ctrl.mem_wb_exc_cause //= s.dpath.mem_wb_exc_cause_out

    s.ctrl.csr_priv         //= s.dpath.csr_priv
    s.ctrl.csr_rvalid       //= s.dpath.csr_rvalid
    s.ctrl.csr_ro_csr       //= s.dpath.csr_ro_csr
    s.ctrl.csr_tvm          //= s.dpath.csr_tvm
    s.ctrl.csr_tw           //= s.dpath.csr_tw
    s.ctrl.csr_tsr          //= s.dpath.csr_tsr
    s.ctrl.csr_irq_pending  //= s.dpath.csr_irq_pending
    s.ctrl.csr_irq_cause    //= s.dpath.csr_irq_cause
    s.ctrl.csr_wfi_wake     //= s.dpath.csr_wfi_wake
    s.ctrl.csr_satp_wr_ok   //= s.dpath.csr_satp_wr_ok

    s.ctrl.ptw_state        //= s.dpath.ptw_state
    s.ctrl.ptw_done_ok      //= s.dpath.ptw_done_ok
    s.ctrl.ptw_done_fault   //= s.dpath.ptw_done_fault

  #-----------------------------------------------------------------------
  # Line Trace (ECE 4750 Fixed-Width 5-Stage Style)
  #-----------------------------------------------------------------------

  def line_trace( s ):
    flush_wb = bool( int( s.ctrl.wb_trap_out ) or int( s.ctrl.take_irq_out ) )
    flush_ex = bool( flush_wb or int( s.dpath.ex_mispred ) )
    mngr_blk = bool(
      int( s.ctrl.id_exec_serial_out ) and (
        ( int( s.mngr2proc.rdy ) and not int( s.mngr2proc.val ) ) or
        ( int( s.proc2mngr.val ) and not int( s.proc2mngr.rdy ) )
      )
    )

    # F stage (8 chars)
    if flush_ex:
      f_s = "~".ljust( 8 )
    elif int( s.ctrl.if_stall_out ) or int( s.ctrl.if_wait_imem_out ):
      f_s = "#".ljust( 8 )
    else:
      f_s = f"{int( s.dpath.fetch_pc ):08x}"

    # D stage (22 chars: full disassembly)
    if not int( s.ctrl.if_id_valid_out ):
      d_s = " ".ljust( 22 )
    elif flush_ex:
      d_s = "~".ljust( 22 )
    elif ( int( s.ctrl.id_stall_out ) and
           not int( s.ctrl.id_exec_serial_out ) ) or mngr_blk:
      d_s = "#".ljust( 22 )
    else:
      d_s = disassemble_inst( int( s.dpath.if_id_raw ) )[ :22 ].ljust( 22 )

    # X stage (4 chars: tiny mnemonic)
    if not int( s.ctrl.id_ex_valid_out ):
      x_s = "    "
    elif flush_wb:
      x_s = "~   "
    elif int( s.ctrl.ex_stall_out ):
      x_s = "#   "
    else:
      x_s = disassemble_inst_tiny( int( s.dpath.id_ex_raw ) )

    # M stage (4 chars: tiny mnemonic)
    if not int( s.ctrl.ex_mem_valid_out ):
      m_s = "    "
    elif flush_wb:
      m_s = "~   "
    elif int( s.ctrl.mem_stall_out ):
      m_s = "#   "
    else:
      m_s = disassemble_inst_tiny( int( s.dpath.ex_mem_raw ) )

    # W stage (4 chars: tiny mnemonic)
    if not int( s.ctrl.mem_wb_valid_out ):
      w_s = "    "
    elif int( s.ctrl.wb_stall_out ):
      w_s = "#   "
    else:
      w_s = disassemble_inst_tiny( int( s.dpath.mem_wb_raw ) )

    return f"[{f_s}|{d_s}|{x_s}|{m_s}|{w_s}]"

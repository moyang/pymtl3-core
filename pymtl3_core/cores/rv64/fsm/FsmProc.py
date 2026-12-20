"""
==========================================================================
FsmProc.py
==========================================================================
Reference non-pipelined, single-issue, multi-cycle FSM RV64GC processor
core (`FsmProc`) following Christopher Batten / ECE 4750 structural
Ctrl/Dpath decomposition.

Structurally composes:
  - `FsmProcCtrl`  : Control FSM, system/Zicsr privilege checks, unified
                     trap arbitrator, and acyclic `val`/`rdy` handshakes.
  - `FsmProcDpath` : Architectural state & shared Phase 2 units
                     (`RvcDecomp`, `InstDecode`, `IntRegFile`,
                     `FpRegFile`, `IntAluMulDiv`, `Fpu`, `AmoAlu`,
                     `LoadAlign`, `AddrAlignCheck`, `CsrFile`, `Sv39Tlb`,
                     `Sv39PermCheck`, `Sv39Ptw`).

Conforms to `pymtl3_core.cores.interface`, compiles with zero Python
fallback blocks under both `RustCompiledPassGroup` and
`CppCompiledPassGroup`, and exports ECE 4750 fixed-width `line_trace()`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

from ....isa.disasm import disassemble_inst
from ....units.Sv39Ptw import PTW_REQ
from .FsmProcCtrl import (
  FsmProcCtrl,
  ST_AMO_WR_REQ,
  ST_AMO_WR_WAIT,
  ST_EXEC,
  ST_FETCH_CHECK,
  ST_FETCH_HI_REQ,
  ST_FETCH_HI_WAIT,
  ST_FETCH_HI_XLATE,
  ST_FETCH_REQ,
  ST_FETCH_WAIT,
  ST_FPU_WAIT,
  ST_LSU_XLATE,
  ST_MEM_REQ,
  ST_MEM_WAIT,
  ST_PTW,
  ST_WFI,
)
from .FsmProcDpath import FsmProcDpath

#-------------------------------------------------------------------------
# FsmProc
#-------------------------------------------------------------------------

class FsmProc( Component ):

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

    s.ctrl  = FsmProcCtrl()
    s.dpath = FsmProcDpath( default_reset_pc=default_reset_pc )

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
    s.dpath.state           //= s.ctrl.state_out
    s.dpath.imem_req_fast   //= s.ctrl.imem_req_fast
    s.dpath.dmem_req_sel    //= s.ctrl.dmem_req_sel
    s.dpath.fpu_req_val     //= s.ctrl.fpu_req_val
    s.dpath.tlb_flush_all   //= s.ctrl.tlb_flush_all

    s.dpath.pc_en           //= s.ctrl.pc_en
    s.dpath.pc_sel          //= s.ctrl.pc_sel

    s.dpath.xrf_wen         //= s.ctrl.xrf_wen
    s.dpath.xrf_wsel        //= s.ctrl.xrf_wsel
    s.dpath.frf_wen         //= s.ctrl.frf_wen
    s.dpath.frf_wsel        //= s.ctrl.frf_wsel
    s.dpath.rd_sel          //= s.ctrl.rd_sel

    s.dpath.csr_wen         //= s.ctrl.csr_wen
    s.dpath.csr_mret_en     //= s.ctrl.csr_mret_en
    s.dpath.csr_sret_en     //= s.ctrl.csr_sret_en
    s.dpath.csr_fs_dirty    //= s.ctrl.csr_fs_dirty
    s.dpath.csr_fflags_en   //= s.ctrl.csr_fflags_en
    s.dpath.csr_trap_en     //= s.ctrl.csr_trap_en
    s.dpath.csr_trap_is_irq //= s.ctrl.csr_trap_is_irq
    s.dpath.csr_trap_cause  //= s.ctrl.csr_trap_cause
    s.dpath.trap_tval_sel   //= s.ctrl.trap_tval_sel

    s.dpath.ptw_start       //= s.ctrl.ptw_start

    s.dpath.fetch_paddr_en  //= s.ctrl.fetch_paddr_en
    s.dpath.ibuf_load_en    //= s.ctrl.ibuf_load_en
    s.dpath.ibuf_inval_en   //= s.ctrl.ibuf_inval_en
    s.dpath.fetch_lo16_en   //= s.ctrl.fetch_lo16_en
    s.dpath.fetch_lo16_imem //= s.ctrl.fetch_lo16_imem
    s.dpath.raw_inst_en     //= s.ctrl.raw_inst_en
    s.dpath.raw_inst_sel    //= s.ctrl.raw_inst_sel

    s.dpath.lsu_init_en     //= s.ctrl.lsu_init_en
    s.dpath.lsu_mem_latch   //= s.ctrl.lsu_mem_latch
    s.dpath.lsu_split_step  //= s.ctrl.lsu_split_step
    s.dpath.amo_latch_old   //= s.ctrl.amo_latch_old
    s.dpath.lr_set_en       //= s.ctrl.lr_set_en
    s.dpath.lr_clr_en       //= s.ctrl.lr_clr_en
    s.dpath.lr_clr_if_match //= s.ctrl.lr_clr_if_match

    s.dpath.fpu_latch_en    //= s.ctrl.fpu_latch_en
    s.dpath.commit_en       //= s.ctrl.commit_en

    # Dpath -> Ctrl status signals
    s.ctrl.dec_inst        //= s.dpath.dec_inst
    s.ctrl.rvc_illegal     //= s.dpath.rvc_illegal
    s.ctrl.dec_illegal     //= s.dpath.dec_illegal
    s.ctrl.dec_we_x        //= s.dpath.dec_we_x
    s.ctrl.dec_we_f        //= s.dpath.dec_we_f
    s.ctrl.dec_is_br       //= s.dpath.dec_is_br
    s.ctrl.dec_is_jal      //= s.dpath.dec_is_jal
    s.ctrl.dec_is_jalr     //= s.dpath.dec_is_jalr
    s.ctrl.dec_is_load     //= s.dpath.dec_is_load
    s.ctrl.dec_is_store    //= s.dpath.dec_is_store
    s.ctrl.dec_is_lr       //= s.dpath.dec_is_lr
    s.ctrl.dec_is_sc       //= s.dpath.dec_is_sc
    s.ctrl.dec_is_amo      //= s.dpath.dec_is_amo
    s.ctrl.dec_is_fpu      //= s.dpath.dec_is_fpu
    s.ctrl.dec_is_fence_i  //= s.dpath.dec_is_fence_i
    s.ctrl.dec_is_system   //= s.dpath.dec_is_system
    s.ctrl.br_taken        //= s.dpath.br_taken
    s.ctrl.align_mis       //= s.dpath.align_mis

    s.ctrl.csr_priv        //= s.dpath.csr_priv
    s.ctrl.csr_rvalid      //= s.dpath.csr_rvalid
    s.ctrl.csr_ro_csr      //= s.dpath.csr_ro_csr
    s.ctrl.csr_tvm         //= s.dpath.csr_tvm
    s.ctrl.csr_tw          //= s.dpath.csr_tw
    s.ctrl.csr_tsr         //= s.dpath.csr_tsr
    s.ctrl.csr_irq_pending //= s.dpath.csr_irq_pending
    s.ctrl.csr_irq_cause   //= s.dpath.csr_irq_cause
    s.ctrl.csr_wfi_wake    //= s.dpath.csr_wfi_wake

    s.ctrl.mmu_tlb_ok      //= s.dpath.mmu_tlb_ok
    s.ctrl.mmu_need_walk   //= s.dpath.mmu_need_walk
    s.ctrl.mmu_fault       //= s.dpath.mmu_fault
    s.ctrl.ibuf_hit        //= s.dpath.ibuf_hit
    s.ctrl.ibuf_straddle   //= s.dpath.ibuf_straddle
    s.ctrl.imem_straddle   //= s.dpath.imem_straddle
    s.ctrl.sc_will_fail    //= s.dpath.sc_will_fail

    s.ctrl.ptw_state       //= s.dpath.ptw_state
    s.ctrl.ptw_done_ok     //= s.dpath.ptw_done_ok
    s.ctrl.ptw_done_fault  //= s.dpath.ptw_done_fault
    s.ctrl.ptw_fault_cause //= s.dpath.ptw_fault_cause

    s.ctrl.lsu_split_r     //= s.dpath.lsu_split_r_out
    s.ctrl.lsu_is_store_r  //= s.dpath.lsu_is_store_r_out
    s.ctrl.lsu_is_fp_r     //= s.dpath.lsu_is_fp_r_out
    s.ctrl.lsu_is_lr_r     //= s.dpath.lsu_is_lr_r_out
    s.ctrl.lsu_is_sc_r     //= s.dpath.lsu_is_sc_r_out
    s.ctrl.lsu_is_amo_r    //= s.dpath.lsu_is_amo_r_out
    s.ctrl.lsu_last_byte   //= s.dpath.lsu_last_byte

    s.ctrl.fpu_resp_val    //= s.dpath.fpu_resp_val
    s.ctrl.fpu_to_int_r    //= s.dpath.fpu_to_int_r_out

  #-----------------------------------------------------------------------
  # Line Trace (ECE 4750 Fixed-Width Style)
  #-----------------------------------------------------------------------

  def line_trace( s ):
    st     = int( s.ctrl.state_r )
    ptw_st = int( s.dpath.ptw.state_out )
    tags   = {
      ST_FETCH_CHECK    : "FC", ST_FETCH_REQ      : "FR",
      ST_FETCH_WAIT     : "FW", ST_FETCH_HI_XLATE : "HX",
      ST_FETCH_HI_REQ   : "HR", ST_FETCH_HI_WAIT  : "HW",
      ST_EXEC           : "EX", ST_LSU_XLATE      : "LX",
      ST_MEM_REQ        : "MR", ST_MEM_WAIT       : "MW",
      ST_AMO_WR_REQ     : "AR", ST_AMO_WR_WAIT    : "AW",
      ST_FPU_WAIT       : "FP", ST_WFI            : "WF",
    }
    if st == ST_PTW:
      tag = "PR" if ptw_st == PTW_REQ else "PW"
    else:
      tag = tags.get( st, "??" )

    pc_s     = f"{int( s.dpath.pc ):08x}"
    wait_sts = (
      ST_FETCH_WAIT, ST_FETCH_HI_WAIT,
      ST_MEM_WAIT, ST_AMO_WR_WAIT, ST_FPU_WAIT, ST_WFI,
    )
    fetch_sts = (
      ST_FETCH_CHECK, ST_FETCH_REQ,
      ST_FETCH_HI_XLATE, ST_FETCH_HI_REQ,
    )
    mngr_blk = (
      ( int( s.mngr2proc.rdy ) and not int( s.mngr2proc.val ) ) or
      ( int( s.proc2mngr.val ) and not int( s.proc2mngr.rdy ) )
    )
    is_ptw_wait = ( st == ST_PTW ) and ( ptw_st != PTW_REQ )
    is_ptw_req  = ( st == ST_PTW ) and ( ptw_st == PTW_REQ )

    if st in wait_sts or is_ptw_wait or ( st == ST_EXEC and mngr_blk ):
      inst_s = "#".ljust( 22 )
    elif st in fetch_sts or is_ptw_req:
      inst_s = " ".ljust( 22 )
    else:
      inst_s = disassemble_inst( int( s.dpath.dec_inst ) )[ :22 ].ljust( 22 )

    return f"[({tag}){pc_s}|{inst_s}]"

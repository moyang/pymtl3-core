"""
==========================================================================
OooProc.py
==========================================================================
Configurable W-wide (default W=5) superscalar out-of-order RV64GC
(RV64IMAFDC + Zicsr + Zifencei + Privileged v1.12 M/S/U + Sv39) processor.

Structurally composes modular microarchitectural pipeline units and
reusable structures:
  - `FetchFrontend`    (`L1ICache(128,4)`, `BranchPred(64,8,W,W)`,
                        `Sv39Tlb`, `Sv39PermCheck`, `FetchQueue(W)`)
  - `DecodeRenameUnit` (`W x RvcDecomp`, `W x InstDecode`,
                        `RenameTable(W,32)`)
  - `ReorderBuffer`    (32-entry circular ROB, W-wide commit & squash)
  - `IssueQueue`       (16-entry age-ordered IQ, W ALU + 1 MEM + 1 FPU)
  - `ExecCluster`      (`W x IntAluMulDiv`, `Fpu`, branch mispredict arb)
  - `OooLsuUnit`       (`Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw`,
                        `StoreQueue(W,8,32)`, `AmoAlu`, `LoadAlign` x3,
                        `AddrAlignCheck`, head split/AMO engine)
  - `CommitUnit`       (`CsrFile`, `IntRegFile`, `FpRegFile`, W-wide
                        commit, serialized SYSTEM/CSR/FENCE, `mngr` ifc)

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

from ....isa.disasm import disassemble_inst_tiny
from ....structures.IssueQueue import IssueQueue
from ....structures.ReorderBuffer import ReorderBuffer
from .CommitUnit import CommitUnit
from .DecodeRenameUnit import DecodeRenameUnit
from .ExecCluster import ExecCluster
from .FetchFrontend import FetchFrontend
from .OooLsuUnit import DM_COMMIT_ST, DM_NONE, HEAD_IDLE, OooLsuUnit

#-------------------------------------------------------------------------
# OooProc
#-------------------------------------------------------------------------

class OooProc( Component ):

  def construct( s, default_reset_pc: int = 0x00001000, width: int = 5 ):
    if not isinstance( width, int ) or width < 1 or width > 8:
      raise ValueError(
        f"OOO superscalar width must be an int in [1, 8], got {width!r}"
      )

    s.default_reset_pc = default_reset_pc
    s.width            = width
    rob_size           = 32
    iq_size            = 16
    sq_size            = 8

    req_cls, resp_cls  = mk_mem_msg( 8, 64, 64 )

    #---------------------------------------------------------------------
    # Top-Level Ports (Standard RV64GC + Batten Manager Interface)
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
    # Modular Pipeline Subunits
    #---------------------------------------------------------------------

    s.fe     = FetchFrontend(
      width=width, default_reset_pc=default_reset_pc,
    )
    s.rename = DecodeRenameUnit(
      width=width, rob_size=rob_size, sq_size=sq_size, iq_size=iq_size,
    )
    s.rob    = ReorderBuffer( width=width, rob_size=rob_size )
    s.iq     = IssueQueue(
      width=width, iq_size=iq_size, rob_size=rob_size, sq_size=sq_size,
    )
    s.exec_u = ExecCluster( width=width, rob_size=rob_size )
    s.lsu    = OooLsuUnit(
      width=width, rob_size=rob_size, sq_size=sq_size, iq_size=iq_size,
    )
    s.commit = CommitUnit(
      width=width, rob_size=rob_size, default_reset_pc=default_reset_pc,
    )

    #---------------------------------------------------------------------
    # Top-Level External & Observability Connections
    #---------------------------------------------------------------------

    s.fe.reset_pc        //= s.reset_pc
    s.commit.reset_pc    //= s.reset_pc
    s.commit.core_id     //= s.core_id
    s.commit.mtime       //= s.mtime
    s.commit.meip        //= s.meip
    s.commit.seip        //= s.seip
    s.commit.mtip        //= s.mtip
    s.commit.msip        //= s.msip

    s.commit_inst        //= s.commit.commit_inst
    s.commit_pc          //= s.commit.commit_pc
    s.commit_inst_bits   //= s.commit.commit_inst_bits
    s.pc_out             //= s.commit.arch_pc_out
    s.priv_out           //= s.commit.priv_out
    s.minstret_out       //= s.commit.minstret_out
    s.mcycle_out         //= s.commit.mcycle_out
    s.stats_en           //= s.commit.stats_en
    s.halted             //= b1( 0 )

    #---------------------------------------------------------------------
    # FetchFrontend <-> Pipeline Connections
    #---------------------------------------------------------------------

    s.fe.priv                //= s.commit.priv_out
    s.fe.satp                //= s.commit.satp_out
    s.fe.mstatus             //= s.commit.mstatus_out
    s.fe.wfi_stall           //= s.commit.wfi_stall_out
    s.fe.commit_trap         //= s.rob.commit_trap
    s.fe.take_irq            //= s.commit.take_irq
    s.fe.br_mispred          //= s.exec_u.br_mispred
    s.fe.br_mispred_tgt      //= s.exec_u.br_mispred_tgt
    s.fe.exec_serial         //= s.commit.exec_serial
    s.fe.launch_amo          //= s.commit.launch_amo
    s.fe.flush_all           //= s.commit.flush_all
    s.fe.flush_icache        //= s.commit.flush_icache
    s.fe.flush_tlb           //= s.commit.flush_tlb
    s.fe.trap_en             //= s.commit.trap_en_out
    s.fe.trap_pc             //= s.commit.trap_pc_out
    s.fe.redirect_en         //= s.commit.redirect_en_out
    s.fe.redirect_pc         //= s.commit.redirect_pc_out
    s.fe.disp_cnt            //= s.rename.disp_cnt

    for k in range( width ):
      s.fe.bpu_upd_en[ k ]      //= s.commit.bpu_upd_en[ k ]
      s.fe.bpu_upd_pc[ k ]      //= s.commit.bpu_upd_pc[ k ]
      s.fe.bpu_upd_is_br[ k ]   //= s.commit.bpu_upd_is_br[ k ]
      s.fe.bpu_upd_taken[ k ]   //= s.commit.bpu_upd_taken[ k ]
      s.fe.bpu_upd_target[ k ]  //= s.commit.bpu_upd_target[ k ]
      s.fe.bpu_upd_br_type[ k ] //= s.commit.bpu_upd_br_type[ k ]
      s.fe.bpu_upd_ghr[ k ]     //= s.commit.bpu_upd_ghr[ k ]

    s.fe.bpu_restore_is_br   //= s.exec_u.br_mispred_isbr
    s.fe.bpu_restore_taken   //= s.exec_u.br_mispred_tkn
    s.fe.bpu_restore_br_type //= s.exec_u.br_mispred_type
    s.fe.bpu_restore_ghr     //= s.exec_u.br_mispred_ghr
    s.fe.bpu_restore_ras_sp  //= s.exec_u.br_mispred_rsp
    s.fe.bpu_restore_link    //= s.exec_u.br_mispred_link

    s.fe.ic_snoop_en         //= s.lsu.ic_snoop_en
    s.fe.ic_snoop_paddr      //= s.lsu.ic_snoop_paddr
    s.fe.itlb_refill_en      //= s.lsu.itlb_refill_en
    s.fe.itlb_refill_vpn     //= s.lsu.itlb_refill_vpn
    s.fe.itlb_refill_asid    //= s.lsu.itlb_refill_asid
    s.fe.itlb_refill_ppn     //= s.lsu.itlb_refill_ppn
    s.fe.itlb_refill_flags   //= s.lsu.itlb_refill_flags
    s.fe.itlb_refill_level   //= s.lsu.itlb_refill_level
    s.fe.ptw_imem_fault      //= s.lsu.ptw_imem_fault
    s.fe.ptw_fault_cause     //= s.lsu.ptw_fault_cause
    s.fe.ptw_fault_tval      //= s.lsu.ptw_fault_tval

    #---------------------------------------------------------------------
    # DecodeRenameUnit <-> Fetch / ROB / SQ / IQ / ARF / CDBs
    #---------------------------------------------------------------------

    s.rename.f2d_cnt         //= s.fe.f2d_cnt
    for k in range( width ):
      s.rename.f2d_pc[ k ]          //= s.fe.f2d_pc[ k ]
      s.rename.f2d_raw[ k ]         //= s.fe.f2d_raw[ k ]
      s.rename.f2d_pred_taken[ k ]  //= s.fe.f2d_pred_taken[ k ]
      s.rename.f2d_pred_target[ k ] //= s.fe.f2d_pred_target[ k ]
      s.rename.f2d_ghr[ k ]         //= s.fe.f2d_ghr[ k ]
      s.rename.f2d_ras_sp[ k ]      //= s.fe.f2d_ras_sp[ k ]
      s.rename.f2d_exc[ k ]         //= s.fe.f2d_exc[ k ]

    s.rename.fs_on           //= s.commit.fs_on_out
    s.rename.frm             //= s.commit.frm_out
    s.rename.flush_all       //= s.commit.flush_all
    s.rename.br_mispred      //= s.exec_u.br_mispred
    s.rename.br_mispred_rob  //= s.exec_u.br_mispred_rob
    s.rename.rob_head        //= s.rob.head
    s.rename.rob_tail        //= s.rob.tail
    s.rename.rob_next_head   //= s.rob.next_head
    s.rename.rob_next_cnt    //= s.rob.next_cnt
    s.rename.commit_cnt      //= s.rob.commit_cnt
    s.rename.head_pop_ld     //= s.lsu.head_pop_ld
    s.rename.head_pop_is_fp  //= s.lsu.head_retire_is_fp
    s.rename.head_pop_rd     //= s.lsu.head_retire_rd
    s.rename.sq_tail         //= s.lsu.sq_tail_out
    s.rename.sq_next_cnt     //= s.lsu.sq_next_cnt_out
    s.rename.iq_free_cnt     //= s.iq.free_cnt

    for i in range( rob_size ):
      s.rename.rob_done[ i ] //= s.rob.done[ i ]
      s.rename.rob_val[ i ]  //= s.rob.val[ i ]
      s.rename.rob_rd[ i ]   //= s.rob.rd[ i ]
      s.rename.rob_we_x[ i ] //= s.rob.we_x[ i ]
      s.rename.rob_we_f[ i ] //= s.rob.we_f[ i ]

    for i in range( 2 * width ):
      s.commit.xrf_raddr[ i ] //= s.rename.xrf_raddr[ i ]
      s.rename.xrf_rdata[ i ] //= s.commit.xrf_rdata[ i ]
    for i in range( 3 * width ):
      s.commit.frf_raddr[ i ] //= s.rename.frf_raddr[ i ]
      s.rename.frf_rdata[ i ] //= s.commit.frf_rdata[ i ]

    for p in range( width ):
      s.rename.alu_cdb_v[ p ]   //= s.exec_u.alu_cdb_v[ p ]
      s.rename.alu_cdb_rob[ p ] //= s.exec_u.alu_cdb_rob[ p ]
      s.rename.alu_cdb_val[ p ] //= s.exec_u.alu_cdb_val[ p ]
    s.rename.lsu_resp_cdb_v   //= s.lsu.lsu_resp_cdb_v
    s.rename.lsu_resp_cdb_rob //= s.lsu.lsu_resp_cdb_rob
    s.rename.lsu_resp_cdb_val //= s.lsu.lsu_resp_cdb_val
    s.rename.lsu_fwd_cdb_v    //= s.lsu.lsu_fwd_cdb_v
    s.rename.lsu_fwd_cdb_rob  //= s.lsu.lsu_fwd_cdb_rob
    s.rename.lsu_fwd_cdb_val  //= s.lsu.lsu_fwd_cdb_val
    s.rename.fpu_cdb_v        //= s.exec_u.fpu_cdb_v
    s.rename.fpu_cdb_rob      //= s.exec_u.fpu_cdb_rob
    s.rename.fpu_cdb_val      //= s.exec_u.fpu_cdb_val

    #---------------------------------------------------------------------
    # ReorderBuffer Connections
    #---------------------------------------------------------------------

    s.rob.head_idle         //= s.lsu.head_idle_out
    s.rob.dmem_is_commit_st //= s.lsu.dmem_is_commit_st_out
    s.rob.sq_head_vaddr     //= s.lsu.sq_head_vaddr_out
    s.rob.arch_pc           //= s.commit.arch_pc_out
    s.rob.head_pop_one      //= s.lsu.head_pop_one
    s.rob.flush             //= s.commit.flush_all
    s.rob.squash_en         //= s.exec_u.br_mispred
    s.rob.squash_rob        //= s.exec_u.br_mispred_rob

    for p in range( width ):
      s.rob.alu_wb_v[ p ]       //= s.exec_u.alu_cdb_v[ p ]
      s.rob.alu_wb_rob[ p ]     //= s.exec_u.alu_cdb_rob[ p ]
      s.rob.alu_wb_val[ p ]     //= s.exec_u.alu_cdb_val[ p ]
      s.rob.alu_wb_br_tkn[ p ]  //= s.exec_u.alu_br_tkn[ p ]
      s.rob.alu_wb_next_pc[ p ] //= s.exec_u.alu_br_tgt[ p ]

    s.rob.ld_resp_v         //= s.lsu.lsu_resp_cdb_v
    s.rob.ld_resp_rob       //= s.lsu.lsu_resp_cdb_rob
    s.rob.ld_resp_val       //= s.lsu.lsu_resp_cdb_val
    s.rob.ld_resp_exc       //= s.lsu.lsu_resp_exc
    s.rob.ld_resp_exc_cause //= s.lsu.lsu_resp_exc_c
    s.rob.ld_resp_exc_tval  //= s.lsu.lsu_resp_exc_tv

    s.rob.ld_fwd_v          //= s.lsu.lsu_fwd_cdb_v
    s.rob.ld_fwd_rob        //= s.lsu.lsu_fwd_cdb_rob
    s.rob.ld_fwd_val        //= s.lsu.lsu_fwd_cdb_val

    s.rob.fpu_wb_v          //= s.exec_u.fpu_cdb_v
    s.rob.fpu_wb_rob        //= s.exec_u.fpu_cdb_rob
    s.rob.fpu_wb_val        //= s.exec_u.fpu_cdb_val
    s.rob.fpu_wb_fflags     //= s.exec_u.fpu_cdb_fflags

    s.rob.st_agu_v          //= s.lsu.st_agu_fire
    s.rob.st_agu_rob        //= s.iq.sel_mem_rob
    s.rob.mem_mis_v         //= s.lsu.mem_iq_mis_fire
    s.rob.mem_mis_rob       //= s.iq.sel_mem_rob
    s.rob.mem_mis_vaddr     //= s.lsu.mem_iq_va_out
    s.rob.mem_mis_wdata     //= s.iq.sel_mem_s2_val
    s.rob.mem_flt_v         //= s.lsu.mem_iq_flt_fire
    s.rob.mem_flt_rob       //= s.iq.sel_mem_rob
    s.rob.mem_flt_cause     //= s.lsu.mem_iq_flt_cause
    s.rob.mem_flt_tval      //= s.lsu.mem_iq_va_out
    s.rob.ptw_flt_v         //= s.lsu.ptw_iq_flt_v
    s.rob.ptw_flt_rob       //= s.lsu.ptw_iq_flt_rob
    s.rob.ptw_flt_cause     //= s.lsu.ptw_fault_cause
    s.rob.ptw_flt_tval      //= s.lsu.ptw_fault_tval

    s.rob.disp_cnt          //= s.rename.disp_cnt
    for k in range( width ):
      s.rob.disp_pc[ k ]        //= s.rename.disp_pc[ k ]
      s.rob.disp_next_pc[ k ]   //= s.rename.disp_next_pc[ k ]
      s.rob.disp_raw[ k ]       //= s.rename.disp_raw[ k ]
      s.rob.disp_is_rvc[ k ]    //= s.rename.disp_is_rvc[ k ]
      s.rob.disp_rd[ k ]        //= s.rename.disp_rd[ k ]
      s.rob.disp_we_x[ k ]      //= s.rename.disp_we_x[ k ]
      s.rob.disp_we_f[ k ]      //= s.rename.disp_we_f[ k ]
      s.rob.disp_is_store[ k ]  //= s.rename.disp_is_store[ k ]
      s.rob.disp_is_ctrl[ k ]   //= s.rename.disp_is_ctrl[ k ]
      s.rob.disp_is_br[ k ]     //= s.rename.disp_is_br[ k ]
      s.rob.disp_br_type[ k ]   //= s.rename.disp_br_type[ k ]
      s.rob.disp_ghr[ k ]       //= s.rename.disp_ghr[ k ]
      s.rob.disp_ras_sp[ k ]    //= s.rename.disp_ras_sp[ k ]
      s.rob.disp_mem_is_fp[ k ] //= s.rename.disp_is_fp_mem[ k ]
      s.rob.disp_mem_size[ k ]  //= s.rename.disp_mem_size[ k ]
      s.rob.disp_mem_uns[ k ]   //= s.rename.disp_mem_uns[ k ]

    #---------------------------------------------------------------------
    # IssueQueue Connections
    #---------------------------------------------------------------------

    s.iq.rob_head          //= s.rob.head
    s.iq.has_unr_st        //= s.lsu.sq_has_unr_st
    s.iq.oldest_unr_st_age //= s.lsu.sq_oldest_unr_st_age
    s.iq.fpu_busy          //= s.exec_u.fpu_busy_out
    s.iq.flush             //= s.commit.flush_all
    s.iq.squash_en         //= s.exec_u.br_mispred
    s.iq.squash_rob        //= s.exec_u.br_mispred_rob
    s.iq.mem_dealloc_en    //= s.lsu.mem_dealloc_en
    s.iq.ptw_flt_dealloc   //= s.lsu.ptw_iq_flt_v
    s.iq.ptw_flt_iq_idx    //= s.lsu.ptw_iq_flt_iq

    # Multi-CDB wakeup ports: W ALU + LSU resp/fwd + FPU + head split
    for p in range( width ):
      s.iq.wake_v[ p ]   //= s.exec_u.alu_cdb_v[ p ]
      s.iq.wake_rob[ p ] //= s.exec_u.alu_cdb_rob[ p ]
      s.iq.wake_val[ p ] //= s.exec_u.alu_cdb_val[ p ]
    s.iq.wake_v[ width ]       //= s.lsu.lsu_resp_cdb_v
    s.iq.wake_rob[ width ]     //= s.lsu.lsu_resp_cdb_rob
    s.iq.wake_val[ width ]     //= s.lsu.lsu_resp_cdb_val
    s.iq.wake_v[ width + 1 ]   //= s.lsu.lsu_fwd_cdb_v
    s.iq.wake_rob[ width + 1 ] //= s.lsu.lsu_fwd_cdb_rob
    s.iq.wake_val[ width + 1 ] //= s.lsu.lsu_fwd_cdb_val
    s.iq.wake_v[ width + 2 ]   //= s.exec_u.fpu_cdb_v
    s.iq.wake_rob[ width + 2 ] //= s.exec_u.fpu_cdb_rob
    s.iq.wake_val[ width + 2 ] //= s.exec_u.fpu_cdb_val
    s.iq.wake_v[ width + 3 ]   //= s.lsu.head_pop_ld
    s.iq.wake_rob[ width + 3 ] //= s.rob.head
    s.iq.wake_val[ width + 3 ] //= s.lsu.head_retire_val

    s.iq.disp_cnt          //= s.rename.disp_cnt
    for k in range( width ):
      s.iq.disp_rob[ k ]       //= s.rename.disp_rob[ k ]
      s.iq.disp_fu[ k ]        //= s.rename.disp_fu[ k ]
      s.iq.disp_pc[ k ]        //= s.rename.disp_pc[ k ]
      s.iq.disp_inst_len[ k ]  //= s.rename.disp_inst_len[ k ]
      s.iq.disp_imm[ k ]       //= s.rename.disp_imm[ k ]
      s.iq.disp_alu_op[ k ]    //= s.rename.disp_alu_op[ k ]
      s.iq.disp_alu_a_pc[ k ]  //= s.rename.disp_alu_a_pc[ k ]
      s.iq.disp_alu_b_imm[ k ] //= s.rename.disp_alu_b_imm[ k ]
      s.iq.disp_is_br[ k ]     //= s.rename.disp_is_br[ k ]
      s.iq.disp_br_f3[ k ]     //= s.rename.disp_br_f3[ k ]
      s.iq.disp_is_jal[ k ]    //= s.rename.disp_is_jal[ k ]
      s.iq.disp_is_jalr[ k ]   //= s.rename.disp_is_jalr[ k ]
      s.iq.disp_br_type[ k ]   //= s.rename.disp_br_type[ k ]
      s.iq.disp_pred_tkn[ k ]  //= s.rename.disp_pred_tkn[ k ]
      s.iq.disp_pred_tgt[ k ]  //= s.rename.disp_pred_tgt[ k ]
      s.iq.disp_ghr[ k ]       //= s.rename.disp_ghr[ k ]
      s.iq.disp_ras_sp[ k ]    //= s.rename.disp_ras_sp[ k ]
      s.iq.disp_is_store[ k ]  //= s.rename.disp_is_store[ k ]
      s.iq.disp_is_fp_mem[ k ] //= s.rename.disp_is_fp_mem[ k ]
      s.iq.disp_mem_size[ k ]  //= s.rename.disp_mem_size[ k ]
      s.iq.disp_mem_uns[ k ]   //= s.rename.disp_mem_uns[ k ]
      s.iq.disp_sq_idx[ k ]    //= s.rename.disp_sq_idx[ k ]
      s.iq.disp_fpu_op[ k ]    //= s.rename.disp_fpu_op[ k ]
      s.iq.disp_fpu_dbl[ k ]   //= s.rename.disp_fpu_dbl[ k ]
      s.iq.disp_fpu_rm[ k ]    //= s.rename.disp_fpu_rm[ k ]
      s.iq.disp_s1_rdy[ k ]    //= s.rename.disp_s1_rdy[ k ]
      s.iq.disp_s1_tag[ k ]    //= s.rename.disp_s1_tag[ k ]
      s.iq.disp_s1_val[ k ]    //= s.rename.disp_s1_val[ k ]
      s.iq.disp_s2_rdy[ k ]    //= s.rename.disp_s2_rdy[ k ]
      s.iq.disp_s2_tag[ k ]    //= s.rename.disp_s2_tag[ k ]
      s.iq.disp_s2_val[ k ]    //= s.rename.disp_s2_val[ k ]
      s.iq.disp_s3_rdy[ k ]    //= s.rename.disp_s3_rdy[ k ]
      s.iq.disp_s3_tag[ k ]    //= s.rename.disp_s3_tag[ k ]
      s.iq.disp_s3_val[ k ]    //= s.rename.disp_s3_val[ k ]

    #---------------------------------------------------------------------
    # ExecCluster Connections
    #---------------------------------------------------------------------

    s.exec_u.rob_head  //= s.rob.head
    s.exec_u.flush_all //= s.commit.flush_all
    for p in range( width ):
      s.exec_u.sel_alu_v[ p ]        //= s.iq.sel_alu_v[ p ]
      s.exec_u.sel_alu_rob[ p ]      //= s.iq.sel_alu_rob[ p ]
      s.exec_u.sel_alu_pc[ p ]       //= s.iq.sel_alu_pc[ p ]
      s.exec_u.sel_alu_inst_len[ p ] //= s.iq.sel_alu_inst_len[ p ]
      s.exec_u.sel_alu_imm[ p ]      //= s.iq.sel_alu_imm[ p ]
      s.exec_u.sel_alu_op[ p ]       //= s.iq.sel_alu_op[ p ]
      s.exec_u.sel_alu_a_pc[ p ]     //= s.iq.sel_alu_a_pc[ p ]
      s.exec_u.sel_alu_b_imm[ p ]    //= s.iq.sel_alu_b_imm[ p ]
      s.exec_u.sel_alu_is_br[ p ]    //= s.iq.sel_alu_is_br[ p ]
      s.exec_u.sel_alu_br_f3[ p ]    //= s.iq.sel_alu_br_f3[ p ]
      s.exec_u.sel_alu_is_jal[ p ]   //= s.iq.sel_alu_is_jal[ p ]
      s.exec_u.sel_alu_is_jalr[ p ]  //= s.iq.sel_alu_is_jalr[ p ]
      s.exec_u.sel_alu_br_type[ p ]  //= s.iq.sel_alu_br_type[ p ]
      s.exec_u.sel_alu_pred_tkn[ p ] //= s.iq.sel_alu_pred_tkn[ p ]
      s.exec_u.sel_alu_pred_tgt[ p ] //= s.iq.sel_alu_pred_tgt[ p ]
      s.exec_u.sel_alu_ghr[ p ]      //= s.iq.sel_alu_ghr[ p ]
      s.exec_u.sel_alu_ras_sp[ p ]   //= s.iq.sel_alu_ras_sp[ p ]
      s.exec_u.sel_alu_s1_val[ p ]   //= s.iq.sel_alu_s1_val[ p ]
      s.exec_u.sel_alu_s2_val[ p ]   //= s.iq.sel_alu_s2_val[ p ]

    s.exec_u.sel_fpu_v      //= s.iq.sel_fpu_v
    s.exec_u.sel_fpu_rob    //= s.iq.sel_fpu_rob
    s.exec_u.sel_fpu_op     //= s.iq.sel_fpu_op
    s.exec_u.sel_fpu_dbl    //= s.iq.sel_fpu_dbl
    s.exec_u.sel_fpu_rm     //= s.iq.sel_fpu_rm
    s.exec_u.sel_fpu_s1_val //= s.iq.sel_fpu_s1_val
    s.exec_u.sel_fpu_s2_val //= s.iq.sel_fpu_s2_val
    s.exec_u.sel_fpu_s3_val //= s.iq.sel_fpu_s3_val

    #---------------------------------------------------------------------
    # OooLsuUnit Connections
    #---------------------------------------------------------------------

    s.lsu.priv             //= s.commit.priv_out
    s.lsu.dmem_eff_priv    //= s.commit.dmem_eff_priv
    s.lsu.satp             //= s.commit.satp_out
    s.lsu.mstatus          //= s.commit.mstatus_out
    s.lsu.rob_head         //= s.rob.head
    s.lsu.commit_trap      //= s.rob.commit_trap
    s.lsu.take_irq         //= s.commit.take_irq
    s.lsu.exec_serial      //= s.commit.exec_serial
    s.lsu.launch_amo       //= s.commit.launch_amo
    s.lsu.launch_amo_ok    //= s.commit.launch_amo_ok
    s.lsu.wfi_stall        //= s.commit.wfi_stall_out
    s.lsu.flush_pre        //= s.commit.flush_pre
    s.lsu.flush_all        //= s.commit.flush_all
    s.lsu.flush_tlb        //= s.commit.flush_tlb
    s.lsu.lr_clear_ctrl    //= s.commit.lr_clear_ctrl
    s.lsu.br_mispred       //= s.exec_u.br_mispred
    s.lsu.br_mispred_rob   //= s.exec_u.br_mispred_rob

    s.lsu.sel_mem_v        //= s.iq.sel_mem_v
    s.lsu.sel_mem_iq       //= s.iq.sel_mem_iq
    s.lsu.sel_mem_rob      //= s.iq.sel_mem_rob
    s.lsu.sel_mem_imm      //= s.iq.sel_mem_imm
    s.lsu.sel_mem_is_store //= s.iq.sel_mem_is_store
    s.lsu.sel_mem_is_fp    //= s.iq.sel_mem_is_fp_mem
    s.lsu.sel_mem_size     //= s.iq.sel_mem_size
    s.lsu.sel_mem_uns      //= s.iq.sel_mem_uns
    s.lsu.sel_mem_sq_idx   //= s.iq.sel_mem_sq_idx
    s.lsu.sel_mem_s1_val   //= s.iq.sel_mem_s1_val
    s.lsu.sel_mem_s2_val   //= s.iq.sel_mem_s2_val

    s.lsu.st_head_issue    //= s.rob.st_head_issue
    s.lsu.st_head_done     //= s.rob.st_head_done
    s.lsu.head_split_start //= s.rob.head_split_start

    s.lsu.amo_vaddr        //= s.commit.xrf_rdata[ 0 ]
    s.lsu.amo_wdata        //= s.commit.xrf_rdata[ 1 ]
    s.lsu.amo_size         //= s.rename.lane0_mem_size
    s.lsu.amo_is_lr        //= s.rename.lane0_is_lr
    s.lsu.amo_is_sc        //= s.rename.lane0_is_sc
    s.lsu.amo_is_amo       //= s.rename.lane0_is_amo
    s.lsu.amo_op           //= s.rename.lane0_amo_op
    s.lsu.amo_is_w32       //= s.rename.lane0_is_w32
    s.lsu.amo_rd           //= s.rename.lane0_rd
    s.lsu.amo_pc           //= s.fe.f2d_pc[ 0 ]
    s.lsu.amo_raw          //= s.fe.f2d_raw[ 0 ]
    s.lsu.amo_is_rvc       //= s.rename.lane0_is_rvc

    for k in range( width ):
      s.lsu.disp_en[ k ]       //= s.rename.disp_en[ k ]
      s.lsu.disp_is_store[ k ] //= s.rename.disp_is_store[ k ]
      s.lsu.disp_rob[ k ]      //= s.rename.disp_rob[ k ]
      s.lsu.disp_size[ k ]     //= s.rename.disp_mem_size[ k ]

    s.lsu.f2d_cnt          //= s.fe.f2d_cnt
    s.lsu.if_exc_hold      //= s.fe.if_exc_hold_out
    s.lsu.if_wait_imem     //= s.fe.if_wait_imem_out
    s.lsu.if_fault         //= s.fe.if_fault
    s.lsu.if_need_walk     //= s.fe.if_need_walk
    s.lsu.if_va            //= s.fe.if_va_out

    #---------------------------------------------------------------------
    # CommitUnit Connections
    #---------------------------------------------------------------------

    s.commit.rob_head         //= s.rob.head
    s.commit.rob_cnt          //= s.rob.cnt
    s.commit.head_state       //= s.lsu.head_state_out
    s.commit.head_idle        //= s.lsu.head_idle_out
    s.commit.dmem_owner       //= s.lsu.dmem_owner_out
    s.commit.ptw_busy         //= s.lsu.ptw_busy_out
    s.commit.fpu_busy         //= s.exec_u.fpu_busy_out
    s.commit.f2d_cnt          //= s.fe.f2d_cnt
    s.commit.f2d_pc0          //= s.fe.f2d_pc[ 0 ]
    s.commit.f2d_raw0         //= s.fe.f2d_raw[ 0 ]
    s.commit.f2d_exc0         //= s.fe.f2d_exc[ 0 ]
    s.commit.f2d_exc_cause0   //= s.fe.f2d_exc_cause[ 0 ]
    s.commit.f2d_exc_tval0    //= s.fe.f2d_exc_tval[ 0 ]

    s.commit.lane0_inst        //= s.rename.lane0_inst
    s.commit.lane0_inst_len    //= s.rename.lane0_inst_len
    s.commit.lane0_is_rvc      //= s.rename.lane0_is_rvc
    s.commit.lane0_illegal     //= s.rename.lane0_illegal
    s.commit.lane0_rvc_illegal //= s.rename.lane0_rvc_illegal
    s.commit.lane0_is_serial   //= s.rename.dec_is_serial[ 0 ]
    s.commit.lane0_is_lr       //= s.rename.lane0_is_lr
    s.commit.lane0_is_sc       //= s.rename.lane0_is_sc
    s.commit.lane0_is_amo      //= s.rename.lane0_is_amo
    s.commit.lane0_is_w32      //= s.rename.lane0_is_w32

    s.commit.commit_cnt        //= s.rob.commit_cnt
    s.commit.commit_trap       //= s.rob.commit_trap
    s.commit.commit_trap_cause //= s.rob.commit_trap_cause
    s.commit.commit_trap_tval  //= s.rob.commit_trap_tval
    s.commit.commit_trap_epc   //= s.rob.commit_trap_epc
    s.commit.st_head_done      //= s.rob.st_head_done
    s.commit.head_split_start  //= s.rob.head_split_start

    for i in range( rob_size ):
      s.commit.rob_pc[ i ]       //= s.rob.pc[ i ]
      s.commit.rob_next_pc[ i ]  //= s.rob.next_pc[ i ]
      s.commit.rob_raw[ i ]      //= s.rob.raw[ i ]
      s.commit.rob_is_rvc[ i ]   //= s.rob.is_rvc[ i ]
      s.commit.rob_rd[ i ]       //= s.rob.rd[ i ]
      s.commit.rob_we_x[ i ]     //= s.rob.we_x[ i ]
      s.commit.rob_we_f[ i ]     //= s.rob.we_f[ i ]
      s.commit.rob_val[ i ]      //= s.rob.val[ i ]
      s.commit.rob_fflags[ i ]   //= s.rob.fflags[ i ]
      s.commit.rob_is_ctrl[ i ]  //= s.rob.is_ctrl[ i ]
      s.commit.rob_is_br[ i ]    //= s.rob.is_br[ i ]
      s.commit.rob_br_type[ i ]  //= s.rob.br_type[ i ]
      s.commit.rob_br_taken[ i ] //= s.rob.br_taken[ i ]
      s.commit.rob_ghr[ i ]      //= s.rob.ghr[ i ]

    s.commit.head_trap_en        //= s.lsu.head_trap_en
    s.commit.head_trap_epc       //= s.lsu.head_trap_epc
    s.commit.head_trap_cause     //= s.lsu.head_trap_cause
    s.commit.head_trap_tval      //= s.lsu.head_trap_tval
    s.commit.head_retire_en      //= s.lsu.head_retire_en
    s.commit.head_retire_is_st   //= s.lsu.head_retire_is_st
    s.commit.head_retire_is_fp   //= s.lsu.head_retire_is_fp
    s.commit.head_retire_rd      //= s.lsu.head_retire_rd
    s.commit.head_retire_val     //= s.lsu.head_retire_val
    s.commit.head_retire_pc      //= s.lsu.head_retire_pc
    s.commit.head_retire_next_pc //= s.lsu.head_retire_next_pc
    s.commit.head_retire_raw     //= s.lsu.head_retire_raw
    s.commit.head_retire_is_rvc  //= s.lsu.head_retire_is_rvc
    s.commit.ptw_head_fault      //= s.lsu.ptw_head_fault
    s.commit.ptw_head_epc        //= s.lsu.ptw_head_epc
    s.commit.ptw_fault_cause     //= s.lsu.ptw_fault_cause
    s.commit.ptw_fault_tval      //= s.lsu.ptw_fault_tval

    #---------------------------------------------------------------------
    # Glue Blocks (Split by Direction to Keep All Top-Level Ports Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_rob_head_mux():
      hi = s.rob.head
      s.lsu.rob_head_vaddr   @= s.rob.mem_vaddr[ hi ]
      s.lsu.rob_head_wdata   @= s.rob.mem_wdata[ hi ]
      s.lsu.rob_head_size    @= s.rob.mem_size[ hi ]
      s.lsu.rob_head_is_st   @= s.rob.is_store[ hi ]
      s.lsu.rob_head_is_fp   @= s.rob.mem_is_fp[ hi ]
      s.lsu.rob_head_is_uns  @= s.rob.mem_uns[ hi ]
      s.lsu.rob_head_rd      @= s.rob.rd[ hi ]
      s.lsu.rob_head_pc      @= s.rob.pc[ hi ]
      s.lsu.rob_head_next_pc @= s.rob.next_pc[ hi ]
      s.lsu.rob_head_raw     @= s.rob.raw[ hi ]
      s.lsu.rob_head_is_rvc  @= s.rob.is_rvc[ hi ]
      s.lsu.amo_next_pc      @= s.fe.f2d_pc[ 0 ] + s.rename.lane0_inst_len
      s.rename.stop_disp     @= ( ~s.lsu.head_idle_out ) | s.commit.launch_amo

    @update
    def up_imem_req_out():
      s.imem.req.val        @= s.fe.imem_req_val
      s.imem.req.msg.type_  @= b4( MemMsgType.READ )
      s.imem.req.msg.opaque @= s.fe.imem_req_opaque
      s.imem.req.msg.addr   @= s.fe.imem_req_addr
      s.imem.req.msg.len    @= b3( 0 )
      s.imem.req.msg.data   @= b64( 0 )
      s.imem.resp.rdy       @= b1( 1 )

    @update
    def up_imem_resp_in():
      s.fe.imem_req_rdy     @= s.imem.req.rdy
      s.fe.imem_resp_val    @= s.imem.resp.val
      s.fe.imem_resp_opaque @= s.imem.resp.msg.opaque
      s.fe.imem_resp_data   @= s.imem.resp.msg.data
      s.fe.imem_resp_err    @= (
        b1( 1 ) if s.imem.resp.msg.test != b2( 0 ) else b1( 0 )
      )

    @update
    def up_dmem_req_out():
      s.dmem.req.val        @= s.lsu.dmem_req_val
      s.dmem.req.msg.type_  @= s.lsu.dmem_req_type
      s.dmem.req.msg.opaque @= b8( 1 )
      s.dmem.req.msg.addr   @= s.lsu.dmem_req_addr
      s.dmem.req.msg.len    @= s.lsu.dmem_req_len
      s.dmem.req.msg.data   @= s.lsu.dmem_req_data
      s.dmem.resp.rdy       @= b1( 1 )

    @update
    def up_dmem_resp_in():
      d_err = b1( 1 ) if s.dmem.resp.msg.test != b2( 0 ) else b1( 0 )
      s.lsu.dmem_req_rdy     @= s.dmem.req.rdy
      s.lsu.dmem_resp_val    @= s.dmem.resp.val
      s.lsu.dmem_resp_data   @= s.dmem.resp.msg.data
      s.lsu.dmem_resp_err    @= d_err
      s.rob.dmem_resp_val    @= s.dmem.resp.val
      s.rob.dmem_resp_err    @= d_err
      s.commit.dmem_resp_val @= s.dmem.resp.val

    @update
    def up_mngr_out():
      s.mngr2proc.rdy @= s.commit.mngr2proc_rdy
      s.proc2mngr.val @= s.commit.proc2mngr_val
      s.proc2mngr.msg @= s.commit.proc2mngr_msg

    @update
    def up_mngr_in():
      s.commit.mngr2proc_val @= s.mngr2proc.val
      s.commit.mngr2proc_msg @= s.mngr2proc.msg
      s.commit.proc2mngr_rdy @= s.proc2mngr.rdy

  #-----------------------------------------------------------------------
  # ECE 4750 Fixed-Width Superscalar OOO Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    w       = s.width
    slot_w  = w * 5 - 1
    misp    = bool( int( s.exec_u.br_mispred ) )
    trap    = bool( int( s.rob.commit_trap ) or int( s.commit.take_irq ) )
    f2d_n   = int( s.fe.f2d_cnt )
    ser     = bool( int( s.commit.exec_serial ) )
    ser0    = bool( int( s.rename.dec_is_serial[ 0 ] ) )
    ser_blk = bool(
      ser and (
        ( int( s.mngr2proc.rdy ) and not int( s.mngr2proc.val ) ) or
        ( int( s.proc2mngr.val ) and not int( s.proc2mngr.rdy ) )
      )
    )
    d_stall = bool( f2d_n > 0 and ( ( ser0 and not ser ) or ser_blk ) )

    # F stage (8 chars)
    if misp or trap:
      f_s = "~".ljust( 8 )
    elif int( s.fe.if_wait_imem_out ) or d_stall:
      f_s = "#".ljust( 8 )
    else:
      f_s = f"{int( s.fe.fetch_pc_out ):08x}"

    # D stage (W-wide dispatch)
    if misp or trap:
      d_s = "~".ljust( slot_w )
    elif f2d_n == 0:
      d_s = " ".ljust( slot_w )
    elif d_stall:
      d_s = "#".ljust( slot_w )
    elif ser:
      d_s = disassemble_inst_tiny( int( s.fe.f2d_raw[ 0 ] ) ).ljust( slot_w )
    else:
      d_toks = []
      for i in range( min( f2d_n, w ) ):
        if int( s.rename.dec_is_serial[ i ] ):
          break
        d_toks.append( disassemble_inst_tiny( int( s.fe.f2d_raw[ i ] ) ) )
      d_s = ( " ".join( d_toks ) if d_toks else "#" ).ljust( slot_w )

    # X: ALU issue lanes (W-wide)
    alu_toks = []
    for lane in range( w ):
      if int( s.iq.sel_alu_v[ lane ] ):
        rid = int( s.iq.sel_alu_rob[ lane ] )
        alu_toks.append( disassemble_inst_tiny( int( s.rob.raw[ rid ] ) ) )
      else:
        alu_toks.append( "    " )
    alu_s = " ".join( alu_toks )

    # X: MEM pipe (4 chars)
    dm_own = int( s.lsu.dmem_owner_out )
    if int( s.iq.sel_mem_v ):
      rid = int( s.iq.sel_mem_rob )
      m_s = disassemble_inst_tiny( int( s.rob.raw[ rid ] ) )
    elif int( s.dmem.resp.val ):
      m_s = "st* " if dm_own == DM_COMMIT_ST else "ld* "
    elif dm_own != DM_NONE or int( s.lsu.head_state_out ) != HEAD_IDLE:
      m_s = "#   "
    else:
      m_s = "    "

    # X: FPU pipe (4 chars)
    if int( s.iq.sel_fpu_v ):
      rid  = int( s.iq.sel_fpu_rob )
      fp_s = disassemble_inst_tiny( int( s.rob.raw[ rid ] ) )
    elif int( s.exec_u.fpu_busy_out ) and int( s.exec_u.fpu_resp_val_out ):
      fp_s = "fp* "
    elif int( s.exec_u.fpu_busy_out ):
      fp_s = "#   "
    else:
      fp_s = "    "

    # ROB occupancy strip (16 chars, head -> tail; '.' pending, '*' done)
    rob_s = s.rob.line_trace()

    # C stage (W-wide in-order commit)
    head = int( s.rob.head )
    ccnt = int( s.rob.commit_cnt )
    if trap:
      c_s = "~".ljust( slot_w )
    elif ser and not ser_blk:
      c_s = disassemble_inst_tiny( int( s.fe.f2d_raw[ 0 ] ) ).ljust( slot_w )
    elif ccnt > 0:
      c_toks = [
        disassemble_inst_tiny( int( s.rob.raw[ ( head + k ) & 31 ] ) )
        for k in range( min( ccnt, w ) )
      ]
      c_s = " ".join( c_toks ).ljust( slot_w )
    else:
      c_s = " ".ljust( slot_w )

    return f"[{f_s}|{d_s}|{alu_s}|{m_s}|{fp_s}|{rob_s}|{c_s}]"
